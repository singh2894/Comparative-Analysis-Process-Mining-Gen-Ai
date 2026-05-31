"""Approach A · Step 6 — Machine-learning extensions.

Three pipelines, all reproducible:
  1) Supervised — predict whether a case will be rejected.
     Models: Logistic Regression, Random Forest, XGBoost.
  2) Unsupervised — anomaly detection on case-level feature vectors
     using Isolation Forest + Local Outlier Factor.
  3) Unsupervised — KMeans clustering of process variants → archetypes.
Outputs metrics, confusion matrices, feature importance, anomalous cases,
and cluster profiles to outputs/.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import style as _S
_S.apply()
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.io_utils import load_both, case_table, FIG_DIR, OUTPUT_DIR, MODEL_DIR


def build_features(cases: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame({
        "log_intl":      (cases["log"] == "international").astype(int),
        "n_events":      cases["n_events"],
        "n_unique_acts": cases["n_unique_acts"],
        "duration_d":    cases["duration_d"].fillna(0),
        "rework_count":  cases["rework_count"],
        "has_permit":    cases["has_permit"].astype(int),
        "amount":        pd.to_numeric(cases["amount"], errors="coerce").fillna(0),
    })
    return f


# ─────────────────── 1) Rejection prediction ───────────────────
def supervised_rejection(cases: pd.DataFrame) -> dict:
    X = build_features(cases)
    y = cases["was_rejected"].astype(int)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    models = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "rf":     RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=0,
                                          class_weight="balanced_subsample"),
    }
    try:
        from xgboost import XGBClassifier
        models["xgb"] = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                       eval_metric="logloss", n_jobs=-1, random_state=0)
    except Exception:
        pass

    results = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        proba = m.predict_proba(Xte)[:, 1]
        pred  = (proba >= 0.5).astype(int)
        results[name] = {
            "roc_auc":  float(roc_auc_score(yte, proba)),
            "pr_auc":   float(average_precision_score(yte, proba)),
            "report":   classification_report(yte, pred, output_dict=True, zero_division=0),
            "confusion":confusion_matrix(yte, pred).tolist(),
        }
        joblib.dump(m, MODEL_DIR / f"a6_rejection_{name}.joblib")

    # Feature importance (RF) — premium chart
    rf = models["rf"]
    fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
    fig = plt.figure(figsize=(12, max(5, 0.55 * len(fi) + 2.5)))
    fig.patch.set_facecolor(_S.PAPER)
    ax = fig.add_axes([0.28, 0.10, 0.66, 0.65])
    labels, vals = list(fi.index), list(fi.values)
    # Gradient colour: lighter for low importance, vivid for high
    cmap = _S.ACCENT_CMAP
    norm_vals = (np.array(vals) - min(vals)) / (max(vals) - min(vals) + 1e-9)
    colors = [cmap(0.30 + 0.70 * v) for v in norm_vals]
    bars = ax.barh(labels, vals, color=colors, edgecolor="white",
                   linewidth=1.5, height=0.68)
    # Value labels at the end of each bar
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.015, b.get_y() + b.get_height() / 2,
                f"{v:.3f}", va="center", ha="left",
                fontsize=11, fontweight="bold", color=_S.INK)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Importance score", fontsize=11, fontweight="bold",
                  color=_S.INK, labelpad=12)
    ax.grid(axis="x", linestyle="-", color=_S.RULE, linewidth=1.0, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_color("#C8D0DA")
    ax.spines["bottom"].set_linewidth(1.2)
    _S.header(ax, "Rejection-prediction drivers",
              subtitle="Random-Forest feature importance — top features for predicting case rejection",
              kicker="Approach A · Machine Learning")
    _S.watermark(fig)
    fig.savefig(FIG_DIR / "a6_rejection_feature_importance.png"); plt.close()
    return results


# ─────────────────── 2) Anomaly detection ───────────────────
def anomaly_detection(cases: pd.DataFrame) -> dict:
    X = build_features(cases)
    Xs = StandardScaler().fit_transform(X)
    iso = IsolationForest(contamination=0.02, random_state=0, n_jobs=-1).fit(Xs)
    iso_pred = iso.predict(Xs)        # -1 = anomaly
    lof = LocalOutlierFactor(n_neighbors=35, contamination=0.02)
    lof_pred = lof.fit_predict(Xs)

    anom = cases.assign(iso=(iso_pred == -1), lof=(lof_pred == -1))
    anom["any"] = anom["iso"] | anom["lof"]
    anom["both"] = anom["iso"] & anom["lof"]
    (anom[anom["any"]]
        .drop(columns=["trace"])
        .sort_values("duration_d", ascending=False)
        .head(200)
        .to_csv(OUTPUT_DIR / "a6_anomalies_top200.csv", index=False))
    return {
        "iso_anomalies":  int(anom["iso"].sum()),
        "lof_anomalies":  int(anom["lof"].sum()),
        "either":         int(anom["any"].sum()),
        "intersection":   int(anom["both"].sum()),
    }


# ─────────────────── 3) Variant clustering ───────────────────
def variant_clustering(cases: pd.DataFrame, k: int = 5) -> dict:
    X = build_features(cases)
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(Xs)
    cases = cases.assign(cluster=km.labels_)
    prof = (cases.groupby("cluster")
                  .agg(n_cases=("case_id", "size"),
                       median_dur_d=("duration_d", "median"),
                       rejection_rate=("was_rejected", "mean"),
                       avg_rework=("rework_count", "mean"),
                       intl_share=("log", lambda s: (s == "international").mean()))
                  .reset_index())
    prof.to_csv(OUTPUT_DIR / "a6_cluster_profiles.csv", index=False)
    # save labelled case table
    cases.drop(columns=["trace"]).to_csv(OUTPUT_DIR / "a6_cases_with_clusters.csv", index=False)
    return prof.to_dict(orient="records")


def main() -> None:
    df = load_both()
    cases = case_table(df)

    out = {
        "supervised_rejection": supervised_rejection(cases),
        "anomaly_detection":    anomaly_detection(cases),
        "variant_clustering":   variant_clustering(cases),
    }
    with open(OUTPUT_DIR / "a6_ml_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()

"""Approach A · Step 2 - Process discovery.

Runs four classical discovery algorithms on both logs and saves PNG images
only (no .gv DOT sources):
  * DFG (directly-follows graph)        – outputs/figures/a2_<log>_dfg.png
  * Alpha Miner Petri net               – outputs/figures/a2_<log>_alpha.png
  * Heuristic Miner Petri net           – outputs/figures/a2_<log>_heuristic.png
  * Inductive Miner Process Tree + Petri net + BPMN – outputs/figures/a2_<log>_inductive_*.png

Rendering uses the system Graphviz `dot` binary if available; otherwise a
matplotlib + networkx fallback draws the graph so a PNG is always produced.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pm4py
from pm4py.algo.discovery.dfg import algorithm as dfg_discovery
from pm4py.algo.discovery.alpha import algorithm as alpha_miner
from pm4py.algo.discovery.heuristics import algorithm as heuristics_miner
from pm4py.algo.discovery.inductive import algorithm as inductive_miner
from pm4py.visualization.dfg import visualizer as dfg_vis
from pm4py.visualization.petri_net import visualizer as pn_vis
from pm4py.visualization.process_tree import visualizer as pt_vis

from src.utils.io_utils import load_log, FIG_DIR, OUTPUT_DIR
from src.utils.graph_render import render_png, _has_dot


def discover_for(log_name: str) -> dict:
    log = load_log(log_name)

    # 1) DFG (frequency)
    dfg = dfg_discovery.apply(log)
    g = dfg_vis.apply(dfg, log=log, variant=dfg_vis.Variants.FREQUENCY)
    render_png(g, FIG_DIR / f"a2_{log_name}_dfg.png", title=f"DFG - {log_name}")

    # 2) Alpha miner
    net_a, im_a, fm_a = alpha_miner.apply(log)
    g = pn_vis.apply(net_a, im_a, fm_a)
    render_png(g, FIG_DIR / f"a2_{log_name}_alpha.png", title=f"Alpha miner - {log_name}")

    # 3) Heuristic miner
    net_h, im_h, fm_h = heuristics_miner.apply(log)
    g = pn_vis.apply(net_h, im_h, fm_h)
    render_png(g, FIG_DIR / f"a2_{log_name}_heuristic.png", title=f"Heuristic miner - {log_name}")

    # 4) Inductive miner – process tree + Petri net + (optional) BPMN
    tree = inductive_miner.apply(log)
    g = pt_vis.apply(tree)
    render_png(g, FIG_DIR / f"a2_{log_name}_inductive_tree.png",
               title=f"Inductive process tree - {log_name}")

    net_i, im_i, fm_i = pm4py.convert_to_petri_net(tree)
    g = pn_vis.apply(net_i, im_i, fm_i)
    render_png(g, FIG_DIR / f"a2_{log_name}_inductive_petri.png",
               title=f"Inductive Petri net - {log_name}")

    if _has_dot():
        try:
            bpmn = pm4py.convert_to_bpmn(tree)
            pm4py.save_vis_bpmn(bpmn, str(FIG_DIR / f"a2_{log_name}_inductive_bpmn.png"))
        except Exception as e:
            print(f"[warn] BPMN export failed for {log_name}: {e}")

    return {
        "log": log_name,
        "dfg_nodes": len({n for edge in dfg.keys() for n in edge}),
        "dfg_edges": len(dfg),
        "alpha":     {"places": len(net_a.places), "transitions": len(net_a.transitions), "arcs": len(net_a.arcs)},
        "heuristic": {"places": len(net_h.places), "transitions": len(net_h.transitions), "arcs": len(net_h.arcs)},
        "inductive": {"places": len(net_i.places), "transitions": len(net_i.transitions), "arcs": len(net_i.arcs)},
    }


def main() -> None:
    summary = {log: discover_for(log) for log in ("domestic", "international")}
    with open(OUTPUT_DIR / "a2_discovery_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

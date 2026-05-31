"""PNG-only rendering helpers.

Primary path: render the pm4py Graphviz object to PNG via the system `dot`
binary (works once Graphviz is installed and on PATH).

Fallback path: if `dot` is missing or rendering fails, parse the DOT source
with networkx + pydot-free regex parsing and draw it with matplotlib so the
pipeline NEVER emits a `.gv` file — every artefact is a PNG image suitable
for screenshots.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

# Make sure the common Windows install path is visible to subprocess calls
# (winget installs to Program Files but doesn't always refresh the current
# Python process's PATH environment).
_GRAPHVIZ_DIRS = [
    r"C:\Program Files\Graphviz\bin",
    r"C:\Program Files (x86)\Graphviz\bin",
]
for _d in _GRAPHVIZ_DIRS:
    if os.path.isdir(_d) and _d not in os.environ.get("PATH", ""):
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + _d


def _has_dot() -> bool:
    return shutil.which("dot") is not None


_NODE_RE = re.compile(r'^\s*"?([A-Za-z0-9_:@\-\.]+)"?\s*\[([^\]]*)\]\s*;?\s*$')
_EDGE_RE = re.compile(
    r'^\s*"?([A-Za-z0-9_:@\-\.]+)"?\s*->\s*"?([A-Za-z0-9_:@\-\.]+)"?'
    r'(?:\s*\[([^\]]*)\])?\s*;?\s*$'
)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*("(?:[^"\\]|\\.)*"|[^,\s]+)')


def _parse_attrs(s: str) -> dict:
    return {k: v.strip('"') for k, v in _ATTR_RE.findall(s or "")}


def _parse_dot(source: str):
    """Tiny DOT parser — enough for pm4py's output (nodes + directed edges)."""
    nodes, edges = {}, []
    for line in source.splitlines():
        line = line.strip()
        if not line or line.startswith(("//", "#", "digraph", "graph", "node", "edge", "rankdir", "{", "}")):
            continue
        m = _EDGE_RE.match(line)
        if m:
            src, dst, attrs = m.group(1), m.group(2), m.group(3)
            edges.append((src, dst, _parse_attrs(attrs)))
            continue
        m = _NODE_RE.match(line)
        if m:
            nodes[m.group(1)] = _parse_attrs(m.group(2))
    return nodes, edges


def _matplotlib_render(source: str, out_png: Path, title: str = "") -> None:
    nodes, edges = _parse_dot(source)
    G = nx.DiGraph()
    for n, attrs in nodes.items():
        G.add_node(n, **attrs)
    for s, d, attrs in edges:
        G.add_edge(s, d, **attrs)
        if s not in G.nodes:
            G.add_node(s)
        if d not in G.nodes:
            G.add_node(d)

    if len(G.nodes) == 0:
        # nothing to draw — emit a placeholder image so a PNG always exists
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, f"(empty graph)\n{title}", ha="center", va="center", fontsize=14)
        ax.axis("off")
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        try:
            pos = nx.nx_pydot.graphviz_layout(G, prog="dot")
        except Exception:
            pos = nx.kamada_kawai_layout(G)

    node_colors, node_shapes, labels = [], [], {}
    for n, data in G.nodes(data=True):
        labels[n] = data.get("label", n)[:40]
        shape = data.get("shape", "ellipse")
        if shape in ("box", "rectangle"):
            node_colors.append("#FFE082")
        elif shape == "circle":
            node_colors.append("#90CAF9")
        else:
            node_colors.append("#C5E1A5")
        node_shapes.append(shape)

    fig_w = max(10, min(28, len(G.nodes) * 0.9))
    fig_h = max(6, min(20, len(G.nodes) * 0.55))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1400,
                           edgecolors="#37474F", linewidths=1.2, ax=ax)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, ax=ax)
    edge_labels = {(s, d): data.get("label", "") for s, d, data in G.edges(data=True) if data.get("label")}
    nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=14, edge_color="#455A64",
                           width=1.2, connectionstyle="arc3,rad=0.05", ax=ax)
    if edge_labels:
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, ax=ax)
    if title:
        ax.set_title(title, fontsize=12)
    ax.axis("off")
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def render_png(gviz, out_path: Path, title: str = "") -> Path:
    """Render a pm4py Graphviz object to PNG. Never writes .gv files."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() != ".png":
        out_path = out_path.with_suffix(".png")

    if _has_dot():
        try:
            gviz.format = "png"
            gviz.render(filename=str(out_path.with_suffix("")), cleanup=True)
            if out_path.exists():
                return out_path
        except Exception as e:
            print(f"  [warn] dot render failed ({e}) — using matplotlib fallback")

    _matplotlib_render(getattr(gviz, "source", str(gviz)), out_path, title=title)
    print(f"  saved (matplotlib) -> {out_path}")
    return out_path

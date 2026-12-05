"""Draw the monitoring, feedback and response workflow of the final system (docs/figures/workflow_diagram.png).

Usage from the project folder:
    python src/make_workflow_diagram.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

GREY, GREEN, BLUE, RED, AMBER, PURPLE = ("#f4f6f9", "#9aa4b1"), ("#e1f5ee", "#1d9e75"), ("#e6f1fb", "#2a78d6"), \
    ("#fde8e8", "#a32d2d"), ("#fdf3d7", "#ba7517"), ("#efeaf9", "#6b4fbb")
W, H = 2.15, 0.95  # box size

# name: (x centre, y centre, text, colours)
BOXES = {
    "flows":   (1.2, 4.3, "Network flows\n(Zeek conn,\nDNS, TLS logs)", GREY),
    "prep":    (3.7, 4.3, "Pre-processing\nde-duplicate,\ndrop IPs + ports", GREY),
    "rules":   (6.2, 5.15, "Spoofing detectors\nICMP redirect · TTL\nrogue DNS · TLS strip", GREEN),
    "model":   (6.2, 3.45, "Random Forest\n38 flow features\n+ 4 rule flags", BLUE),
    "decide":  (8.7, 4.3, "Alert if score ≥ 0.960\nor ICMP rule fires\n(≈1% false alarms)", BLUE),
    "queue":   (11.2, 4.3, "Alert queue\nseverity · first action\nSHAP reasons", RED),
    "analyst": (11.2, 1.5, "SOC analyst\nconfirm · dismiss\ncorrect family", AMBER),
    "respond": (13.7, 1.5, "Response\n(human-approved)\nisolate · block", AMBER),
    "log":     (8.7, 1.5, "Feedback log\nevery decision,\ntime-stamped", GREY),
    "monitor": (6.2, 1.5, "Monitoring (SOC lead)\nPSI drift · false alarms\nlatency · volume", PURPLE),
    "retrain": (3.7, 1.5, "Retrain + re-calibrate\nPSI > 0.25, false\nalarms > 2%, monthly", PURPLE),
}

fig, ax = plt.subplots(figsize=(10, 4.4))
ax.set_xlim(0, 15)
ax.set_ylim(0.6, 5.9)
ax.axis("off")
for x, y, text, (fill, edge) in BOXES.values():
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=fill, edgecolor=edge, linewidth=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.2, family="DejaVu Sans", linespacing=1.25)


def edge_point(name, side):
    x, y = BOXES[name][:2]
    return {"l": (x - W / 2, y), "r": (x + W / 2, y), "t": (x, y + H / 2), "b": (x, y - H / 2)}[side]


def arrow(points, label=None, at=None, dashed=False):
    style = dict(color="#6b7480", lw=1.2, linestyle="--" if dashed else "-")
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], **style)
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color="#6b7480", lw=1.2, linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, fontsize=7.5, color="#444", ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))


arrow([edge_point("flows", "r"), edge_point("prep", "l")])
arrow([edge_point("prep", "r"), (4.95, 4.3), (4.95, 5.15), edge_point("rules", "l")])
arrow([edge_point("prep", "r"), (4.95, 4.3), (4.95, 3.45), edge_point("model", "l")])
arrow([edge_point("rules", "b"), edge_point("model", "t")], "flags", (6.55, 4.3))
arrow([edge_point("rules", "r"), (7.45, 5.15), (7.45, 4.45), (edge_point("decide", "l")[0], 4.45)], "ICMP", (7.45, 4.85))
arrow([edge_point("model", "r"), (7.45, 3.45), (7.45, 4.15), (edge_point("decide", "l")[0], 4.15)])
arrow([edge_point("decide", "r"), edge_point("queue", "l")])
arrow([edge_point("queue", "b"), edge_point("analyst", "t")])
arrow([edge_point("analyst", "r"), edge_point("respond", "l")])
arrow([edge_point("analyst", "l"), edge_point("log", "r")])
arrow([edge_point("log", "l"), edge_point("monitor", "r")])
arrow([edge_point("monitor", "l"), edge_point("retrain", "r")])
arrow([edge_point("retrain", "t"), (3.7, 2.55), (6.2, 2.55), edge_point("model", "b")], "new version", (4.95, 2.55), dashed=True)

fig.tight_layout(pad=0.2)
fig.savefig(OUT / "workflow_diagram.png", dpi=220)
print("Saved", (OUT / "workflow_diagram.png").relative_to(ROOT))

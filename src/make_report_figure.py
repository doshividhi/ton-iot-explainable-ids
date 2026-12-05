"""Figure 1 of the final report: class sizes after de-duplication and number of source machines per class.

Usage from the project folder:
    python src/make_report_figure.py
"""
from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ids_common import load_dedup  # noqa: E402

CONFIG = json.loads((ROOT / "configs" / "status_report_config.json").read_text())
OUT = ROOT / "results" / "final" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

df, _ = load_dedup(ROOT / CONFIG["data_path"])
flows = df["type"].value_counts().sort_values()
machines = df.groupby("type")["src_ip"].nunique().reindex(flows.index)
machines.to_frame("source_machines").assign(flows=flows).to_csv(ROOT / "results" / "final" / "metrics" / "machines_per_class.csv")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
colors = ["#eb6834" if c == "mitm" else ("#9a9a9a" if c == "normal" else "#2a78d6") for c in flows.index]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
a.barh(flows.index, flows.values, color=colors)
for i, v in enumerate(flows.values):
    a.text(v + 500, i, f"{v:,}", va="center", fontsize=7.5)
a.set_xlim(0, flows.max() * 1.25)
a.set_title("(a) Flows per class (after de-duplication)", loc="left", fontsize=9, fontweight="bold")
a.set_xlabel("Flows")
b.barh(machines.index, machines.values, color=colors)
for i, v in enumerate(machines.values):
    b.text(v + 0.3, i, str(v), va="center", fontsize=7.5)
b.set_xlim(0, machines.max() * 1.2)
b.set_title("(b) Source machines per class", loc="left", fontsize=9, fontweight="bold")
b.set_xlabel("Distinct source IP addresses")
fig.tight_layout()
fig.savefig(OUT / "report_fig1_classes_and_machines.png", dpi=220)
print(machines.to_string())

"""Draw the monitoring, feedback and response workflow (docs/figures/workflow_diagram.png).

Needs Graphviz's `dot` program (https://graphviz.org/download/). Usage from the project folder:
    python src/make_workflow_diagram.py
"""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

DOT = r"""
digraph workflow {
  graph [rankdir=TB, fontname="Helvetica", fontsize=11, nodesep=0.35, ranksep=0.45, pad=0.2, bgcolor="white"];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#9aa4b1", fillcolor="#f4f6f9", margin="0.14,0.08"];
  edge  [color="#6b7480", fontname="Helvetica", fontsize=8.5, arrowsize=0.7];

  flows   [label="Network flows\n(Zeek conn / DNS / TLS logs)"];
  prep    [label="Pre-processing\nde-duplicate · drop IPs and raw ports"];
  rules   [label="Spoofing detectors\nICMP redirect · TTL · rogue DNS · TLS strip", fillcolor="#e1f5ee", color="#1d9e75"];
  stage1  [label="Stage 1: attack vs. normal\nthreshold = 1% false-alarm budget", fillcolor="#e6f1fb", color="#2a78d6"];
  stage2  [label="Stage 2: attack family\nMITM threshold · 'uncertain' if unsure", fillcolor="#e6f1fb", color="#2a78d6"];
  alert   [label="Alert queue\nfamily · risk · top-3 SHAP reasons · rule hits", fillcolor="#fde8e8", color="#a32d2d"];
  high    [label="High risk (MITM, ransomware, backdoor)\nanalyst within 15 min", fillcolor="#fde8e8", color="#a32d2d"];
  routine [label="Medium / low risk\ndaily triage queue"];
  analyst [label="Analyst decision\nconfirm · dismiss · escalate", fillcolor="#fdf3d7", color="#ba7517"];
  respond [label="Response (human-approved only)\nisolate device · block · open incident", fillcolor="#fdf3d7", color="#ba7517"];
  labels  [label="Labelled feedback store\nconfirmed + dismissed alerts"];
  monitor [label="Monitoring\nPSI drift · alert rate per device\nanalyst-confirmed precision", fillcolor="#efeaf9", color="#6b4fbb"];
  retrain [label="Model review / retrain\nrecalibrate thresholds", fillcolor="#efeaf9", color="#6b4fbb"];

  flows -> prep -> stage1 -> stage2 -> alert;
  prep -> rules;
  rules -> stage2 [label="rule flags"];
  {rank=same; stage1; rules;}
  {rank=same; labels; monitor;}
  rules -> alert [label="ICMP redirect / TTL\nescalate directly", style=dashed, constraint=false];
  alert -> high; alert -> routine;
  high -> analyst; routine -> analyst;
  analyst -> respond [label="confirmed"];
  analyst -> labels;
  labels -> monitor [style=dashed];
  monitor -> retrain [label="PSI > 0.25 on 2+ features 3 days,\nprecision below target 1 week,\nnew attack family, or monthly"];
  retrain -> stage1 [style=dashed, label="new version", constraint=false];
}
"""

(OUT / "workflow_diagram.dot").write_text(DOT)
if shutil.which("dot"):
    subprocess.run(["dot", "-Tpng", "-Gdpi=200", str(OUT / "workflow_diagram.dot"), "-o", str(OUT / "workflow_diagram.png")], check=True)
    print("Saved", (OUT / "workflow_diagram.png").relative_to(ROOT))
else:
    print("Graphviz 'dot' not found; saved only the .dot source. Paste it into https://dreampuf.github.io/GraphvizOnline to render.")

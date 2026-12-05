# %% [markdown]
# # 08 — Live Demo: one batch of new traffic, end to end
#
# **Scenario.** A batch of network flows arrives from IoT machines the detector has **never seen**. We follow it
# through the full workflow:
#
# **1. Input → 2. Detection → 3. Alert queue and response → 4. Explanation → 5. Analyst feedback → 6. Monitoring**
# (and an optional step 7: what happens when an attacker disguises their traffic).
#
# *Before presenting:* run the whole notebook once (Kernel → Restart & Run All). The first run trains the demo model
# (about 1–2 minutes) and saves it; after that every run takes under a minute.

# %%
from datetime import datetime
from pathlib import Path
import json
import sys
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 20)

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name in ("notebooks", "src") else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from ids_common import RULE_COLUMNS, SEED, decide, feature_sets, load_dedup, mimicry, normal_profile, psi, random_forest, spoof_rule_flags  # noqa: E402

CONFIG = json.loads((PROJECT_ROOT / "configs" / "status_report_config.json").read_text())
DEMO_DATA = PROJECT_ROOT / "data" / "demo"
DEMO_OUT = PROJECT_ROOT / "results" / "demo"
MODEL_PATH = PROJECT_ROOT / "models" / "demo" / "demo_model_v2.joblib"
for folder in (DEMO_DATA, DEMO_OUT, MODEL_PATH.parent):
    folder.mkdir(parents=True, exist_ok=True)

df, FEATURES = load_dedup(PROJECT_ROOT / CONFIG["data_path"])
HYBRID = feature_sets(FEATURES)["hybrid"]
# The 11 "new machines" are fold 5 of the host-grouped folds used in notebooks 05-07. They are listed in
# configs/demo_config.json so the demo is identical on every computer and library version.
# They carry DDoS, DoS, injection, MITM, password and scanning attacks plus normal traffic.
DEMO = json.loads((PROJECT_ROOT / "configs" / "demo_config.json").read_text())
is_new = df["src_ip"].isin(DEMO["demo_machines"])
train, new_machines = df[~is_new], df[is_new]
assert not set(train["src_ip"]) & set(new_machines["src_ip"]), "demo machines must be unseen"
print(f"Training machines: {train['src_ip'].nunique()}  |  New (unseen) machines in the demo: {new_machines['src_ip'].nunique()}")

# %% [markdown]
# ## 0. The detector (trained once, then loaded)
# Final system from the report: Random Forest + spoofing detectors, alert threshold calibrated to about 1% false
# alarms on held-out machines (threshold for this fold taken from notebook 06).

# %%
folds = pd.read_csv(PROJECT_ROOT / "results" / "spoofing" / "metrics" / "spoofing_comparison_folds.csv")
THRESHOLD = float(folds[folds["approach"].str.contains("final system") & (folds["fold"] == DEMO["threshold_fold"])]["threshold"].iloc[0])

if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
    print("Loaded saved demo model.")
else:
    start = time.perf_counter()
    model = random_forest(HYBRID, train).fit(train[HYBRID], train["type"])
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Trained and saved demo model in {time.perf_counter() - start:.0f}s.")
print(f"Alert threshold: {THRESHOLD:.3f}")

# %% [markdown]
# ## 1. Input: a batch of new traffic arrives
# 500 normal flows and 260 attack flows from the unseen machines, shuffled. The file has **no labels** — like real
# traffic. The true answers are kept in a separate answer-key file only so we can check the detector afterwards.

# %%
BATCH = DEMO_DATA / "demo_batch.csv"
ANSWERS = DEMO_DATA / "demo_batch_answer_key.csv"
if not BATCH.exists():
    rng = np.random.default_rng(SEED)
    parts = [new_machines[new_machines["type"] == "normal"].sample(500, random_state=SEED)]
    for fam, n in {"ddos": 40, "dos": 40, "injection": 40, "password": 40, "scanning": 40, "mitm": 60}.items():
        pool = new_machines[new_machines["type"] == fam]
        parts.append(pool.sample(min(n, len(pool)), random_state=SEED))
    batch = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    batch.insert(0, "flow_id", [f"F{i:04d}" for i in range(len(batch))])
    batch[["flow_id"] + FEATURES].to_csv(BATCH, index=False)           # what the detector sees
    batch[["flow_id", "type"]].to_csv(ANSWERS, index=False)           # kept aside for checking

incoming = pd.read_csv(BATCH)
answers = pd.read_csv(ANSWERS).set_index("flow_id")["type"]
incoming = pd.concat([incoming, spoof_rule_flags(incoming)], axis=1)   # the four spoofing detectors
print(f"{len(incoming)} new flows received. Columns the detector uses: {len(HYBRID)}")
incoming[["flow_id", "proto", "service", "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "conn_state"]].head(8)

# %% [markdown]
# ## 2. Detection

# %%
start = time.perf_counter()
result = decide(model, incoming[HYBRID], incoming[RULE_COLUMNS], THRESHOLD)
elapsed_ms = (time.perf_counter() - start) * 1000
result.insert(0, "flow_id", incoming["flow_id"])
result["truth"] = result["flow_id"].map(answers)

alerts = result[result["is_attack"]]
real = result["truth"] != "normal"
print(f"Scored {len(result)} flows in {elapsed_ms:.0f} ms")
print(f"ALERTS RAISED: {len(alerts)}  (of {len(result)} flows)\n")
print("Alerts by predicted attack type:")
print(alerts["predicted"].value_counts().to_string())

print("\nChecking against the answer key:")
print(f"  attacks caught:      {result.loc[real, 'is_attack'].sum()} of {real.sum()}  ({result.loc[real, 'is_attack'].mean():.1%})")
print(f"  false alarms:        {result.loc[~real, 'is_attack'].sum()} of {(~real).sum()} normal flows  ({result.loc[~real, 'is_attack'].mean():.1%})")
print(f"  MITM caught:         {((result['truth'] == 'mitm') & result['is_attack']).sum()} of {(result['truth'] == 'mitm').sum()}")

# %% [markdown]
# ## 3. Alert queue and recommended response
# Each alert gets a severity and a first action for the analyst. Nothing is blocked automatically — the analyst
# decides.

# %%
RESPONSE = {
    "mitm":       ("HIGH",   "Verify gateway ARP/DNS entries, isolate the affected device, escalate to incident response"),
    "ransomware": ("HIGH",   "Isolate the device immediately, check backups, escalate"),
    "backdoor":   ("HIGH",   "Isolate the device, look for persistence, escalate"),
    "injection":  ("MEDIUM", "Check the target web app's logs, block the source if confirmed"),
    "xss":        ("MEDIUM", "Check the target web app's logs, block the source if confirmed"),
    "password":   ("MEDIUM", "Lock the targeted account, reset credentials, block the source"),
    "ddos":       ("MEDIUM", "Rate-limit the sources, notify the network team"),
    "dos":        ("MEDIUM", "Rate-limit the source, notify the network team"),
    "scanning":   ("LOW",    "Log and watch the source; block if it repeats"),
}
queue = alerts.copy()
queue["severity"] = queue["predicted"].map(lambda f: RESPONSE[f][0])
queue["first_action"] = queue["predicted"].map(lambda f: RESPONSE[f][1])
queue["spoofing_sign"] = incoming.loc[queue.index, RULE_COLUMNS].apply(lambda r: ", ".join(c.replace("rule_", "") for c in RULE_COLUMNS if r[c]) or "-", axis=1)
queue["severity_rank"] = queue["severity"].map({"HIGH": 0, "MEDIUM": 1, "LOW": 2})
queue = queue.sort_values(["severity_rank", "attack_score"], ascending=[True, False]).drop(columns="severity_rank")
queue.to_csv(DEMO_OUT / "alert_queue.csv", index=False)
print(queue["severity"].value_counts().reindex(["HIGH", "MEDIUM", "LOW"]).fillna(0).astype(int).to_string())
queue[["flow_id", "severity", "predicted", "attack_score", "spoofing_sign", "first_action"]].head(10)

# %% [markdown]
# ## 4. Explanation: why did the detector raise this alert?
# We open the top MITM alert and show which features pushed it towards "attack" (SHAP values for this one flow).

# %%
import shap  # noqa: E402

pick = queue[queue["predicted"] == "mitm"]
pick = (pick if len(pick) else queue).iloc[0]
row = incoming.loc[[pick.name], HYBRID]
pre, rf = model.named_steps["pre"], model.named_steps["model"]
names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
values = shap.TreeExplainer(rf).shap_values(pre.transform(row))
normal_idx = list(rf.classes_).index("normal")
contrib = -(values[normal_idx][0] if isinstance(values, list) else values[0, :, normal_idx])   # + = pushes towards attack
explain = pd.DataFrame({"feature": names, "value": row.iloc[0][names].values, "push_towards_attack": contrib})
top = explain.reindex(explain["push_towards_attack"].abs().sort_values(ascending=False).index).head(6)

print(f"Alert {pick['flow_id']}: predicted {pick['predicted'].upper()} (attack score {pick['attack_score']:.3f}, threshold {THRESHOLD:.3f})")
print(f"Spoofing detector: {pick['spoofing_sign']}")
print(f"True label (answer key): {pick['truth']}\n")
for _, r in top.iterrows():
    way = "towards ATTACK" if r["push_towards_attack"] > 0 else "towards normal"
    print(f"  {r['feature']:>14} = {str(r['value']):<12} pushes {way}")

fig, ax = plt.subplots(figsize=(6, 2.8))
t = top[::-1]
ax.barh(t["feature"] + " = " + t["value"].astype(str), t["push_towards_attack"], color=np.where(t["push_towards_attack"] > 0, "#eb6834", "#2a78d6"))
ax.axvline(0, color="#444", lw=0.8)
ax.set_xlabel("Push towards attack (SHAP)")
ax.set_title(f"Why alert {pick['flow_id']} was raised", loc="left", fontsize=10, fontweight="bold")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Analyst feedback
# The analyst works through the alert queue and marks each alert *confirmed* or *false alarm*. (Here the answer key plays the
# analyst.) Every decision is logged with a time stamp; the log is what the retraining step learns from and what an
# auditor checks.

# %%
reviewed = queue.copy()
reviewed["analyst_decision"] = np.where(reviewed["truth"] != "normal", "confirmed", "false alarm")
reviewed["analyst_label"] = reviewed["truth"]
reviewed["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
log_path = DEMO_OUT / "feedback_log.csv"
log_cols = ["reviewed_at", "flow_id", "predicted", "severity", "attack_score", "analyst_decision", "analyst_label"]
reviewed[log_cols].to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

print(reviewed["analyst_decision"].value_counts().to_string())
print("\nFalse alarms the analyst closed:")
print(reviewed.loc[reviewed["analyst_decision"] == "false alarm", ["flow_id", "predicted", "attack_score"]].to_string(index=False))
wrong_family = reviewed[(reviewed["analyst_decision"] == "confirmed") & (reviewed["predicted"] != reviewed["analyst_label"])]
print(f"Confirmed attacks with the wrong family label (corrected by analyst): {len(wrong_family)}")
print(f"Feedback log now has {len(pd.read_csv(log_path))} rows -> results/demo/feedback_log.csv")

# %% [markdown]
# ## 6. Monitoring: is the detector still healthy?
# Three checks with set limits. If any limit is crossed, the owner (the SOC lead) schedules retraining using the
# feedback log.
#
# * **Input drift (PSI)** on key features: traffic the detector let through as normal vs. normal traffic in the
#   training data (needs no labels): < 0.10 stable, 0.10–0.25 watch, > 0.25 retrain.
# * **False-alarm rate** from analyst feedback: limit 2%.
# * **Alert volume** vs. the normal level for this batch size.

# %%
KEY = ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"]
reference = train[train["type"] == "normal"]
passed = incoming[~result["is_attack"].values]
drift = pd.DataFrame({"feature": KEY, "psi": [psi(reference[c], passed[c]) for c in KEY]})
drift["status"] = pd.cut(drift["psi"], [-np.inf, 0.10, 0.25, np.inf], labels=["stable", "watch", "RETRAIN"])
print(drift.round(3).to_string(index=False))

fa_rate = result.loc[~real, "is_attack"].mean()   # in production: false alarms in the feedback log / normal flows
checks = {
    "Input drift (max PSI <= 0.25)": drift["psi"].max() <= 0.25,
    f"False-alarm rate {fa_rate:.1%} <= 2%": fa_rate <= 0.02,
    f"Detection latency {elapsed_ms / len(result):.2f} ms per flow <= 5 ms": elapsed_ms / len(result) <= 5,
}
print()
for name, ok in checks.items():
    print(f"  [{'OK' if ok else 'ACTION'}] {name}")
mix = pd.DataFrame({"training normal traffic": reference["service"].value_counts(normalize=True),
                    "new batch (passed as normal)": passed["service"].value_counts(normalize=True)}).fillna(0).head(4)
print("\nWhy the drift? Service mix of normal traffic:")
print((mix * 100).round(1).astype(str).add("%").to_string())

if all(checks.values()):
    print("\nDecision: no action needed")
elif checks[f"False-alarm rate {fa_rate:.1%} <= 2%"]:
    print("\nDecision: inputs have shifted (these devices are mostly DNS) but false alarms are still within the limit.\n"
          "SOC lead reviews the shift and schedules retraining that includes these devices' traffic from the feedback log.")
else:
    print("\nDecision: false alarms over the limit -> SOC lead retrains now with the feedback log")

# %% [markdown]
# ## 7. (Optional) What if the attacker disguises their traffic?
# The attacker pads and slows their side of each attack flow to look like normal traffic for the same service.
# How many of the attacks we just caught would slip past? (Full experiment and the adversarially trained defense
# are in notebook 07.)

# %%
caught = incoming.loc[real.values & result["is_attack"].values]
disguised = mimicry(caught, normal_profile(train))
again = decide(model, disguised[HYBRID], disguised[RULE_COLUMNS], THRESHOLD)["is_attack"]
print(f"Attacks caught before disguise: {len(caught)}")
print(f"Still caught after disguise:    {again.sum()}  ->  {1 - again.mean():.0%} slip past the standard model")
summary = pd.read_csv(PROJECT_ROOT / "results" / "final" / "metrics" / "adaptive_evasion_summary.csv", index_col=0)
print(f"\nNotebook 07, all folds: evasion {summary.loc['Standard', 'evasion_mimicry']:.1%} for the standard model, "
      f"{summary.loc['Adversarial training (random + mimicry)', 'evasion_mimicry']:.1%} after adversarial training.")

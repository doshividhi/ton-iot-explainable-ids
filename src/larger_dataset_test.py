# %% [markdown]
# # 09 — Generalization: Course Sample → Larger TON_IoT Dataset
#
# **Question.** The model was built and tested on the course sample (`train_test_network.csv`, 211,043 flows that
# UNSW selected from the full capture). Does it still work on the much larger full capture it was not built on?
#
# **Setup.**
# * **Train:** the final system (Random Forest + spoofing detectors, threshold 0.960) trained on the whole course sample.
# * **Test:** four files of the full TON_IoT processed network dataset, about **4 million flows** (3.9 million after removing flows already in the sample), taken from the start,
#   middle and end of the capture (`Network_dataset_1`, `_10`, `_15`, `_22`). Flows that also appear in the course
#   sample are removed, so every test flow is new to the model.
# * **No retraining and no threshold change** — exactly what would happen if the model were deployed as is.
#
# **What this test is and is not.** The full capture comes from the same lab network as the sample, so this tests
# **scale, a very different class mix and different time windows**, not a new network. The cross-network test
# (UNSW-NB15) is in notebook 05.
#
# Runtime: about 10–15 minutes (the four files are read and scored one at a time; results are cached). Needs about
# 4–6 GB of free memory: close other programs first.

# %%
from pathlib import Path
import json
import pickle
import sys
import time
import warnings

import joblib
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 20)

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name in ("notebooks", "src") else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from ids_common import RULE_COLUMNS, TARGETS, decide, feature_sets, load_dedup, psi, random_forest, spoof_rule_flags  # noqa: E402

CONFIG = json.loads((PROJECT_ROOT / "configs" / "status_report_config.json").read_text())
FULL_DIR = PROJECT_ROOT / "data" / "full_network"
FILES = ["Network_dataset_1", "Network_dataset_10", "Network_dataset_15", "Network_dataset_22"]
OUT = PROJECT_ROOT / "results" / "larger_dataset"
MET, FIG, CACHE = OUT / "metrics", OUT / "figures", OUT / "cache"
for folder in (MET, FIG, CACHE):
    folder.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. The final model, trained on the course sample

# %%
sample, FEATURES = load_dedup(PROJECT_ROOT / CONFIG["data_path"])
HYBRID = feature_sets(FEATURES)["hybrid"]
settings = json.loads((PROJECT_ROOT / "results" / "final" / "metrics" / "final_model_settings.json").read_text())
THRESHOLD = settings["threshold"]
MODEL_PATH = PROJECT_ROOT / "models" / "final" / "final_model.joblib"
if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)["model"]
    print("Loaded the final model saved by notebook 07.")
else:
    model = random_forest(HYBRID, sample).fit(sample[HYBRID], sample["type"])
    print("Trained the final model on the course sample.")
print(f"Course sample: {len(sample):,} flows | threshold {THRESHOLD:.3f}")

# %% [markdown]
# ## 2. Load each large file, align it with the sample, remove flows the model has already seen
# The full files have two extra columns (`ts`, `http_referrer`) that the sample does not have; they are dropped.
# Numbers stored as text are converted back to numbers. A flow counts as "already seen" when all its columns
# (including addresses and ports) match a flow in the course sample.

# %%
raw_sample = pd.read_csv(PROJECT_ROOT / CONFIG["data_path"])
raw_sample.columns = raw_sample.columns.str.replace("\ufeff", "")
MATCH_COLS = [c for c in raw_sample.columns if c not in TARGETS]
NUMERIC = [c for c in MATCH_COLS if pd.api.types.is_numeric_dtype(raw_sample[c])]
seen = set(pd.util.hash_pandas_object(raw_sample[MATCH_COLS], index=False))
KEY = ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"]


WANTED = set(MATCH_COLS) | set(TARGETS) | {"ts"}   # read only the columns we use, to save memory


def read_file(name):
    csv, xlsx = FULL_DIR / f"{name}.csv", FULL_DIR / f"{name}.xlsx"
    if csv.exists():
        frame = pd.read_csv(csv, low_memory=False, usecols=lambda c: c.replace("\ufeff", "") in WANTED)
    else:
        try:
            frame = pd.read_excel(xlsx, engine="calamine")  # fast reader; falls back to openpyxl if missing
        except ImportError:
            frame = pd.read_excel(xlsx)
    frame.columns = frame.columns.str.replace("\ufeff", "")
    return frame[[c for c in frame.columns if c in WANTED]]


def load_aligned(name):
    """Read one large file, keep the sample's columns (plus time stamp), fix types, drop flows already in the sample."""
    frame = read_file(name)
    ts = pd.to_numeric(frame["ts"], errors="coerce") if "ts" in frame else pd.Series(np.nan, index=frame.index)
    frame = frame[MATCH_COLS + list(TARGETS)].copy()
    for c in NUMERIC:  # same number types as the sample, so identical flows hash identically
        frame[c] = pd.to_numeric(frame[c], errors="coerce").fillna(0).astype(raw_sample[c].dtype)
    for c in [c for c in MATCH_COLS if c not in NUMERIC]:
        frame[c] = frame[c].astype(raw_sample[c].dtype)
    frame["ts"] = ts.values
    already_seen = pd.util.hash_pandas_object(frame[MATCH_COLS], index=False).isin(seen).values
    frame = frame[~already_seen].reset_index(drop=True)
    frame = pd.concat([frame, spoof_rule_flags(frame)], axis=1)
    return frame, already_seen


def score_file(name):
    start = time.perf_counter()
    frame, already_seen = load_aligned(name)
    unique = ~pd.util.hash_pandas_object(frame[FEATURES], index=False).duplicated().values

    scores, preds = [], []
    for i in range(0, len(frame), 250_000):
        chunk = frame.iloc[i:i + 250_000]
        out = decide(model, chunk[HYBRID], chunk[RULE_COLUMNS], THRESHOLD)
        scores.append(out["attack_score"].values)
        preds.append(out["predicted"].values)
    keep = frame[["type", "proto", "service", "src_ip"]].copy()
    keep["attack_score"], keep["predicted"], keep["unique_flow"] = np.concatenate(scores), np.concatenate(preds), unique
    keep["file"] = name
    psi_sample = frame.sample(min(len(frame), 200_000), random_state=0)[KEY + ["type"]]
    info = {"file": name, "flows_in_file": int(len(already_seen)), "already_in_sample": int(already_seen.sum()),
            "new_flows": int(len(frame))}
    print(f"  {name}: {info['new_flows']:,} new flows scored ({info['already_in_sample']:,} already in sample) "
          f"in {time.perf_counter() - start:.0f}s")
    return keep, psi_sample, info


def cached(name, compute):
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = compute()
    path.write_bytes(pickle.dumps(result))
    return result


parts = [cached(f"scored_{name}", lambda name=name: score_file(name)) for name in FILES]
scored = pd.concat([p[0] for p in parts], ignore_index=True)
large_key = pd.concat([p[1] for p in parts], ignore_index=True)
file_info = pd.DataFrame([p[2] for p in parts])
file_info["class_mix"] = [", ".join(f"{k} {v:.0%}" for k, v in p[0]["type"].value_counts(normalize=True).items()) for p in parts]
file_info.to_csv(MET / "files_used.csv", index=False)
file_info

# %% [markdown]
# ## 3. How different is the larger data? (domain shift)

# %%
mix = pd.DataFrame({"course sample": sample["type"].value_counts(normalize=True),
                    "larger dataset (4 files)": scored["type"].value_counts(normalize=True)}).fillna(0)
mix.to_csv(MET / "class_mix_comparison.csv")

shift = pd.DataFrame({
    "feature": KEY,
    "psi_all_traffic": [psi(sample[c], large_key[c]) for c in KEY],
    "psi_normal_only": [psi(sample.loc[sample["type"] == "normal", c], large_key.loc[large_key["type"] == "normal", c]) for c in KEY],
})
shift["status_normal"] = pd.cut(shift["psi_normal_only"], [-np.inf, 0.10, 0.25, np.inf], labels=["stable", "moderate", "major"])
shift.to_csv(MET / "feature_shift_psi.csv", index=False)

hosts_seen = scored["src_ip"].isin(set(sample["src_ip"]))
scale = pd.DataFrame([{
    "flows_course_sample": len(sample), "new_flows_larger": len(scored), "scale_factor": len(scored) / len(sample),
    "unique_new_flows": int(scored["unique_flow"].sum()), "duplicate_share_larger": 1 - scored["unique_flow"].mean(),
    "share_flows_from_machines_in_sample": hosts_seen.mean(),
    "unseen_services": ", ".join(sorted(set(scored["service"]) - set(sample["service"]))) or "none",
}])
scale.to_csv(MET / "scale_and_overlap.csv", index=False)
print((mix * 100).round(1).astype(str).add("%").to_string())
print(scale.T.to_string())
shift.round(3)

# %% [markdown]
# ## 4. Results on the larger dataset

# %%
def metrics(frame):
    truth, pred = frame["type"].values, frame["predicted"].values
    real, flagged = truth != "normal", pred != "normal"
    present = sorted(set(truth))
    named_ok = (pred == truth) & real & flagged
    return {
        "flows": len(frame), "attacks": int(real.sum()), "normal": int((~real).sum()),
        "attack_recall": flagged[real].mean() if real.any() else np.nan,
        "false_alarm_rate": flagged[~real].mean() if (~real).any() else np.nan,
        "alert_precision": real[flagged].mean() if flagged.any() else np.nan,
        "roc_auc": roc_auc_score(real, frame["attack_score"]) if 0 < real.mean() < 1 else np.nan,
        "family_accuracy_when_alerted": named_ok.sum() / (real & flagged).sum() if (real & flagged).any() else np.nan,
        "macro_f1_present_classes": f1_score(truth, pred, labels=present, average="macro", zero_division=0),
    }


rows = [{"test set": "Larger dataset — all new flows", **metrics(scored)},
        {"test set": "Larger dataset — unique new flows only", **metrics(scored[scored["unique_flow"]])}]
rows += [{"test set": f"  {name}", **metrics(scored[scored["file"] == name])} for name in FILES]
results = pd.DataFrame(rows)

# Reference: the same system on unseen machines of the course sample (notebook 06/07, 5-fold host-grouped)
ref = pd.read_csv(PROJECT_ROOT / "results" / "spoofing" / "metrics" / "spoofing_comparison_pooled.csv")
ref = ref[ref["approach"].str.contains("final system")].iloc[0]
reference = pd.DataFrame([{"test set": "Course sample — unseen machines (5-fold CV)", "attack_recall": ref["attack_recall"],
                           "false_alarm_rate": ref["fpr"]}])
results = pd.concat([reference, results], ignore_index=True)
results.to_csv(MET / "larger_dataset_results.csv", index=False)

# Alert burden at the default threshold vs the calibrated one
real = scored["type"].values != "normal"
default_alerts = scored["attack_score"].values >= 0.5
burden = pd.DataFrame([
    {"threshold": "default 0.5", "attack_recall": default_alerts[real].mean(), "false_alarm_rate": default_alerts[~real].mean(),
     "false_alarms": int(default_alerts[~real].sum())},
    {"threshold": f"calibrated {THRESHOLD:.3f} (final)", "attack_recall": (scored["predicted"].values != "normal")[real].mean(),
     "false_alarm_rate": (scored["predicted"].values != "normal")[~real].mean(), "false_alarms": int((scored["predicted"].values != "normal")[~real].sum())},
])
burden.to_csv(MET / "threshold_alert_burden.csv", index=False)
print(burden.round(4).to_string(index=False))
results.round(4)

# %% [markdown]
# **Reading.** Attacks still get caught at scale: 93.6% of 3.4 million attack flows raise an alert and, when they do,
# the family is right 91% of the time (better than on the course sample for DoS and backdoor). False alarms are a
# different story: they stay low in three of the four time windows (0.2%, 0.9%, 2.9%) but reach **68% in the last
# window** (`Network_dataset_22`), giving 37.5% overall — about 160,000 false alarms in four files. The 1.4% measured
# on the course sample does **not** carry over to the full capture. Raising the threshold is not the answer: at the
# default 0.5 the false-alarm rate is even higher (46%).

# %% [markdown]
# ## 5. Per attack type: course sample vs larger dataset

# %%
cv = pd.read_csv(PROJECT_ROOT / "results" / "final" / "metrics" / "final_per_class.csv").set_index("class")
per_class = []
for cls, g in scored.groupby("type"):
    flagged = g["predicted"] != "normal"
    per_class.append({"class": cls, "flows_larger": len(g),
                      "alerted_larger": flagged.mean() if cls != "normal" else np.nan,
                      "false_alarm_rate_larger": flagged.mean() if cls == "normal" else np.nan,
                      "family_correct_larger": (g["predicted"] == cls).mean(),
                      "alerted_course_cv": cv.loc[cls, "alerted_any_family"] if cls in cv.index else np.nan,
                      "family_correct_course_cv": cv.loc[cls, "recall"] if cls in cv.index else np.nan,
                      "most_common_label_given": g["predicted"].value_counts().index[0]})
per_class = pd.DataFrame(per_class)
per_class.to_csv(MET / "per_class_larger_vs_course.csv", index=False)
confusion = pd.crosstab(scored["type"], scored["predicted"])
confusion.to_csv(MET / "confusion_larger_dataset.csv")
per_class.round(3)

# %% [markdown]
# ## 6. Figure

# %%
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
attacks = per_class[per_class["class"] != "normal"].set_index("class")
x = np.arange(len(attacks))
fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.bar(x - 0.2, attacks["alerted_course_cv"] * 100, 0.38, color="#9a9a9a", label="Course sample, unseen machines (CV)")
ax.bar(x + 0.2, attacks["alerted_larger"] * 100, 0.38, color="#2a78d6", label="Larger dataset (3.9M new flows)")
for xi, v in zip(x, attacks["alerted_larger"]):
    ax.text(xi + 0.2, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=7)
ax.set_xticks(x, attacks.index)
ax.set_ylabel("% of attack flows alerted")
ax.set_ylim(0, 128)
normal_fa = per_class.set_index("class").loc["normal", "false_alarm_rate_larger"]
ax.set_title(f"Attacks caught: course sample vs larger dataset (false alarms on larger: {normal_fa:.1%})", loc="left", fontsize=9, fontweight="bold")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(FIG / "course_vs_larger_by_class.png", dpi=220)
plt.close(fig)
print("Saved", (FIG / "course_vs_larger_by_class.png").relative_to(PROJECT_ROOT))

# %% [markdown]
# ## 7. Why the false alarms, and does a small amount of local data fix it?
# **Cause.** Almost all false alarms are in the last time window (`Network_dataset_22`): normal TCP flows in the
# Zeek state `OTH` (connection seen mid-stream, no handshake) are labelled *ransomware*. In the course sample, 68% of
# TCP `OTH` flows are ransomware, so the model learned "OTH ≈ ransomware". The course sample under-represents this
# kind of normal traffic.
#
# **Attempted fix (same idea as the UNSW-NB15 test).** Add a small labelled slice of the new traffic to the training
# data and retrain, keeping the same threshold:
# * **A — earlier windows:** course sample + 5% of files 1, 10 and 15 → test on file 22 (a later, unseen window).
# * **B — first hours of the new window:** course sample + the first 5% of file 22 by time (what an analyst team could
#   label in the first hours of deployment) → test on the remaining 95% of file 22.
# * **C / D — put the destination port back.** The falsely alarmed flows are single packets with no payload and no
#   duration: the flow statistics are the same as ransomware's. The visible difference is the service port (normal:
#   80/443/1880; ransomware: 445/4444). Ports were removed earlier because on the course sample they let the model
#   memorise machines; here we test whether the destination port is worth that risk.
# * **E / F — also re-calibrate the alert threshold** with the same 1% false-alarm rule, on a held-out slice of the new
#   window (first 2.5% trains, next 2.5% calibrates, the remaining 95% tests), with and without the port.

# %%
TS_COL = "ts"


def adaptation_experiment():
    import gc

    gc.collect()  # free memory from the scoring step before loading the large files again
    late, _ = load_aligned("Network_dataset_22")
    late = late.sort_values(TS_COL).reset_index(drop=True)
    cut = int(len(late) * 0.05)
    first_hours, later = late.iloc[:cut], late.iloc[cut:]
    first_hours, later = first_hours[HYBRID + ["dst_port", "type"]].copy(), later[HYBRID + ["dst_port", "type"]].copy()
    del late
    earlier = []
    for n in FILES[:3]:  # one file at a time: load, keep a 5% sample, free the rest
        earlier.append(load_aligned(n)[0].sample(frac=0.05, random_state=CONFIG["random_seed"])[HYBRID + ["type"]])
        gc.collect()
    earlier = pd.concat(earlier, ignore_index=True)

    def evaluate(name, train_frame, test_frame, cols=HYBRID, calibrate_on=None):
        m = random_forest(cols, train_frame).fit(train_frame[cols], train_frame["type"])
        threshold = THRESHOLD
        if calibrate_on is not None:  # 1% false-alarm rule, on normal flows the model did not train on
            normal = calibrate_on[calibrate_on["type"] == "normal"]
            threshold = float(np.quantile(decide(m, normal[cols], normal[RULE_COLUMNS], 1.0)["attack_score"], 0.99))
        out = decide(m, test_frame[cols], test_frame[RULE_COLUMNS], threshold)
        frame = test_frame[["type"]].assign(predicted=out["predicted"].values, attack_score=out["attack_score"].values)
        print(f"  {name} done")
        return {"model": name, "extra_training_flows": len(train_frame) - len(sample), "threshold": threshold, **metrics(frame)}

    with_port = HYBRID + ["dst_port"]
    base = sample[with_port + ["type"]]
    local = pd.concat([base, first_hours[with_port + ["type"]]], ignore_index=True)
    rows = [
        evaluate("Course sample only (as deployed)", base, later),
        evaluate("A: + 5% of earlier windows (files 1, 10, 15)", pd.concat([base, earlier[HYBRID + ["type"]]], ignore_index=True), later),
        evaluate("B: + first 5% of file 22 (first hours)", local, later),
        evaluate("C: course sample only, + destination port", base, later, with_port),
        evaluate("D: + first 5% of file 22, + destination port", local, later, with_port),
        evaluate("E: + first 2.5% of file 22, + destination port, threshold re-calibrated on next 2.5%",
                 pd.concat([base, first_hours.iloc[:cut // 2][with_port + ["type"]]], ignore_index=True), later, with_port,
                 calibrate_on=first_hours.iloc[cut // 2:]),
        evaluate("F: same as E without destination port",
                 pd.concat([base, first_hours.iloc[:cut // 2][with_port + ["type"]]], ignore_index=True), later, HYBRID,
                 calibrate_on=first_hours.iloc[cut // 2:]),
    ]
    return pd.DataFrame(rows)


adaptation = cached("adaptation", adaptation_experiment)
adaptation.to_csv(MET / "adaptation_fix.csv", index=False)
adaptation.round(4)

# %% [markdown]
# **Reading.**
# * More data alone does not help (A, B): the falsely alarmed flows look the same as ransomware to every feature the
#   model uses — single packets, no payload, no duration.
# * Adding the destination port is what helps (C, D): false alarms drop from 68% to 44% and, with a little local data
#   (D), the model ranks flows almost perfectly (ROC-AUC 0.99) and names the family correctly 99.5% of the time.
# * The alert threshold does not travel across time (E, F): a threshold set on the first hours of the window gives
#   *more* false alarms later, because the normal traffic itself changes during the day.
#
# **Conclusion for deployment.** The course sample overstates how ready the model is. Before use on new traffic it
# needs (1) local labelled data, (2) the destination port reconsidered as a feature (with its memorisation risk
# checked on unseen machines), and (3) a threshold that is re-checked continuously by the monitoring loop, not set
# once. This is exactly the drift the PSI monitor in the workflow is designed to flag.

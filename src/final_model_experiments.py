# %% [markdown]
# # 07 — Final System: Two-Stage Test, Privacy, Adaptive Evasion, Explanations
#
# This notebook completes the final-phase plan from the Interim Status Report.
#
# * **Section 2 — two-stage detector (tested alternative).** Stage 1 decides *attack vs. normal*; stage 2, trained
#   on attack flows only, names the family, says "uncertain" when it is not confident, and has a MITM rescue path.
#   **Outcome: it did not beat the single-stage hybrid from notebook 06, which stays as the final system.**
# * **Section 3 — per-class results** of the final system on unseen hosts.
# * **Section 4 — privacy test:** what we lose by dropping fields that can carry personal data
#   (`dns_query`, `http_uri`, `http_user_agent`).
# * **Section 5 — adaptive (mimicry) evasion** and adversarial training.
# * **Section 6 — SHAP explanations**, **section 7 — saved final model**, **section 8 — master results table**,
#   **section 9 — figures**.
#
# All evaluation is host-grouped 5-fold (same folds as notebooks 05–06): test devices are never seen in training.
# Every threshold is chosen on validation hosts inside the training fold. Runtime: about 25–35 minutes.

# %%
from pathlib import Path
import json
import pickle
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name in ("notebooks", "src") else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from ids_common import HIGH_SPECIFICITY_RULES, RULE_COLUMNS, SEED, decide, feature_sets, load_dedup, mimicry, normal_profile, perturb, tree_preprocessor  # noqa: E402

CONFIG = json.loads((PROJECT_ROOT / "configs" / "status_report_config.json").read_text())
import os
SMOKE = bool(os.environ.get("SMOKE"))  # quick test on a small sample
OUT = PROJECT_ROOT / "results" / ("final_smoke" if SMOKE else "final")
MET, FIG, CACHE = OUT / "metrics", OUT / "figures", OUT / "cache"
for folder in (MET, FIG, CACHE):
    folder.mkdir(parents=True, exist_ok=True)
MODELS = PROJECT_ROOT / "models" / ("final_smoke" if SMOKE else "final")
MODELS.mkdir(parents=True, exist_ok=True)

TARGET_FPR = 0.01          # stage-1 false-alarm budget
RESCUE_EXTRA_FPR = 0.003   # extra false alarms allowed for the MITM rescue path
FAMILY_ACCURACY_GOAL = 0.90
PRIVACY_FIELDS = ["dns_query", "http_uri", "http_user_agent"]


def cached(name, compute):
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    start = time.perf_counter()
    result = compute()
    path.write_bytes(pickle.dumps(result))
    print(f"[{name}] finished in {time.perf_counter() - start:.0f}s")
    return result


df, FEATURES = load_dedup(PROJECT_ROOT / CONFIG["data_path"])
if SMOKE:
    df = df.groupby("type", group_keys=False).sample(frac=0.08, random_state=SEED).reset_index(drop=True)
SETS = feature_sets(FEATURES)
HYBRID = SETS["hybrid"]
PRIVATE = [c for c in HYBRID if c not in PRIVACY_FIELDS]
y = df["type"].values
host_folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y, df["src_ip"].values))
FAMILIES = sorted(c for c in df["type"].unique() if c != "normal")
print(f"{len(df):,} flows, {len(HYBRID)} features (hybrid), {len(PRIVATE)} without privacy fields")

# %% [markdown]
# ## 1. Building blocks

# %%
def forest(cols, frame, n=200):
    rf = RandomForestClassifier(n_estimators=n, max_depth=20, min_samples_leaf=2, max_features="sqrt",
                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    return Pipeline([("pre", tree_preprocessor(cols, frame)), ("model", rf)])


def proba_frame(model, X, classes):
    p = pd.DataFrame(model.predict_proba(X), columns=model.classes_, index=X.index)
    return p.reindex(columns=classes, fill_value=0.0)


def fit_two_stage(train, cols, n=200):
    s1 = forest(cols, train, n).fit(train[cols], (train["type"] != "normal").astype(int))
    attacks = train[train["type"] != "normal"]
    s2 = forest(cols, attacks, n).fit(attacks[cols], attacks["type"])
    return s1, s2


def scores(s1, s2, frame, cols):
    return s1.predict_proba(frame[cols])[:, 1], proba_frame(s2, frame[cols], FAMILIES)


def two_stage_decide(s1_score, p2, rules, params):
    """Final decision for each flow (see the notebook intro)."""
    high_rule = rules[HIGH_SPECIFICITY_RULES].sum(axis=1).values > 0
    any_rule = rules[RULE_COLUMNS].sum(axis=1).values > 0
    p_mitm = p2["mitm"].values
    family = p2.columns.values[p2.values.argmax(axis=1)]
    family = np.where(p_mitm >= params["t_mitm"], "mitm", family)
    confident = (p2.values.max(axis=1) >= params["t_conf"]) | (family == "mitm")
    family = np.where(confident, family, "uncertain")
    alert = s1_score >= params["t1"]
    rescue = (~alert) & (s1_score >= params["t_low"]) & any_rule & (p_mitm >= params["t_mitm"])
    label = np.where(alert, family, "normal")
    label = np.where(rescue | high_rule, "mitm", label)
    return label


def choose_params(train, cols):
    """Choose all thresholds on held-out *training* hosts (inner 3-fold host split)."""
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    s1_oof = np.zeros(len(train))
    p2_oof = pd.DataFrame(0.0, index=train.index, columns=FAMILIES)
    for a, b in inner.split(train, train["type"], train["src_ip"]):
        s1, s2 = fit_two_stage(train.iloc[a], cols, n=100)
        s, p = scores(s1, s2, train.iloc[b], cols)
        s1_oof[b] = s
        p2_oof.iloc[b] = p.values
    truth = train["type"].values
    normal = truth == "normal"
    rules = train[RULE_COLUMNS]
    params = {"t1": float(np.quantile(s1_oof[normal], 1 - TARGET_FPR)), "t_conf": 0.0}
    params["t_low"] = params["t1"]

    def mitm_f1(pred):
        tp = ((pred == "mitm") & (truth == "mitm")).sum()
        p = tp / max((pred == "mitm").sum(), 1)
        r = tp / max((truth == "mitm").sum(), 1)
        return 2 * p * r / (p + r) if p + r else 0.0

    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    params["t_mitm"] = float(max(grid, key=lambda t: mitm_f1(two_stage_decide(s1_oof, p2_oof, rules, {**params, "t_mitm": t}))))

    base_fpr = (two_stage_decide(s1_oof, p2_oof, rules, params)[normal] != "normal").mean()
    best = (mitm_f1(two_stage_decide(s1_oof, p2_oof, rules, params)), params["t1"])
    for q in (0.95, 0.96, 0.97, 0.98, 0.985):
        t_low = float(np.quantile(s1_oof[normal], q))
        pred = two_stage_decide(s1_oof, p2_oof, rules, {**params, "t_low": t_low})
        if (pred[normal] != "normal").mean() <= base_fpr + RESCUE_EXTRA_FPR and mitm_f1(pred) > best[0]:
            best = (mitm_f1(pred), t_low)
    params["t_low"] = best[1]

    attack_rows = ~normal & (s1_oof >= params["t1"])
    fam = p2_oof.columns.values[p2_oof.values.argmax(axis=1)]
    for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
        conf = attack_rows & (p2_oof.values.max(axis=1) >= t)
        if conf.sum() and (fam[conf] == truth[conf]).mean() >= FAMILY_ACCURACY_GOAL:
            params["t_conf"] = t
            break
    else:
        params["t_conf"] = 0.9
    return params


def summarize(truth, pred):
    truth, pred = np.asarray(truth), np.asarray(pred)
    real, flagged = truth != "normal", pred != "normal"
    present = sorted(set(truth))
    rep = classification_report(truth, pred, labels=present, output_dict=True, zero_division=0)
    family_known = flagged & real & (pred != "uncertain")
    return {
        "attack_recall": (flagged & real).sum() / real.sum(),
        "fpr": (flagged & ~real).sum() / (~real).sum(),
        "macro_f1": rep["macro avg"]["f1-score"],
        "mitm_precision": rep.get("mitm", {}).get("precision", np.nan),
        "mitm_recall": rep.get("mitm", {}).get("recall", np.nan),
        "mitm_f1": rep.get("mitm", {}).get("f1-score", np.nan),
        "family_accuracy_when_named": (pred[family_known] == truth[family_known]).mean() if family_known.any() else np.nan,
        "share_family_uncertain": ((pred == "uncertain") & flagged).sum() / max(flagged.sum(), 1),
    }


# %% [markdown]
# ## 2. Tested alternative: two-stage detector (unseen hosts)

# %%
def run_two_stage(cols):
    pred = np.empty(len(df), dtype=object)
    rows = []
    for k, (tr, te) in enumerate(host_folds):
        start = time.perf_counter()
        train, test = df.iloc[tr], df.iloc[te]
        params = choose_params(train, cols)
        s1, s2 = fit_two_stage(train, cols)
        s, p = scores(s1, s2, test, cols)
        pred[te] = two_stage_decide(s, p, test[RULE_COLUMNS], params)
        rows.append({"fold": k, **params, "roc_auc_stage1": roc_auc_score((test["type"] != "normal").astype(int), s),
                     **summarize(test["type"], pred[te])})
        print(f"  fold {k}: {params}  ({time.perf_counter() - start:.0f}s)")
    return {"pred": pred, "folds": pd.DataFrame(rows)}


two_stage = cached("two_stage_hybrid", lambda: run_two_stage(HYBRID))
two_stage["folds"].to_csv(MET / "two_stage_folds.csv", index=False)

# Single-stage final system from notebook 06 (same folds, same thresholding rule)
SPOOF_MET = PROJECT_ROOT / "results" / "spoofing" / "metrics"
prev = pd.read_csv(SPOOF_MET / "spoofing_comparison_pooled.csv")
final_row = prev[prev["approach"].str.contains("final system")].iloc[0]
final_cm = pd.read_csv(SPOOF_MET / "final_system_confusion.csv", index_col=0)
attacks_cm = final_cm.drop(index="normal")
named = attacks_cm.drop(columns="normal").values.sum()
correct = sum(attacks_cm.loc[c, c] for c in attacks_cm.index)
single_family_accuracy = correct / named

two_stage_vs_single = pd.DataFrame([
    {"system": "Single-stage hybrid, calibrated (final)", **{k: final_row[k] for k in ["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]},
     "family_accuracy_when_named": single_family_accuracy, "share_family_uncertain": 0.0},
    {"system": "Two-stage hybrid (tested, not adopted)", **summarize(y, two_stage["pred"])},
])
two_stage_vs_single.to_csv(MET / "two_stage_vs_single_stage.csv", index=False)
two_stage_vs_single.round(4)

# %% [markdown]
# **Reading.** The two-stage design is worse on every headline metric. Its thresholds, picked on only 2–3 validation
# hosts per inner fold, swing from fold to fold (stage-1 threshold 0.80–0.96), and the "uncertain" label is applied
# to about 30% of alerts. When it does name a family it is right more often than the single-stage model, but
# the families it gets wrong (backdoor, DoS, XSS) come from one or two attacker machines, and a second stage cannot
# fix that: it is a data limitation. **Decision: keep the single-stage hybrid as the final system.**

# %% [markdown]
# ## 3. Final system on unseen hosts: per-class results

# %%
per_class = []
for cls in final_cm.index:
    tp = final_cm.loc[cls, cls]
    per_class.append({"class": cls, "flows": int(final_cm.loc[cls].sum()), "precision": tp / max(final_cm[cls].sum(), 1),
                      "recall": tp / final_cm.loc[cls].sum(),
                      "alerted_any_family": final_cm.loc[cls].drop("normal").sum() / final_cm.loc[cls].sum()})
per_class = pd.DataFrame(per_class)
# recall = right family; alerted_any_family = an alert was raised even if the family label is wrong
per_class.to_csv(MET / "final_per_class.csv", index=False)
per_class.round(3)

# %% [markdown]
# ## 4. Privacy test: drop fields that can carry personal data
# Same single-stage procedure as notebook 06, with `dns_query`, `http_uri` and `http_user_agent` removed.

# %%
def attack_score_of(model, X):
    p = model.predict_proba(X)
    return 1 - p[:, list(model.classes_).index("normal")]


def calibrated_threshold(train, cols, n_inner=100):
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof = np.zeros(len(train))
    for a, b in inner.split(train, train["type"], train["src_ip"]):
        m = forest(cols, train.iloc[a], n_inner).fit(train.iloc[a][cols], train.iloc[a]["type"])
        oof[b] = attack_score_of(m, train.iloc[b][cols])
    return float(np.quantile(oof[train["type"].values == "normal"], 1 - TARGET_FPR))


def run_single_stage(cols):
    pred = np.empty(len(df), dtype=object)
    for k, (tr, te) in enumerate(host_folds):
        train, test = df.iloc[tr], df.iloc[te]
        t = calibrated_threshold(train, cols)
        model = forest(cols, train).fit(train[cols], train["type"])
        pred[te] = decide(model, test[cols], test[RULE_COLUMNS], t)["predicted"].values
        print(f"  fold {k}: threshold {t:.3f}")
    return pred


private_pred = cached("single_stage_private", lambda: run_single_stage(PRIVATE))
privacy_table = pd.DataFrame([
    {"features": "All 42 features (final)", **{k: final_row[k] for k in ["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]}},
    {"features": "Without dns_query, http_uri, http_user_agent", **{k: v for k, v in summarize(y, private_pred).items() if k in ["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]}},
])
privacy_table.to_csv(MET / "privacy_ablation.csv", index=False)
privacy_table.round(4)

# %% [markdown]
# ## 5. Adaptive (mimicry) evasion against the final system
# **Attacker model.** The attacker knows what normal traffic typically looks like for the same protocol and service
# (median bytes, packets and duration — public knowledge for common protocols). They pad and slow their own side of
# each attack flow up to that normal profile. They cannot shrink their payload (the attack would stop working), and
# cannot change the victim's replies, the target service, or how the connection ends.
#
# Three versions of the final model per host-grouped fold, each with its own threshold calibrated to 1% false alarms
# on held-out training hosts (inner 3-fold, as in notebook 06): **standard**, **adversarially trained on random
# padding**, and **adversarially trained on random padding + mimicry**. Evasion rate = share of attacks the model
# caught that it misses after the change. 100-tree forests are used to keep runtime reasonable.

# %%
def adversarial_experiment():
    rng = np.random.default_rng(SEED)
    rows = []
    for k, (tr, te) in enumerate(host_folds):
        start = time.perf_counter()
        train, test = df.iloc[tr], df.iloc[te]
        profile = normal_profile(train)
        sampled = train[train["type"] != "normal"].sample(frac=0.3, random_state=SEED)
        random_aug = perturb(sampled, rng.integers(64, 1025, len(sampled)), rng.uniform(2, 10, len(sampled)))
        mimic_aug = mimicry(sampled, profile)
        variants = {
            "Standard": train,
            "Adversarial training (random padding)": pd.concat([train, random_aug], ignore_index=True),
            "Adversarial training (random + mimicry)": pd.concat([train, random_aug, mimic_aug], ignore_index=True),
        }
        test_attacks = test[test["type"] != "normal"]
        test_normal = test[test["type"] == "normal"]
        attacked = {"maximum padding": perturb(test_attacks, 1024, 10), "mimicry": mimicry(test_attacks, profile)}
        for name, data in variants.items():
            t = calibrated_threshold(data, HYBRID)
            model = forest(HYBRID, data, 100).fit(data[HYBRID], data["type"])

            def alerts(frame):
                return decide(model, frame[HYBRID], frame[RULE_COLUMNS], t)["is_attack"].values

            caught = alerts(test_attacks)
            evaded = {kind: caught & ~alerts(frame) for kind, frame in attacked.items()}
            fpr = float(alerts(test_normal).mean()) if len(test_normal) else np.nan
            for fam in FAMILIES + ["ALL"]:
                m = np.ones(len(test_attacks), bool) if fam == "ALL" else (test_attacks["type"].values == fam)
                if (m & caught).sum() == 0:
                    continue
                rows.append({"fold": k, "model": name, "family": fam, "attacks": int(m.sum()), "detected": int((m & caught).sum()),
                             "evaded_padding": int((m & evaded["maximum padding"]).sum()), "evaded_mimicry": int((m & evaded["mimicry"]).sum()),
                             "normal_flows": len(test_normal) if fam == "ALL" else np.nan, "false_alarms": fpr * len(test_normal) if fam == "ALL" else np.nan})
        print(f"  fold {k} done ({time.perf_counter() - start:.0f}s)")
    return pd.DataFrame(rows)


adv = cached("adversarial_final", adversarial_experiment)
adv.to_csv(MET / "adaptive_evasion_folds.csv", index=False)
ORDER = ["Standard", "Adversarial training (random padding)", "Adversarial training (random + mimicry)"]
overall = adv[adv["family"] == "ALL"].groupby("model")[["attacks", "detected", "evaded_padding", "evaded_mimicry", "normal_flows", "false_alarms"]].sum().reindex(ORDER)
overall["clean_recall"] = overall["detected"] / overall["attacks"]
overall["fpr"] = overall["false_alarms"] / overall["normal_flows"]
overall["evasion_padding"] = overall["evaded_padding"] / overall["detected"]
overall["evasion_mimicry"] = overall["evaded_mimicry"] / overall["detected"]
overall.to_csv(MET / "adaptive_evasion_summary.csv")
by_family = adv[adv["family"] != "ALL"].groupby(["family", "model"])[["detected", "evaded_mimicry"]].sum()
by_family = (by_family["evaded_mimicry"] / by_family["detected"]).unstack("model").reindex(columns=ORDER)
by_family.to_csv(MET / "adaptive_evasion_by_family.csv")
print(overall[["clean_recall", "fpr", "evasion_padding", "evasion_mimicry"]].round(4).to_string())
by_family.round(3)

# %% [markdown]
# ## 6. Explanations (SHAP) for the final model
# Explains the model as it will be deployed: a 100-tree version of the final model trained on all flows, explaining
# a stratified sample (500 normal + up to 150 per attack family). Host-grouped test folds cannot be used here,
# because each fold holds out whole attacker machines and so is missing several families.
# *Attack drivers* = impact on the model's "normal" output (what pushes a flow away from normal).
# *Family drivers* = impact on each family's own output, averaged over flows of that family.

# %%
def shap_explanations():
    import shap

    train = test = df
    model = forest(HYBRID, train, 100).fit(train[HYBRID], train["type"])
    pre, rf = model.named_steps["pre"], model.named_steps["model"]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    classes = list(rf.classes_)
    sample = pd.concat([test[test["type"] == "normal"].sample(min(500, (test["type"] == "normal").sum()), random_state=SEED)] +
                       [g.sample(min(len(g), 150), random_state=SEED) for c, g in test.groupby("type") if c != "normal"])
    values = shap.TreeExplainer(rf).shap_values(pre.transform(sample[HYBRID]))

    def cls_values(c):
        return values[classes.index(c)] if isinstance(values, list) else values[:, :, classes.index(c)]

    attack_drivers = pd.Series(np.abs(cls_values("normal")).mean(axis=0), index=names).sort_values(ascending=False)
    family = {}
    for c in classes:
        rows = sample["type"].values == c
        if c != "normal" and rows.any():
            family[c] = pd.Series(np.abs(cls_values(c)[rows]).mean(axis=0), index=names).sort_values(ascending=False).head(5)
    return attack_drivers, family


attack_drivers, family_shap = cached("shap_final", shap_explanations)
attack_drivers.rename("mean_abs_shap").to_csv(MET / "shap_attack_drivers.csv")
family_table = pd.DataFrame({c: list(s.index) for c, s in family_shap.items()}, index=[f"#{i}" for i in range(1, 6)]).T
family_table.to_csv(MET / "shap_top_features_by_family.csv")
print(attack_drivers.head(12).round(4).to_string())
family_table

# %% [markdown]
# ## 7. Save the final model (trained on all flows)
# Threshold = median of the five calibrated fold thresholds from notebook 06. Model files are large and not
# committed to Git; re-running this cell recreates `models/final/final_model.joblib`.

# %%
fold_thr = pd.read_csv(SPOOF_MET / "spoofing_comparison_folds.csv")
final_threshold = float(fold_thr[fold_thr["approach"].str.contains("final system")]["threshold"].median())
final_model = forest(HYBRID, df).fit(df[HYBRID], df["type"])
joblib.dump({"model": final_model, "features": HYBRID, "threshold": final_threshold, "high_specificity_rules": HIGH_SPECIFICITY_RULES},
            MODELS / "final_model.joblib", compress=3)
(MET / "final_model_settings.json").write_text(json.dumps({"threshold": final_threshold, "features": HYBRID, "n_estimators": 200, "max_depth": 20,
                                                          "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced_subsample", "random_state": SEED}, indent=2))
print(f"Saved models/final/final_model.joblib (threshold {final_threshold:.3f})")

# %% [markdown]
# ## 8. Master results table (all on unseen hosts)
# Part A: every model at its default threshold (notebook 05, mean over 5 folds).
# Part B: complete systems at their operating point (pooled predictions over the same 5 folds).

# %%
f05 = pd.read_csv(PROJECT_ROOT / "results" / "status_report" / "metrics" / "model_comparison_folds.csv")
f05 = f05[f05["split"] == "host_grouped"].copy()
f05["mitm_f1"] = 2 * f05["mitm_precision"] * f05["mitm_recall"] / (f05["mitm_precision"] + f05["mitm_recall"])
names05 = {"majority": "Majority class (baseline)", "logreg": "Logistic Regression", "random_forest": "Random Forest", "hist_gb": "Histogram Gradient Boosting", "isolation_forest": "Isolation Forest (unsupervised)"}
part_a = f05.groupby("model")[["attack_recall" if "attack_recall" in f05 else "recall", "fpr", "macro_f1", "mitm_f1", "roc_auc", "pr_auc", "latency_ms_per_1k"]].mean()
part_a = part_a.rename(columns={"recall": "attack_recall"}).reindex(list(names05)).rename(index=names05)
part_a.to_csv(MET / "master_table_models_default_threshold.csv")
part_b = pd.DataFrame([
    {"system": "ML only (RF, no ports), threshold 0.5", **prev[prev["approach"].str.startswith("ML only (RF")].iloc[0][["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]].to_dict()},
    {"system": "Spoofing rules only", **prev[prev["approach"] == "Spoofing rules only"].iloc[0][["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]].to_dict()},
    {"system": "ML only, calibrated threshold", **prev[prev["approach"].str.startswith("ML only, calibrated")].iloc[0][["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]].to_dict()},
    {"system": "FINAL: hybrid (RF + spoofing detectors), calibrated", **{k: final_row[k] for k in ["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]}},
    {"system": "Two-stage hybrid (tested, not adopted)", **{k: v for k, v in summarize(y, two_stage["pred"]).items() if k in ["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]}},
    {"system": "Final without privacy-sensitive fields", **privacy_table.iloc[1].drop("features").to_dict()},
])
part_b.to_csv(MET / "master_table_systems.csv", index=False)
print(part_a.round(4).to_string())
part_b.round(4)

# %% [markdown]
# ## 9. Figures

# %%
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold"})
BLUE, GREY, ORANGE, GREEN = "#2a78d6", "#9a9a9a", "#eb6834", "#1d9e75"

# Final confusion matrix (row %)
norm = final_cm.div(final_cm.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(5.2, 3.8))
im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(norm.shape[1]), norm.columns, rotation=45, ha="right", fontsize=7.5)
ax.set_yticks(range(norm.shape[0]), norm.index, fontsize=7.5)
for i in range(norm.shape[0]):
    for j in range(norm.shape[1]):
        v = norm.values[i, j]
        if v >= 0.02:
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.55 else "#222")
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_title("Final system on unseen hosts (row %)", fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(FIG / "final_confusion.png", dpi=220)
plt.close(fig)

# Baseline -> final
compare = pd.DataFrame({
    "Majority\nclass": [part_a.loc["Majority class (baseline)", "attack_recall"], part_a.loc["Majority class (baseline)", "fpr"], 0.0],
    "Logistic\nReg.": [part_a.loc["Logistic Regression", "attack_recall"], part_a.loc["Logistic Regression", "fpr"], part_a.loc["Logistic Regression", "mitm_f1"]],
    "Random\nForest": [part_a.loc["Random Forest", "attack_recall"], part_a.loc["Random Forest", "fpr"], part_a.loc["Random Forest", "mitm_f1"]],
    "Final\nsystem": [final_row["attack_recall"], final_row["fpr"], final_row["mitm_f1"]],
}, index=["Attacks caught", "False alarms", "MITM F1"])
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
for ax, metric, color in zip(axes, compare.index, [BLUE, ORANGE, GREEN]):
    vals = compare.loc[metric].values
    ax.bar(range(len(vals)), vals * (100 if metric != "MITM F1" else 1), color=[GREY, GREY, GREY, color])
    for i, v in enumerate(vals):
        ax.text(i, v * (100 if metric != "MITM F1" else 1) * 1.02 + (0.5 if metric != "MITM F1" else 0.01), f"{v:.1%}" if metric != "MITM F1" else f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(vals)), compare.columns, fontsize=6.5)
    ax.set_title(metric + (" (%)" if metric != "MITM F1" else ""), loc="left", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "baseline_vs_final.png", dpi=220)
plt.close(fig)

# SHAP attack drivers
top = attack_drivers.head(10)[::-1]
fig, ax = plt.subplots(figsize=(5.2, 2.9))
ax.barh(top.index, top.values, color=BLUE)
ax.set_xlabel("Mean |SHAP| (impact on the attack decision)")
ax.set_title("What makes a flow look like an attack", loc="left")
fig.tight_layout()
fig.savefig(FIG / "final_shap_attack_drivers.png", dpi=220)
plt.close(fig)

# Adaptive evasion
fig, ax = plt.subplots(figsize=(5.8, 2.6))
x = np.arange(len(overall))
ax.bar(x - 0.18, overall["evasion_padding"] * 100, 0.34, color=GREY, label="Maximum padding + 10× slow-down")
ax.bar(x + 0.18, overall["evasion_mimicry"] * 100, 0.34, color=ORANGE, label="Mimicry of normal traffic")
for xi, (a, b) in enumerate(zip(overall["evasion_padding"], overall["evasion_mimicry"])):
    ax.text(xi - 0.18, a * 100 + 1, f"{a:.1%}", ha="center", fontsize=7)
    ax.text(xi + 0.18, b * 100 + 1, f"{b:.1%}", ha="center", fontsize=7)
ax.set_xticks(x, ["Standard", "Adv. training\n(random)", "Adv. training\n(random + mimicry)"], fontsize=8)
ax.set_ylabel("% of caught attacks that evade")
ax.set_ylim(0, max(overall[["evasion_padding", "evasion_mimicry"]].max()) * 118)
ax.set_title("Evasion before and after defense (unseen hosts)", loc="left")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(FIG / "final_adaptive_evasion.png", dpi=220)
plt.close(fig)
print("Figures saved to", FIG.relative_to(PROJECT_ROOT))

# %% [markdown]
# ## 10. Subgroup (bias / proxy-risk) test
# There are no people in this data, so "subgroups" are the kinds of traffic and devices the detector serves. A fair
# detector should not bury one protocol, service or device in false alarms, or miss attacks on one service far more
# than others. We re-create the final system's out-of-fold predictions (same folds and thresholds as notebook 06)
# and break the errors down by service, protocol and source machine.

# %%
def final_system_predictions():
    thresholds = fold_thr[fold_thr["approach"].str.contains("final system")].set_index("fold")["threshold"]
    pred = pd.DataFrame(index=df.index, columns=["attack_score", "is_attack", "predicted"])
    for k, (tr, te) in enumerate(host_folds):
        train, test = df.iloc[tr], df.iloc[te]
        model = forest(HYBRID, train).fit(train[HYBRID], train["type"])
        out = decide(model, test[HYBRID], test[RULE_COLUMNS], thresholds[k])
        pred.iloc[te] = out[["attack_score", "is_attack", "predicted"]].values
        print(f"  fold {k} done")
    pred["fold"] = np.select([np.isin(np.arange(len(df)), te) for _, te in host_folds], range(5))
    return pred.astype({"attack_score": float, "is_attack": bool})


oof = cached("final_system_oof", final_system_predictions)
check = summarize(y, oof["predicted"].values)
print(f"Re-created final system: recall {check['attack_recall']:.4f}, FPR {check['fpr']:.4f} (notebook 06: {final_row['attack_recall']:.4f}, {final_row['fpr']:.4f})")

frame = df[["proto", "service", "src_ip", "type"]].assign(alert=oof["is_attack"].values, predicted=oof["predicted"].values)
frame["is_normal"] = frame["type"] == "normal"


def by_group(col, min_normal=200, min_attack=200):
    g = frame.groupby(col)
    out = pd.DataFrame({
        "normal_flows": g["is_normal"].sum(),
        "false_alarm_rate": g.apply(lambda d: d.loc[d["is_normal"], "alert"].mean() if d["is_normal"].any() else np.nan, include_groups=False),
        "attack_flows": g["is_normal"].apply(lambda s: (~s).sum()),
        "attacks_caught": g.apply(lambda d: d.loc[~d["is_normal"], "alert"].mean() if (~d["is_normal"]).any() else np.nan, include_groups=False),
    })
    out.loc[out["normal_flows"] < min_normal, "false_alarm_rate"] = np.nan
    out.loc[out["attack_flows"] < min_attack, "attacks_caught"] = np.nan
    return out.dropna(how="all", subset=["false_alarm_rate", "attacks_caught"]).sort_values("normal_flows", ascending=False)


subgroup_service = by_group("service")
subgroup_proto = by_group("proto")
subgroup_service.to_csv(MET / "subgroup_by_service.csv")
subgroup_proto.to_csv(MET / "subgroup_by_protocol.csv")

hosts = by_group("src_ip", min_normal=100, min_attack=100)
hosts.index = [f"host_{i:02d}" for i in range(len(hosts))]  # anonymised: no IP addresses in saved results
hosts.to_csv(MET / "subgroup_by_source_host.csv")
host_summary = pd.DataFrame({
    "hosts_with_100+_normal_flows": [hosts["false_alarm_rate"].notna().sum()],
    "false_alarm_rate_median": [hosts["false_alarm_rate"].median()],
    "false_alarm_rate_worst_host": [hosts["false_alarm_rate"].max()],
    "hosts_with_100+_attack_flows": [hosts["attacks_caught"].notna().sum()],
    "attacks_caught_median": [hosts["attacks_caught"].median()],
    "attacks_caught_worst_host": [hosts["attacks_caught"].min()],
})
host_summary.to_csv(MET / "subgroup_host_summary.csv", index=False)
print(subgroup_proto.round(3).to_string())
print(host_summary.round(3).to_string())
subgroup_service.round(3)

# %% [markdown]
# ## 11. Explicit train/test split (80/20)
# The headline numbers above come from 5-fold cross-validation. For a single, easy-to-read test set we also hold out
# 20% of the data once, two ways: (a) **random 20% of flows** and (b) **about 20% of source machines** (host-grouped,
# the realistic case; fold 1 of the five host-grouped folds). A plain random 20% of machines can leave most attack
# families out of the test set because each family comes from only a few machines. The final pipeline is trained on the 80% (threshold calibrated on validation machines inside it)
# and scored once on the 20%.

# %%
def explicit_split():
    from sklearn.model_selection import train_test_split

    rows = []
    splits = {
        "Random 80/20 (flows)": train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED),
        # first of the five host-grouped folds: about 20% of machines, stratified so every family is represented
        "Host-grouped 80/20 (machines)": host_folds[0],
    }
    reports = {}
    for name, (tr, te) in splits.items():
        train, test = df.iloc[tr], df.iloc[te]
        t = calibrated_threshold(train, HYBRID)
        model = forest(HYBRID, train).fit(train[HYBRID], train["type"])
        out = decide(model, test[HYBRID], test[RULE_COLUMNS], t)
        score = out["attack_score"].values
        rows.append({"split": name, "train_flows": len(tr), "test_flows": len(te), "test_attack_families": test.loc[test["type"] != "normal", "type"].nunique(),
                     "threshold": t, "roc_auc": roc_auc_score((test["type"] != "normal").astype(int), score),
                     **{k: v for k, v in summarize(test["type"], out["predicted"]).items() if k in ["attack_recall", "fpr", "macro_f1", "mitm_precision", "mitm_recall", "mitm_f1"]}})
        reports[name] = pd.DataFrame(classification_report(test["type"], out["predicted"], output_dict=True, zero_division=0)).T
        print(f"  {name} done")
    return pd.DataFrame(rows), reports


split_table, split_reports = cached("explicit_split", explicit_split)
split_table.to_csv(MET / "explicit_train_test_split.csv", index=False)
split_reports["Host-grouped 80/20 (machines)"].to_csv(MET / "explicit_split_host_grouped_class_report.csv")
split_table.round(4)

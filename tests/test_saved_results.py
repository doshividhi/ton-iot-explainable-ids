"""Check that the saved results behind the report exist and say what the report says."""
import pandas as pd
import pytest


def read(project_root, rel):
    path = project_root / rel
    if not path.exists():
        pytest.skip(f"{rel} not generated yet")
    return pd.read_csv(path)


def test_host_grouped_scores_are_lower_than_random_split(project_root):
    folds = read(project_root, "results/status_report/metrics/model_comparison_folds.csv")
    means = folds.groupby(["split", "model"])["macro_f1"].mean()
    for model in ("logreg", "random_forest", "hist_gb"):
        assert means["host_grouped", model] < means["random", model] - 0.2


def test_calibrated_system_keeps_false_alarms_low(project_root):
    pooled = read(project_root, "results/spoofing/metrics/spoofing_comparison_pooled.csv").set_index("approach")
    final = pooled.loc["Hybrid, calibrated threshold (final system)"]
    default = pooled.loc["ML only (RF, no ports), threshold 0.5"]
    assert final["fpr"] < 0.02 < default["fpr"]
    assert final["attack_recall"] > 0.95


def test_two_stage_was_not_adopted_for_a_reason(project_root):
    """The report says the two-stage design was tested and rejected; check the numbers back that up."""
    table = read(project_root, "results/final/metrics/two_stage_vs_single_stage.csv").set_index("system")
    single = table.loc["Single-stage hybrid, calibrated (final)"]
    two = table.loc["Two-stage hybrid (tested, not adopted)"]
    assert single["macro_f1"] > two["macro_f1"]
    assert single["mitm_f1"] > two["mitm_f1"]


def test_adversarial_training_reduces_mimicry_evasion(project_root):
    summary = read(project_root, "results/final/metrics/adaptive_evasion_summary.csv").set_index("model")
    standard = summary.loc["Standard", "evasion_mimicry"]
    defended = summary.loc["Adversarial training (random + mimicry)", "evasion_mimicry"]
    assert defended < standard / 2

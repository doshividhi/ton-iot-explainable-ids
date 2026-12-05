"""Data-integrity and leakage checks on the real dataset (skipped if the CSV is missing)."""
import hashlib

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from ids_common import SEED

EXPECTED_SHA256 = "26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974"


def test_dataset_is_the_documented_release(project_root):
    path = project_root / "data" / "train_test_network.csv"
    if not path.exists():
        import pytest
        pytest.skip("dataset not present")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_SHA256


def test_deduplication(dataset):
    df, features = dataset
    assert len(df) == 183_570
    assert not df[features].duplicated().any(), "exact feature duplicates must be removed before splitting"
    assert (df.groupby(df[features].apply(tuple, axis=1))["type"].nunique() == 1).all()


def test_no_identifiers_in_model_features(dataset):
    _, features = dataset
    assert not {"src_ip", "dst_ip", "label", "type"} & set(features)


def test_host_grouped_folds_never_share_a_device(dataset):
    df, _ = dataset
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, df["type"], df["src_ip"])
    seen_test_hosts = set()
    for tr, te in folds:
        train_hosts, test_hosts = set(df["src_ip"].values[tr]), set(df["src_ip"].values[te])
        assert not train_hosts & test_hosts, "a device appears in both training and test"
        assert set(df["type"].values[tr]) == set(df["type"].values), "every class must appear in training"
        assert not test_hosts & seen_test_hosts, "each device is tested exactly once"
        seen_test_hosts |= test_hosts
    assert seen_test_hosts == set(df["src_ip"])

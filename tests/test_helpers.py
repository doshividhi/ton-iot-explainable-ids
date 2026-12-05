"""Unit tests for shared helpers (no dataset needed)."""
import numpy as np
import pandas as pd

from ids_common import perturb, psi


def test_padding_keeps_byte_counts_consistent():
    flows = pd.DataFrame({"src_bytes": [0, 100], "src_pkts": [1, 2], "src_ip_bytes": [40, 180], "duration": [0.1, 1.0]})
    out = perturb(flows, 1024, 2.0)
    assert (out["src_bytes"] == flows["src_bytes"] + 1024).all()
    assert (out["src_pkts"] == flows["src_pkts"] + 1).all()          # 1,024 bytes fit in one extra packet
    assert (out["src_ip_bytes"] == flows["src_ip_bytes"] + 1024 + 40).all()
    assert np.allclose(out["duration"], flows["duration"] * 2)


def test_no_perturbation_changes_nothing():
    flows = pd.DataFrame({"src_bytes": [5], "src_pkts": [1], "src_ip_bytes": [45], "duration": [0.5]})
    pd.testing.assert_frame_equal(perturb(flows, 0, 1.0), flows.astype(float), check_dtype=False)


def test_psi_is_zero_for_identical_and_large_for_shifted_data():
    rng = np.random.default_rng(0)
    a = rng.lognormal(3, 1, 20_000)
    assert psi(a, a) < 0.01
    assert psi(a, a * 50) > 0.25

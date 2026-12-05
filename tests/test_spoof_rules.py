"""Unit tests for the MITM spoofing detectors (no dataset needed)."""
import pandas as pd

from ids_common import RULE_COLUMNS, spoof_rule_flags


def flow(**overrides):
    base = {"proto": "tcp", "service": "-", "src_port": 50000, "dst_port": 80, "dns_RA": "-", "dns_rcode": 0,
            "ssl_version": "-", "ssl_subject": "-", "conn_state": "SF", "dst_bytes": 0}
    base.update(overrides)
    return base


def flags(*rows):
    return spoof_rule_flags(pd.DataFrame(rows))


def test_ordinary_flow_triggers_nothing():
    assert flags(flow()).loc[0, RULE_COLUMNS].sum() == 0


def test_icmp_redirect_is_type_5():
    f = flags(flow(proto="icmp", src_port=5, dst_port=1), flow(proto="icmp", src_port=8, dst_port=0))
    assert f.loc[0, "rule_icmp_redirect"] == 1
    assert f.loc[1, "rule_icmp_redirect"] == 0


def test_port_5_over_tcp_is_not_a_redirect():
    assert flags(flow(proto="tcp", src_port=5)).loc[0, "rule_icmp_redirect"] == 0


def test_ttl_exceeded_is_icmp_type_11():
    assert flags(flow(proto="icmp", src_port=11)).loc[0, "rule_icmp_ttl_exceeded"] == 1


def test_rogue_dns_needs_recursion_flag_and_success():
    f = flags(flow(proto="udp", service="dns", dns_RA="T", dns_rcode=0),
              flow(proto="udp", service="dns", dns_RA="F", dns_rcode=0),
              flow(proto="udp", service="dns", dns_RA="T", dns_rcode=3))
    assert list(f["rule_dns_spoof"]) == [1, 0, 0]


def test_tls_strip_needs_completed_session_without_handshake():
    f = flags(flow(service="ssl", conn_state="SF", dst_bytes=500),
              flow(service="ssl", conn_state="SF", dst_bytes=500, ssl_version="TLSv12", ssl_subject="CN=example"),
              flow(service="ssl", conn_state="S0", dst_bytes=0))
    assert list(f["rule_tls_strip"]) == [1, 0, 0]

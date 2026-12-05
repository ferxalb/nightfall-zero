from scripts.genesis27m_accounting import account

from rina.architecture.config import FoundationConfig


def test_genesis27m_exact_parameter_compute_and_state_accounting():
    cfg = FoundationConfig.from_yaml("configs/models/genesis-27m.yaml")
    report = account(cfg)
    assert report["parameters"]["total"] == 26_727_060
    assert report["parameters"]["per_expert"] == 2_478_080
    assert report["parameters"]["active_parameter_uses_per_token"] == 11_858_580
    assert report["compute"]["forward_macs_per_token"] == 13_798_400
    assert report["memory"]["fp32_recurrent_state_bytes_per_sequence"] == 327_680
    assert report["initialization"]["alpha_half_lives_tokens"][0] == 8.0
    assert report["initialization"]["alpha_half_lives_tokens"][-1] == 512.0

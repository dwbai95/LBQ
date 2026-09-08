from pathlib import Path

import yaml

from config import load_config


def test_all_release_configs_only_expose_main_lbq_protocol():
    ablation_keys = {
        "neuron_model",
        "learnable_gamma",
        "learnable_dynamics",
        "gamma_init_mode",
        "gamma_param",
        "surrogate",
        "level_quantizer",
        "gamma_grad_mode",
        "gamma_grad_scale",
        "learnable_lambda_tail",
        "burst_reset_mode",
        "limiting_resting",
    }
    for path in Path("configs").glob("*.yaml"):
        config = load_config(path)
        assert config["n_max"] == 5
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert ablation_keys.isdisjoint(raw)

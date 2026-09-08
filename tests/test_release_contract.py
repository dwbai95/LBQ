from pathlib import Path

import pytest
import torch

from config import load_config
from model.spike_layer import CustomActivation


def test_all_release_configs_use_original_relsg_et():
    for path in Path("configs").glob("*.yaml"):
        config = load_config(path)
        assert config["surrogate"] == "relsg_et"
        assert config["n_max"] == 5


def test_unknown_surrogate_is_rejected():
    quantizer = CustomActivation(n=5, scaling=0.5, learnable_scaling=False)
    with pytest.raises(ValueError, match="Unknown LBQ surrogate"):
        quantizer(torch.ones(1), surrogate="unsupported")

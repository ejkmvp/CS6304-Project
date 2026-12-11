from pathlib import Path

import pytest
import torch

from kronos_poc.smoke import smoke_config, tiny_components


@pytest.fixture
def cfg(tmp_path):
    torch.set_num_threads(2)
    base = Path(__file__).resolve().parents[1] / "configs" / "poc.yaml"
    return smoke_config(tmp_path, base)


@pytest.fixture
def components(cfg):
    return tiny_components(cfg)

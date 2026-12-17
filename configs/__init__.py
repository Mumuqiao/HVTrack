from pathlib import Path

import yaml
from addict import Dict


def load_config(path):
    """Overlay the category-specific settings on the shared CXTrack3D configuration."""
    cfg = Dict(yaml.safe_load(Path(__file__).with_name("base.yaml").read_text()))
    cfg.update(Dict(yaml.safe_load(Path(path).read_text())))
    pooling = cfg.pop("context_pooling", True)
    layers = cfg.model_cfg.transformer_cfg.layers_cfg
    if isinstance(pooling, list):
        for layer, widths in zip(layers, pooling, strict=True):
            layer.sp_cfg = widths
    elif not pooling:
        for layer in layers:
            layer.sp_cfg = None
    data = cfg.dataset_cfg
    if (
        data.sequence_length < 2
        or min(cfg.model_cfg.train_templates, cfg.model_cfg.eval_templates) < 1
    ):
        raise ValueError("Tracking requires a template and at least one search frame")
    if data.preload_interval != "all" and data.preload_interval < 1:
        raise ValueError("preload_interval must be positive")
    cfg.freeze()
    return cfg

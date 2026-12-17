def create_model(cfg, log=None):
    from .HVTrack.model import HVTrack

    if cfg.model_type != "HVTrack":
        raise ValueError(f"Unknown model {cfg.model_type}")
    return HVTrack(cfg, log)

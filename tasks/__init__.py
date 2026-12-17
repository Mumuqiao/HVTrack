from .hvtrack_task import HVTrackTask


def create_task(cfg, log=None):
    if cfg.task_type != "HVTrackTask":
        raise ValueError(f"Unknown task {cfg.task_type}")
    return HVTrackTask(cfg, log)

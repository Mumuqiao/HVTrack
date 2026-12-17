from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR, StepLR


def create_scheduler(cfg, optimizer):
    options = dict(cfg)
    kind = options.pop("scheduler_type")
    schedulers = {
        "StepLR": StepLR,
        "MultiStepLR": MultiStepLR,
        "CosineAnnealingLR": CosineAnnealingLR,
    }
    return schedulers[kind](optimizer, **options)

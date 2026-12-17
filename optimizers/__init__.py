from torch.optim import SGD, Adam


def create_optimizer(cfg, params):
    options = dict(cfg)
    kind = options.pop("optimizer_type")
    return {"Adam": Adam, "SGD": SGD}[kind](params, **options)

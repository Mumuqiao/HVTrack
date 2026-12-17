"""Lightning task lifecycle and per-tracklet evaluation adapted from CXTrack3D."""

import json
import math
from pathlib import Path
from time import perf_counter

import pytorch_lightning as pl

from models import create_model
from optimizers import create_optimizer
from schedulers import create_scheduler

from .metrics import tracking_scores


class BaseTask(pl.LightningModule):
    def __init__(self, cfg, log):
        super().__init__()
        self.cfg = cfg
        self.model = create_model(cfg.model_cfg, log)
        self.predictions = []

    def configure_optimizers(self):
        optimizer = create_optimizer(self.cfg.optimizer_cfg, self.parameters())
        scheduler = create_scheduler(self.cfg.scheduler_cfg, optimizer)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def _evaluate(self, tracklet, test=False):
        start = perf_counter()
        boxes, targets = self.forward_on_tracklet(tracklet)
        runtime = (perf_counter() - start) / len(tracklet)
        scores = tracking_scores(
            boxes, targets, self.cfg.dataset_cfg.up_axis, self.cfg.eval_cfg.iou_space
        )
        mode = tracklet[0].get("mode")
        weight = len(tracklet) - 1 if mode else len(tracklet)
        if weight:
            self.log_dict(
                scores,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=weight,
                sync_dist=True,
            )
            if mode:
                self.log_dict(
                    {f"{mode}_{key}": value for key, value in scores.items()},
                    on_step=False,
                    on_epoch=True,
                    batch_size=weight,
                )
        self.log(
            "seconds_per_frame", runtime, on_epoch=True, batch_size=len(tracklet), sync_dist=True
        )
        if test:
            self.predictions.append([box.encode() for box in boxes])

    def validation_step(self, batch, batch_idx):
        self._evaluate(batch)

    def on_test_epoch_start(self):
        self.predictions.clear()

    def test_step(self, batch, batch_idx):
        self._evaluate(batch, test=True)

    def on_test_epoch_end(self):
        path = Path(self.trainer.default_root_dir) / "result.json"

        def encode(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value

        with path.open("w") as stream:
            results = [[[encode(x) for x in box] for box in track] for track in self.predictions]
            json.dump(results, stream, allow_nan=False)

"""Train or evaluate HVTrack using the CXTrack3D task and dataset interfaces."""

import argparse
import logging
import math
import os
from datetime import datetime
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from configs import load_config
from datasets import create_datasets
from tasks import create_task


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--phase", choices=("train", "test"), default="train")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--run_name")
    parser.add_argument("--data_root", help="Override dataset_cfg.data_root_dir")
    parser.add_argument("--interval", help="Frame stride or 'all'")
    parser.add_argument("--frame_offset", type=float, help="Search box enlargement in meters")
    parser.add_argument("--cpa_scoring", choices=("voting", "legacy_mean"), help="CPA ranking rule")
    parser.add_argument(
        "--validation_split", choices=("val", "test"), help="Checkpoint selection split"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--debug", action="store_true", help="Run a single batch per split")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpus", type=int, nargs="+")
    device.add_argument("--cpu", action="store_true")
    loading = parser.add_mutually_exclusive_group()
    loading.add_argument("--resume_from", help="Lightning checkpoint including trainer state")
    loading.add_argument("--weights", help="Initialize only model parameters from a state dict")
    args = parser.parse_args()
    if args.phase == "test":
        if not (args.resume_from or args.weights):
            parser.error("Testing requires --resume_from or --weights")
        if args.gpus and len(args.gpus) > 1:
            parser.error("Test on one device to preserve tracklet ordering")
    if args.interval and args.interval != "all":
        if not args.interval.isdecimal() or int(args.interval) < 1:
            parser.error("--interval must be positive or 'all'")
        args.interval = int(args.interval)
    if args.frame_offset is not None and (
        not math.isfinite(args.frame_offset) or args.frame_offset < 0
    ):
        parser.error("--frame_offset must be a finite nonnegative distance")
    return args


def load_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()})


def single_tracklet(batch):
    return batch[0]


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg.dataset_cfg.debug = args.debug
    if args.data_root:
        cfg.dataset_cfg.data_root_dir = args.data_root
    if args.interval:
        cfg.dataset_cfg.preload_interval = args.interval
    if args.frame_offset is not None:
        cfg.dataset_cfg.frame_offset = args.frame_offset
    if args.cpa_scoring:
        cfg.model_cfg.transformer_cfg.cpa_scoring = args.cpa_scoring
    if args.validation_split:
        cfg.train_cfg.validation_split = args.validation_split
    if args.debug:
        cfg.train_cfg.batch_size = 1
        cfg.train_cfg.max_epochs = 1
        cfg.train_cfg.num_workers = cfg.eval_cfg.num_workers = 0
    if args.seed is not None or args.debug:
        pl.seed_everything(args.seed if args.seed is not None else 1234)
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("HVTrack")
    task = create_task(cfg, log)
    if args.weights:
        load_weights(task.model, args.weights)
    train = args.phase == "train"
    cuda = not args.cpu and (args.gpus is not None or torch.cuda.is_available())
    stamp = os.environ.setdefault(
        "HVTRACK_RUN_TIME", datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    )
    root = (args.workspace / (args.run_name or args.config.stem) / stamp).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        (root / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    settings = cfg.train_cfg
    callbacks = []
    if train:
        callbacks = [
            ModelCheckpoint(
                dirpath=root / "checkpoints",
                monitor="precision",
                mode="max",
                save_top_k=settings.save_top_k,
                save_last=True,
                filename="best-{epoch}-{precision:.3f}-{success:.3f}",
            ),
            ModelCheckpoint(
                dirpath=root / "checkpoints",
                every_n_epochs=settings.save_per_epoch,
                filename="{epoch}",
                save_top_k=-1,
            ),
        ]
    trainer = pl.Trainer(
        accelerator="gpu" if cuda else "cpu",
        devices=args.gpus or 1,
        default_root_dir=str(root),
        logger=CSVLogger(str(root), name="metrics", version=0),
        callbacks=callbacks,
        enable_checkpointing=train,
        num_sanity_val_steps=0,
        max_epochs=settings.max_epochs,
        check_val_every_n_epoch=settings.val_per_epoch,
        limit_train_batches=1 if args.debug else 1.0,
        limit_val_batches=1 if args.debug else 1.0,
        limit_test_batches=1 if args.debug else 1.0,
        log_every_n_steps=1,
    )

    def eval_loader(split):
        dataset = create_datasets(cfg.dataset_cfg, split, log)
        return DataLoader(
            dataset, batch_size=1, num_workers=cfg.eval_cfg.num_workers, collate_fn=single_tracklet
        )

    if train:
        if settings.validation_split == "test" and cfg.dataset_cfg.dataset_type == "KITTIFull":
            log.warning(
                "Selecting checkpoints on KITTI test scenes. Use --validation_split val "
                "to keep the test scenes independent."
            )
        dataset = create_datasets(cfg.dataset_cfg, "train", log)
        loader = DataLoader(
            dataset,
            batch_size=settings.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=settings.num_workers,
            pin_memory=cuda,
        )
        trainer.fit(
            task, loader, eval_loader(settings.validation_split), ckpt_path=args.resume_from
        )
    else:
        trainer.test(task, eval_loader("test"), ckpt_path=args.resume_from)


if __name__ == "__main__":
    main()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from pyquaternion import Quaternion

from configs import load_config
from datasets import create_datasets
from datasets.nuscenes_full import NuScenesFull
from datasets.sequence import subsample_tracklet
from datasets.utils import BoundingBox, PointCloud
from main import load_weights, main
from models import create_model
from models.HVTrack.backbone import farthest_indices
from modules.transformer_layer import attention_votes
from tasks import create_task
from tasks.hvtrack_task import frame_losses
from tasks.metrics import tracking_scores

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def config(name="kitti_car"):
    return load_config(CONFIGS / f"hvtrack_{name}_cfg.yaml")


class HVTrackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(12)
        np.random.seed(12)

    @torch.no_grad()
    def test_pair_for_all_categories(self):
        paths = sorted(CONFIGS.glob("hvtrack_*_cfg.yaml"))
        self.assertEqual(len(paths), 11)
        for path in paths:
            with self.subTest(path=path):
                cfg = load_config(path)
                model = create_model(cfg.model_cfg).eval()
                pair = {
                    "template_pcd": torch.rand(1, 1024, 3),
                    "search_pcd": torch.rand(1, 1024, 3),
                    "template_mask_ref": torch.rand(1, 1024),
                }
                result = model(pair)
                self.assertEqual(result["refined_bboxes"].shape, (1, 128, 5))
                self.assertTrue(torch.isfinite(result["best_box"]).all())

    def test_saved_config_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            for name in ("kitti_car", "kitti_pedestrian", "nuscenes_pedestrian"):
                cfg = config(name)
                path.write_text(yaml.safe_dump(cfg.to_dict()))
                restored = load_config(path)
                self.assertEqual(restored, cfg)
                create_model(restored.model_cfg)

    def test_training_loaders(self):
        # Inspect the actual loaders passed to Lightning without starting workers.
        with tempfile.TemporaryDirectory() as folder:
            args = [
                "main.py",
                str(CONFIGS / "hvtrack_kitti_car_cfg.yaml"),
                "--cpu",
                "--workspace",
                folder,
            ]
            for extra, split in (([], "test"), (["--validation_split", "val"], "val")):
                with (
                    patch("sys.argv", args + extra),
                    patch("main.create_datasets", return_value=range(33)) as build,
                    patch("main.pl.Trainer") as trainer,
                    patch.dict("os.environ"),
                ):
                    main()
                    task, train, evaluation = trainer.return_value.fit.call_args.args
                    self.assertEqual(
                        [call.args[1] for call in build.call_args_list], ["train", split]
                    )
                    self.assertEqual(len(train), 2)
                    self.assertEqual(len(evaluation), 33)
                    settings = task.configure_optimizers()
                    self.assertIsInstance(settings["optimizer"], torch.optim.Adam)
                    scheduler = settings["lr_scheduler"]
                    self.assertEqual((scheduler.step_size, scheduler.gamma), (40, 0.2))

    def test_fps_skips_padding_after_initial_center(self):
        xyz = torch.zeros(3, 4, 3)
        xyz[0, :, 0] = torch.tensor([4.0, 0.01, 2.0, 3.0])
        xyz[1, :, 0] = torch.tensor([0.0, 0.01, 0.02, 3.0])
        expected = torch.tensor([[0, 2, 3], [0, 3, 3], [0, 0, 0]])
        torch.testing.assert_close(farthest_indices(xyz, 3), expected)

    def test_attention_votes(self):
        # Each row sums to one. The two template columns receive mass 1 and 2.
        attention = torch.tensor([[0.75, 0.25], [0.25, 0.75], [0.0, 1.0]])
        batch = torch.stack((attention, attention.flip(0))).requires_grad_()
        expected = torch.tensor([0.4375, 0.3125, 0.25])
        votes = attention_votes(batch)
        self.assertFalse(votes.requires_grad)
        torch.testing.assert_close(votes, torch.stack((expected, expected.flip(0))))
        torch.testing.assert_close(attention_votes(batch.flip(2)), votes)
        torch.testing.assert_close(attention_votes(batch.repeat(1, 1, 8)), votes)
        sparse = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float16)
        torch.testing.assert_close(attention_votes(sparse), torch.tensor([[0.25, 0.25]]))

    @torch.no_grad()
    def test_voting_preserves_bea_features_and_checkpoint_layout(self):
        cfg = config().model_cfg
        voting = create_model(cfg)
        cfg.transformer_cfg.cpa_scoring = "legacy_mean"
        legacy = create_model(cfg)
        legacy.load_state_dict(voting.state_dict(), strict=True)
        inputs = [torch.randn(n, 2, 128) for n in (128, 96, 768)]
        current = voting.transformer.layers[0].c_attn
        original = legacy.transformer.layers[0].c_attn
        torch.manual_seed(42)
        train = current.train()(*inputs)
        torch.manual_seed(42)
        reference = original.train()(*inputs)
        evaluation = current.eval()(*inputs)
        for (feat, attn), (old_feat, old_attn), (_, eval_attn) in zip(
            train, reference, evaluation, strict=True
        ):
            torch.testing.assert_close(feat, old_feat, rtol=0, atol=0)
            torch.testing.assert_close(attn, eval_attn, rtol=0, atol=0)
            self.assertFalse(torch.equal(attn, old_attn))
            votes = attention_votes(attn)
            torch.testing.assert_close(votes.sum(1), torch.ones(2))
            self.assertTrue((votes.std(1) > 1e-6).all())

    def test_temporal_gradients_and_weights(self):
        cfg = config()
        model = create_model(cfg.model_cfg)
        batch = {
            "template_pcd": torch.randn(2, 256, 3),
            "search_pcd": torch.randn(2, 3, 256, 3),
            "template_mask_ref": torch.rand(2, 256),
            "template_alpha": torch.randn(2, 2),
        }
        predictions = model(batch)
        self.assertEqual(len(predictions), 3)
        total = 0
        for prediction in predictions:
            # Give the first proposal a positive target so the angle head is exercised.
            target = torch.cat((prediction["center_xyz"][:, 0].detach(), torch.zeros(2, 1)), 1)
            losses = frame_losses(prediction, torch.ones(2, 256), target, torch.zeros(2, 2))
            total += sum(losses.values())
        total.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            torch.save(
                {"state_dict": {"model." + k: v for k, v in model.state_dict().items()}}, path
            )
            other = create_model(cfg.model_cfg)
            load_weights(other, path)
            torch.testing.assert_close(other.state_dict(), model.state_dict())

    def test_eight_frame_training_feedback(self):
        cfg = config()
        model = create_model(cfg.model_cfg).train()
        histories, encoded = [], []
        model.transformer.register_forward_pre_hook(lambda _, args: histories.append(args[1]))
        model.backbone_net.register_forward_pre_hook(lambda _, args: encoded.append(len(args[0])))
        predictions = model(
            {
                "template_pcd": torch.randn(1, 256, 3),
                "template_mask_ref": torch.rand(1, 256),
                "template_alpha": torch.tensor([[0.6, 0.8]]),
                "search_pcd": torch.randn(1, 7, 256, 3),
            }
        )
        self.assertEqual(encoded, [8])
        self.assertEqual(len(predictions), 7)
        self.assertEqual(list(map(len, histories)), [0, 1, 2, 2, 2, 2, 2, 2])
        for history, pred in zip(histories[2:], predictions[:-1], strict=True):
            latest = history[-1]
            self.assertEqual(len(latest.features), 2)
            torch.testing.assert_close(latest.mask, pred["search_mask_pred"].sigmoid())
            winner = pred["refined_bboxes"][0, :, 4].argmax()
            torch.testing.assert_close(latest.alpha[0], pred["estimation_alpha"][0, winner])
            self.assertFalse(latest.alpha.requires_grad)
        previous = histories[-1][-1]
        grads = torch.autograd.grad(
            predictions[-1]["center_xyz"].sum(), (previous.mask, *previous.features)
        )
        for grad in grads:
            self.assertGreater(grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_online_and_clip_agree(self):
        # Use unpooled attention to isolate temporal feedback from ranking ties.
        model = create_model(config("kitti_pedestrian").model_cfg).eval()
        first = {
            "template_pcd": torch.randn(1, 256, 3),
            "template_mask_ref": torch.rand(1, 256),
            "template_alpha": torch.tensor([[0.6, 0.8]]),
        }
        search = torch.randn(1, 8, 256, 3)
        clip = model({**first, "search_pcd": search})
        encoded = []
        model.backbone_net.register_forward_pre_hook(lambda _, args: encoded.append(len(args[0])))
        history = model(first)["templates"]
        for i, pred in enumerate(clip):
            result = model({"templates": history, "search_pcd": search[:, i]})
            history = result["templates"]
            self.assertEqual(len(history), min(i + 2, 6))
            for key in ("refined_bboxes", "search_mask_pred", "estimation_alpha"):
                torch.testing.assert_close(result[key], pred[key], atol=1e-5, rtol=1e-5)
        self.assertEqual(encoded, [1] * 9)

    @torch.no_grad()
    def test_attention_token_counts(self):
        model = create_model(config().model_cfg).eval()
        layer = model.transformer.layers[0]
        scales, contexts = [], []
        layer.c_attn.register_forward_pre_hook(lambda _, args: scales.append(tuple(map(len, args))))
        layer.s_attn.register_forward_pre_hook(lambda _, args: contexts.append(len(args[1])))
        model(
            {
                "template_pcd": torch.randn(1, 1024, 3),
                "template_mask_ref": torch.rand(1, 1024),
                "search_pcd": torch.randn(1, 2, 1024, 3),
            }
        )
        self.assertEqual(scales, [(128, 16, 128), (128, 16, 128), (128, 32, 256)])
        self.assertEqual(contexts, [4 + 32 + 16] * 3)
        ped = create_model(config("nuscenes_pedestrian").model_cfg)
        self.assertEqual([layer.f1.in_features for layer in ped.transformer.layers], [8, 4])

    @torch.no_grad()
    def test_template_limit_and_tracklet_isolation(self):
        cfg = config()
        task = create_task(cfg).eval()
        encoded = task.model.backbone_net(torch.randn(1, 256, 3))
        templates = (task.model.initial_template(encoded, torch.ones(1, 256)),)
        for _ in range(8):
            _, templates = task.model.track(encoded, templates)
        self.assertEqual(len(templates), cfg.model_cfg.eval_templates)
        box = BoundingBox([0.0, 0.0, 0.0], [2.0, 4.0, 2.0], Quaternion())
        frame = {"pcd": PointCloud(np.random.randn(3, 150)), "bbox": box}
        empty = {"pcd": PointCloud(np.empty((3, 0))), "bbox": box}
        boxes, _ = task.forward_on_tracklet([frame, empty, frame])
        self.assertEqual(boxes[1], box)
        other = BoundingBox([100.0, 0.0, 0.0], box.wlh, Quaternion())
        repeated, _ = task.forward_on_tracklet(
            [frame, dict(empty, bbox=other), dict(frame, bbox=other)]
        )
        np.testing.assert_allclose(boxes[-1].center, repeated[-1].center)
        self.assertEqual(
            tracking_scores([box], [box], [0, 0, 1], 3), {"precision": 100.0, "success": 100.0}
        )

    def test_intervals(self):
        frames = list(range(12))
        self.assertEqual(
            list(subsample_tracklet(frames, 5, False)),
            [[0, 5, 10], [1, 6, 11], [2, 7], [3, 8], [4, 9]],
        )
        mixed = list(subsample_tracklet(frames, "all", True))
        self.assertEqual(sum(map(len, mixed)), 5 * len(frames))
        self.assertEqual(
            list(subsample_tracklet(frames, "all", False)),
            list(subsample_tracklet(frames, 5, False)),
        )

    def test_kitti_sequence_cache_and_short_tracks(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = config().dataset_cfg
            cfg.debug, cfg.data_root_dir, cfg.preload_interval = True, folder, 2
            root = Path(folder)
            for name in ("calib", "label_02", "velodyne/0000"):
                (root / name).mkdir(parents=True)
            (root / "calib/0000.txt").write_text("Tr_velo_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n")
            with (root / "label_02/0000.txt").open("w") as labels:
                for i in range(15):
                    print(i, 0, "Car", 0, 0, 0, 0, 0, 0, 0, 2, 2, 4, 0, 1, 0, 0, file=labels)
                    np.random.randn(80, 4).astype("f").tofile(root / f"velodyne/0000/{i:06}.bin")
            for cache in (False, True, True):
                cfg.cache_train = cache
                dataset = create_datasets(cfg, "train", None)
                self.assertEqual(len(dataset), 8)
                sample = dataset[0]
                self.assertEqual(sample["search_pcd"].shape, (7, 1024, 3))
                self.assertEqual(sample["search_mask_gt"].shape, (7, 1024))
                self.assertEqual(sample["search_bbox_gt"].shape, (7, 4))
                self.assertEqual(sample["search_alpha_gt"].shape, (7, 2))

    def test_nuscenes_sensor_transform(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = NuScenesFull.__new__(NuScenesFull)
            dataset.cfg = config("nuscenes_car").dataset_cfg
            dataset.cfg.data_root_dir = folder
            np.array([1, 2, 3, 0, 0], dtype="f").tofile(Path(folder) / "scan.bin")
            pose = {"rotation": [1, 0, 0, 0], "translation": [2.0, 3.0, 0.0]}
            anno = dict(pose, size=[2, 4, 2])
            frame = dataset._build_frame((anno, "scan.bin", pose, pose))
            np.testing.assert_allclose(frame["pcd"].points[:, 0], [5, 8, 3])
            self.assertAlmostEqual(frame["alpha"], 0)
            frame = dataset._build_frame(
                (dict(anno, translation=[3, 3, 0]), "scan.bin", pose, pose)
            )
            self.assertAlmostEqual(frame["alpha"], np.pi / 2)

    def test_waymo_offsets(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = config("waymo_vehicle").dataset_cfg
            cfg.data_root_dir, cfg.preload_interval = folder, 2
            root = Path(folder)
            bench = root / "benchmark/validation/vehicle"
            for path in (bench, root / "gt_info", root / "pc/raw_pc"):
                path.mkdir(parents=True)
            track = {"id": "car", "frame_range": [0, 4], "segment_name": "segment"}
            for name in ("bench_list", "easy", "medium", "hard"):
                (bench / f"{name}.json").write_text(
                    json.dumps([track] if name in ("bench_list", "easy") else [])
                )
            np.savez(
                root / "gt_info/segment.npz",
                ids=[["car"]] * 5,
                bboxes=[[[i, 0.0, 0.0, 0.0, 4.0, 2.0, 2.0]] for i in range(5)],
            )
            np.savez(root / "pc/raw_pc/segment.npz", **{str(i): np.ones((5, 3)) for i in range(5)})
            tracks = create_datasets(cfg, "test", None)
            self.assertEqual(len(tracks), 2)
            self.assertEqual([f["bbox"].center[0] for f in tracks[0]], [0, 2, 4])
            self.assertEqual([f["bbox"].center[0] for f in tracks[1]], [1, 3])
            (root / "ego_info").mkdir()
            np.savez(root / "ego_info/segment.npz", **{str(i): np.eye(4) for i in range(5)})
            tracks = create_datasets(cfg, "test", None)
            self.assertAlmostEqual(tracks[1][0]["alpha"], np.pi / 2)

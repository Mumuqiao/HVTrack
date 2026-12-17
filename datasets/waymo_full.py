"""CXTrack3D Waymo validation benchmark with all temporal offsets."""

import bisect
import json
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

from .base_dataset import BaseDataset, EvalDatasetWrapper
from .sequence import lidar_alpha, subsample_tracklet
from .utils import BoundingBox, PointCloud


class WaymoFull(BaseDataset):
    def __init__(self, split_type, cfg, log):
        super().__init__(split_type, cfg, log)
        if split_type != "test":
            raise ValueError(
                "Waymo is evaluation-only. Use --phase test with a trained checkpoint."
            )
        self.root = Path(cfg.data_root_dir)
        folder = self.root / "benchmark" / "validation" / cfg.category_name.lower()
        if not folder.is_dir():
            folder = self.root / "benchmark" / cfg.category_name.lower()
        self.modes = {}
        for mode in ("easy", "medium", "hard"):
            for item in json.loads((folder / f"{mode}.json").read_text()):
                self.modes[item["id"]] = mode
        for item in json.loads((folder / "bench_list.json").read_text()):
            start, end = item["frame_range"]
            for indices in subsample_tracklet(range(start, end + 1), cfg.preload_interval, False):
                self.tracklet_annotations.append((item, indices))
        self.tracklet_ed_frame_id = np.cumsum([len(ids) for _, ids in self.tracklet_annotations])
        self.segment = None

    def get_dataset(self):
        return EvalDatasetWrapper(self, self.cfg, self.log)

    def num_tracklets(self):
        return len(self.tracklet_annotations)

    def num_frames(self):
        return int(self.tracklet_ed_frame_id[-1])

    def num_tracklet_frames(self, tracklet_id):
        return len(self.tracklet_annotations[tracklet_id][1])

    def get_tracklet_frame_id(self, idx):
        track = bisect.bisect_right(self.tracklet_ed_frame_id, idx)
        return track, idx - (self.tracklet_ed_frame_id[track - 1] if track else 0)

    def get_comp_template_pcd(self, tracklet_id):
        raise NotImplementedError("Waymo only provides evaluation tracklets")

    def get_frame(self, tracklet_id, frame_id):
        item, indices = self.tracklet_annotations[tracklet_id]
        idx = indices[frame_id]
        segment = item["segment_name"]
        if self.segment != segment:
            if self.segment is not None:
                self.points.close()
                if self.poses is not None:
                    self.poses.close()
            with np.load(self.root / "gt_info" / f"{segment}.npz", allow_pickle=True) as gt:
                self.ids, self.boxes = gt["ids"], gt["bboxes"]
            self.points = np.load(self.root / "pc" / "raw_pc" / f"{segment}.npz")
            path = self.root / "ego_info" / f"{segment}.npz"
            self.poses = np.load(path) if path.is_file() else None
            self.segment = segment
        box = self.boxes[idx][list(self.ids[idx]).index(item["id"])]
        bbox = BoundingBox(
            box[:3], [box[5], box[4], box[6]], Quaternion(axis=[0, 0, 1], angle=box[3])
        )
        alpha = 0.0
        if self.poses is not None:
            pose = Quaternion(matrix=self.poses[str(idx)])
            # Preserve the Waymo observation target convention used during transfer.
            alpha = lidar_alpha(bbox, pose.vector, Quaternion(axis=[0, 0, 1], angle=pose.angle))
        return {
            "pcd": PointCloud(self.points[str(idx)].T),
            "bbox": bbox,
            "alpha": alpha,
            "mode": self.modes[item["id"]],
        }

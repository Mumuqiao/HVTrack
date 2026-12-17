"""nuScenes keyframe tracklets in global coordinates."""

import os.path as osp
from typing import ClassVar

import numpy as np
from pyquaternion import Quaternion

from .base_dataset import AnnotatedDataset
from .sequence import lidar_alpha, subsample_tracklet
from .utils import BoundingBox, PointCloud


class NuScenesFull(AnnotatedDataset):
    categories: ClassVar = {
        "Bus": {"vehicle.bus.bendy", "vehicle.bus.rigid"},
        "Car": {"vehicle.car"},
        "Pedestrian": {
            "human.pedestrian.adult",
            "human.pedestrian.child",
            "human.pedestrian.construction_worker",
            "human.pedestrian.police_officer",
        },
        "Trailer": {"vehicle.trailer"},
        "Truck": {"vehicle.truck"},
    }

    def __init__(self, split_type, cfg, log):
        super().__init__(split_type, cfg, log)
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.splits import create_splits_scenes

        training = split_type == "train"
        split = "train_track" if training else "val"
        if cfg.debug:
            split = "mini_train" if training else "mini_val"
        scenes = set(create_splits_scenes()[split])
        nusc = NuScenes(
            version="v1.0-mini" if cfg.debug else "v1.0-trainval",
            dataroot=cfg.data_root_dir,
            verbose=False,
        )
        self.preload_interval = cfg.preload_interval
        for instance in nusc.instance:
            category = nusc.get("category", instance["category_token"])["name"]
            if category not in self.categories[cfg.category_name]:
                continue
            token = instance["first_annotation_token"]
            first = nusc.get("sample_annotation", token)
            sample = nusc.get("sample", first["sample_token"])
            if nusc.get("scene", sample["scene_token"])["name"] not in scenes:
                continue
            if not training and first["num_lidar_pts"] < 1:
                continue
            track = []
            while token:
                anno = nusc.get("sample_annotation", token)
                sample = nusc.get("sample", anno["sample_token"])
                lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
                token = anno["next"]
                if lidar["is_key_frame"]:
                    ego = nusc.get("ego_pose", lidar["ego_pose_token"])
                    sensor = nusc.get("calibrated_sensor", lidar["calibrated_sensor_token"])
                    track.append((anno, lidar["filename"], ego, sensor))
            self.tracklet_annotations.extend(
                subsample_tracklet(track, self.preload_interval, training)
            )
        self._index_tracklets()

    def _build_frame(self, record):
        anno, filename, ego, sensor = record
        box = BoundingBox(anno["translation"], anno["size"], Quaternion(anno["rotation"]))
        cloud = PointCloud.from_file(osp.join(self.cfg.data_root_dir, filename))
        for transform in (sensor, ego):
            cloud.rotate(Quaternion(transform["rotation"]).rotation_matrix)
            cloud.translate(np.asarray(transform["translation"]))
        return {
            "pcd": cloud,
            "bbox": box,
            "anno": anno,
            "alpha": lidar_alpha(box, ego["translation"], Quaternion(ego["rotation"])),
        }

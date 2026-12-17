import os.path as osp

import numpy as np
import pandas as pd
from pyquaternion import Quaternion
from tqdm import tqdm

from .base_dataset import AnnotatedDataset
from .sequence import subsample_tracklet
from .utils import BoundingBox, PointCloud


class KITTIFull(AnnotatedDataset):
    def __init__(self, split_type, cfg, log):
        super().__init__(split_type, cfg, log)

        assert cfg.category_name in ["Van", "Car", "Pedestrian", "Cyclist", "All"]

        if not cfg.debug:
            split_type_to_scene_ids = {
                "train": list(range(17)),
                "val": list(range(17, 19)),
                "test": list(range(19, 21)),
            }
        else:
            split_type_to_scene_ids = {"train": [0], "val": [18], "test": [19]}
        self.preload_interval = getattr(cfg, "preload_interval", 1)
        self.calibration_info = {}

        scene_ids = split_type_to_scene_ids[split_type]
        self.tracklet_annotations = self._build_tracklet_annotations(scene_ids)

        self._index_tracklets()

    def _build_tracklet_annotations(self, scene_ids):
        tracklet_annotations = []
        for scene_id in tqdm(scene_ids, desc=f"[{self.split_type.upper():>6}]Loading annos"):
            annotation_file_dir = osp.join(self.cfg.data_root_dir, f"label_02/{scene_id:04d}.txt")
            data = pd.read_csv(
                annotation_file_dir,
                sep=r"\s+",
                names=[
                    "frame",
                    "track_id",
                    "type",
                    "truncated",
                    "occluded",
                    "alpha",
                    "bbox_left",
                    "bbox_top",
                    "bbox_right",
                    "bbox_bottom",
                    "height",
                    "width",
                    "length",
                    "x",
                    "y",
                    "z",
                    "rotation_y",
                ],
            )

            if self.cfg.category_name == "All":
                data = data[
                    (data["type"] == "Car")
                    | (data["type"] == "Van")
                    | (data["type"] == "Pedestrian")
                    | (data["type"] == "Cyclist")
                ]
            else:
                data = data[data["type"] == self.cfg.category_name]

            data.insert(loc=0, column="scene", value=scene_id)
            track_ids = sorted(data.track_id.unique())
            for track_id in track_ids:
                tracklet_anno = data[data["track_id"] == track_id]
                tracklet_anno = tracklet_anno.sort_values(by=["frame"])
                tracklet_anno = [anno for index, anno in tracklet_anno.iterrows()]
                tracklet_annotations.extend(
                    subsample_tracklet(
                        tracklet_anno, self.preload_interval, self.split_type == "train"
                    )
                )
        return tracklet_annotations

    @staticmethod
    def _read_calibration_file(filepath):
        """Read in a calibration file and parse into a dictionary."""
        data = {}
        with open(filepath, "r") as f:
            for line in f:
                values = line.split()
                if not values:
                    continue
                # The only non-float values in these files are dates, which
                # we don't care about anyway
                try:
                    data[values[0].rstrip(":")] = np.array([float(x) for x in values[1:]]).reshape(
                        3, 4
                    )
                except ValueError:
                    pass
        return data

    def _build_frame(self, frame_anno):
        scene_id = frame_anno["scene"]
        frame_id = frame_anno["frame"]
        if scene_id in self.calibration_info:
            calib = self.calibration_info[scene_id]
        else:
            calib = self._read_calibration_file(
                osp.join(self.cfg.data_root_dir, f"calib/{scene_id:04d}.txt")
            )
            self.calibration_info[scene_id] = calib
        velo_to_cam = np.vstack((calib["Tr_velo_cam"], np.array([0, 0, 0, 1])))

        assert self.cfg.coordinate_mode in ["camera", "velodyne"]

        if self.cfg.coordinate_mode == "camera":
            bbox_center = [
                frame_anno["x"],
                frame_anno["y"] - frame_anno["height"] / 2,
                frame_anno["z"],
            ]
            size = [frame_anno["width"], frame_anno["length"], frame_anno["height"]]
            orientation = Quaternion(axis=[0, 1, 0], radians=frame_anno["rotation_y"]) * Quaternion(
                axis=[1, 0, 0], radians=np.pi / 2
            )
            bbox = BoundingBox(bbox_center, size, orientation)
        else:
            box_center_cam = np.array(
                [frame_anno["x"], frame_anno["y"] - frame_anno["height"] / 2, frame_anno["z"], 1]
            )
            # transform bb from camera coordinate into velo coordinates
            box_center_velo = np.dot(np.linalg.inv(velo_to_cam), box_center_cam)
            box_center_velo = box_center_velo[:3]
            size = [frame_anno["width"], frame_anno["length"], frame_anno["height"]]
            orientation = Quaternion(
                axis=[0, 0, -1], radians=frame_anno["rotation_y"]
            ) * Quaternion(axis=[0, 0, -1], degrees=90)
            bbox = BoundingBox(box_center_velo, size, orientation)
        try:
            pcd_file_dir = osp.join(
                self.cfg.data_root_dir, f"velodyne/{scene_id:04d}", f"{frame_id:06d}.bin"
            )
            pcd = PointCloud(np.fromfile(pcd_file_dir, dtype=np.float32).reshape(-1, 4).T)
            if self.cfg.coordinate_mode == "camera":
                pcd.transform(velo_to_cam)
        except FileNotFoundError:
            # in case the Point cloud is missing
            # (0001/[000177-000180].bin)
            pcd = PointCloud(np.array([[0, 0, 0]]).T)

        if self.cfg.coordinate_mode == "camera":
            alpha = Quaternion(axis=[0, 1, 0], radians=frame_anno["alpha"]) * Quaternion(
                axis=[1, 0, 0], radians=np.pi / 2
            )
        else:
            alpha = Quaternion(axis=[0, 0, -1], radians=frame_anno["alpha"]) * Quaternion(
                axis=[0, 0, -1], degrees=90
            )
        return {"pcd": pcd, "bbox": bbox, "anno": frame_anno, "alpha": alpha.radians}

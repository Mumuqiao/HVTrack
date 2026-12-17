"""Sequence training for HVTrack on temporally subsampled tracklets."""

import numpy as np
import torch
from pyquaternion import Quaternion

from .utils.pcd_utils import (
    crop_and_center_pcd,
    get_offset_box,
    get_pcd_in_box_mask,
    resample_pcd,
    transform_box,
)


def subsample_tracklet(frames, interval, training):
    if interval == "all":
        strides = (1, 2, 3, 5, 10) if training else (5,)
    else:
        strides = (interval,)
    for stride in strides:
        for start in range(min(stride, len(frames))):
            yield frames[start::stride]


def crop_frame(frame, reference, cfg, training, first=False):
    cloud = crop_and_center_pcd(
        frame["pcd"],
        reference,
        offset=cfg.frame_offset,
        offset2=cfg.frame_offset2,
        scale=cfg.frame_scale,
    )
    if training and cloud.nbr_points() < 5:
        return None
    if not training and not first and cloud.nbr_points() <= 1:
        return None
    return resample_pcd(cloud, cfg.frame_npts, is_training=training)


def lidar_alpha(box, ego_center, ego_orientation):
    """Store the magnitude of the wrapped viewing angle for a world-frame box."""
    center = ego_orientation.inverse.rotate(box.center - ego_center)
    yaw = box.orientation.radians * box.orientation.axis[-1]
    angle = yaw + np.arctan2(-center[0], center[1])
    return Quaternion(axis=[0, 0, 1], radians=np.arctan2(np.sin(angle), np.cos(angle))).radians


def observation_angle(frame, local_box):
    angle = frame.get("alpha", 0.0) * local_box.orientation.axis[-1]
    return np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)


class TrainDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, cfg, log):
        self.dataset = dataset
        self.cfg = cfg

    def __len__(self):
        return self.dataset.num_frames()

    def _sample(self, idx):
        track, anchor = self.dataset.get_tracklet_frame_id(idx)
        length = self.dataset.num_tracklet_frames(track)
        # Grow the contiguous clip from a random anchor, then optionally reverse time.
        ids = [anchor]
        candidates = set()
        while len(ids) < self.cfg.sequence_length:
            i = ids[-1]
            neighbors = set(range(max(0, i - 1), min(length, i + 2)))
            candidates = candidates.union(neighbors).difference(ids)
            ids.append(int(np.random.choice(list(candidates))))
        ids.sort(reverse=np.random.rand() < 0.5)

        clouds, masks, boxes, poses = [], [], [], []
        previous = None
        for i in ids:
            frame = self.dataset.get_frame(track, i)
            reference = frame["bbox"]
            use_z = self.cfg.train_cfg.use_z
            jitter = np.zeros(4 if use_z else 3)
            if self.cfg.train_cfg.use_augmentation:
                jitter = np.random.uniform(-0.3, 0.3, len(jitter))
                jitter[-1] *= 5 if self.cfg.degree else np.deg2rad(5)
            if previous is not None:
                reference = get_offset_box(
                    previous,
                    jitter,
                    use_z=use_z,
                    offset_max=self.cfg.offset_max,
                    degree=self.cfg.degree,
                )
            cloud = crop_frame(frame, reference, self.cfg, training=True)
            if cloud is None:
                return None
            previous = frame["bbox"]
            target = transform_box(previous, reference)
            rotation = target.orientation
            yaw = (rotation.degrees if self.cfg.degree else rotation.radians) * rotation.axis[-1]
            clouds.append(cloud.points.T)
            masks.append(get_pcd_in_box_mask(cloud, target, scale=self.cfg.model_scale))
            boxes.append([*target.center, yaw])
            poses.append(observation_angle(frame, target))

        def tensor(values):
            return torch.from_numpy(np.asarray(values, dtype=np.float32))

        return {
            "template_pcd": tensor(clouds[0]),
            "template_mask_ref": tensor(masks[0]),
            "template_alpha": tensor(poses[0]),
            "search_pcd": tensor(clouds[1:]),
            "search_mask_gt": tensor(masks[1:]),
            "search_bbox_gt": tensor(boxes[1:]),
            "search_alpha_gt": tensor(poses[1:]),
        }

    def __getitem__(self, idx):
        for _ in range(32):
            sample = self._sample(idx)
            if sample is not None:
                return sample
            idx = torch.randint(len(self), (1,)).item()
        raise RuntimeError("No valid training crop in 32 samples. Check point files and crop size.")

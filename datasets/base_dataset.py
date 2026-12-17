import bisect
import logging
import os
import os.path as osp
import pickle as pkl
import tempfile
from abc import ABC, abstractmethod

import torch
from tqdm import tqdm

from .sequence import TrainDatasetWrapper
from .utils.pcd_utils import crop_pcd_axis_aligned, merge_template_pcds


class BaseDataset(ABC):
    def __init__(self, split_type, cfg, log):
        super().__init__()
        assert split_type in ["train", "val", "test"]
        self.split_type = split_type
        self.tracklet_annotations = []
        self.tracklet_st_frame_id = []
        self.tracklet_ed_frame_id = []
        self.cfg = cfg
        self.log = log or logging.getLogger(__name__)

    @abstractmethod
    def get_dataset(self):
        raise NotImplementedError

    @abstractmethod
    def num_tracklets(self):
        raise NotImplementedError

    @abstractmethod
    def num_frames(self):
        raise NotImplementedError

    @abstractmethod
    def num_tracklet_frames(self, tracklet_id):
        raise NotImplementedError

    @abstractmethod
    def get_frame(self, tracklet_id, frame_id):
        raise NotImplementedError

    @abstractmethod
    def get_comp_template_pcd(self, tracklet_id):
        raise NotImplementedError

    @abstractmethod
    def get_tracklet_frame_id(self, idx):
        raise NotImplementedError


class EvalDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset: BaseDataset, cfg, log):
        super().__init__()
        self.dataset = dataset
        self.cfg = cfg
        self.log = log or logging.getLogger(__name__)

    def __len__(self):
        return self.dataset.num_tracklets()

    def __getitem__(self, idx):
        frames = []
        for i in range(self.dataset.num_tracklet_frames(idx)):
            frames.append(self.dataset.get_frame(idx, i))

        return frames


class AnnotatedDataset(BaseDataset):
    """Shared CXTrack3D frame index and optional preloaded tracklets."""

    def _index_tracklets(self):
        cfg, split_type = self.cfg, self.split_type
        self.preload_offset = cfg.preload_offset if split_type == "train" else -1
        self.cache = cfg.cache_train if split_type == "train" else cfg.cache_eval
        if split_type == "train":
            self.tracklet_annotations = [
                track for track in self.tracklet_annotations if len(track) >= cfg.sequence_length
            ]
        if not self.tracklet_annotations:
            raise ValueError(
                f"No {cfg.category_name} tracklets for {split_type} at interval {self.preload_interval}"
            )
        self.tracklet_num_frames = list(map(len, self.tracklet_annotations))
        for length in self.tracklet_num_frames:
            start = self.tracklet_ed_frame_id[-1] if self.tracklet_ed_frame_id else 0
            self.tracklet_st_frame_id.append(start)
            self.tracklet_ed_frame_id.append(start + length)
        self.tracklets = None
        if self.cache:
            self.tracklets = self._load_cache()

    def _load_cache(self):
        cfg = self.cfg
        path = osp.join(
            cfg.data_root_dir,
            f"HVTrack_v2_{type(self).__name__}_{cfg.category_name}_{self.split_type}_{cfg.coordinate_mode}_"
            f"{self.preload_offset}_{self.preload_interval}_{cfg.sequence_length}_{cfg.debug}.cache",
        )
        if osp.exists(path):
            self.log.info("Loading %s", path)
            with open(path, "rb") as stream:
                return pkl.load(stream)
        tracks = [
            [self._load_frame(anno) for anno in track]
            for track in tqdm(self.tracklet_annotations, desc="Loading point clouds")
        ]
        self.log.info("Saving %s", path)
        # Publish only complete caches when multiple training processes start together.
        with tempfile.NamedTemporaryFile(dir=cfg.data_root_dir, delete=False) as stream:
            pkl.dump(tracks, stream, protocol=pkl.HIGHEST_PROTOCOL)
        os.replace(stream.name, path)
        return tracks

    def _load_frame(self, annotation):
        frame = self._build_frame(annotation)
        if self.preload_offset > 0:
            frame["pcd"] = crop_pcd_axis_aligned(
                frame["pcd"], frame["bbox"], offset=self.preload_offset
            )
        return frame

    def get_dataset(self):
        if self.split_type == "train":
            return TrainDatasetWrapper(self, self.cfg, self.log)
        else:
            return EvalDatasetWrapper(self, self.cfg, self.log)

    def num_tracklets(self):
        return len(self.tracklet_annotations)

    def num_frames(self):
        return self.tracklet_ed_frame_id[-1]

    def num_tracklet_frames(self, tracklet_id):
        return self.tracklet_num_frames[tracklet_id]

    def get_frame(self, tracklet_id, frame_id):
        if self.tracklets is not None:
            return self.tracklets[tracklet_id][frame_id]
        return self._load_frame(self.tracklet_annotations[tracklet_id][frame_id])

    def get_comp_template_pcd(self, tracklet_id):
        frames = [
            self.get_frame(tracklet_id, i) for i in range(self.num_tracklet_frames(tracklet_id))
        ]
        return merge_template_pcds(
            [f["pcd"] for f in frames],
            [f["bbox"] for f in frames],
            offset=self.cfg.model_offset,
            scale=self.cfg.model_scale,
        )

    def get_tracklet_frame_id(self, idx):
        if not 0 <= idx < self.num_frames():
            raise IndexError(idx)
        tracklet_id = bisect.bisect_right(self.tracklet_ed_frame_id, idx)
        return tracklet_id, idx - self.tracklet_st_frame_id[tracklet_id]

from .kitti_full import KITTIFull
from .nuscenes_full import NuScenesFull
from .waymo_full import WaymoFull


def create_datasets(cfg, split_types, log):
    datasets = {cls.__name__: cls for cls in (KITTIFull, NuScenesFull, WaymoFull)}
    dataset = datasets[cfg.dataset_type]
    if isinstance(split_types, str):
        return dataset(split_types, cfg, log).get_dataset()
    return [dataset(split, cfg, log).get_dataset() for split in split_types]

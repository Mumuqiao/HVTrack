"""CXTrack3D tracking metrics, averaged over 21 thresholds."""

import numpy as np
from shapely.geometry import Polygon


def overlap_and_distance(a, b, up_axis, dim):
    vertical = int(np.argmax(np.abs(up_axis)))
    ground = [i for i in range(3) if i != vertical]

    def footprint(box):
        if vertical == 2:
            return Polygon(box.bottom_corners()[:2].T)
        return Polygon(box.corners()[ground].T[[0, 1, 5, 4]])

    first, second = footprint(a), footprint(b)
    intersection = first.intersection(second).area
    delta = a.center - b.center
    if dim == 2:
        return intersection / (first.area + second.area - intersection), np.linalg.norm(
            delta[ground]
        )
    # Follow the CXTrack3D benchmark convention for the vertical overlap.
    low = max(box.center[vertical] - box.wlh[2] for box in (a, b))
    high = min(box.center[vertical] for box in (a, b))
    intersection *= max(0, high - low)
    volume = np.prod(a.wlh) + np.prod(b.wlh) - intersection
    return np.clip(intersection / volume, 0, 1), np.linalg.norm(delta)


def tracking_scores(predictions, targets, up_axis, dim):
    pairs = [
        overlap_and_distance(a, b, up_axis, dim) for a, b in zip(predictions, targets, strict=True)
    ]
    iou, distance = np.asarray(pairs).T
    thresholds = np.linspace(0, 1, 21)
    success = (iou[:, None] >= thresholds).mean(0)
    precision = (distance[:, None] <= thresholds * 2).mean(0)

    def auc(curve):
        return float(50 * (curve[:-1] + curve[1:]).mean())

    return {"success": auc(success), "precision": auc(precision)}

"""HVTrack five-term sequence loss and one-pass tracking."""

import numpy as np
import torch
import torch.nn.functional as F

from datasets.sequence import crop_frame, observation_angle
from datasets.utils.pcd_utils import get_offset_box, get_pcd_in_box_mask, transform_box

from .base_task import BaseTask


def frame_losses(pred, mask, box, alpha):
    mask = mask.gather(1, pred["search_idx"])
    centers = pred["center_xyz"]
    refined = pred["refined_bboxes"]
    delta = centers - box[:, None, :3]
    positive = ((delta.square().sum(-1) + 1e-6).sqrt() < 0.3).to(centers)

    def masked_mean(errors, weights):
        return (errors.mean(-1) * weights).sum() / (weights.sum() + 1e-6)

    def regression(values, target):
        errors = F.smooth_l1_loss(values, target[:, None].expand_as(values), reduction="none")
        return masked_mean(errors, positive)

    scores = F.binary_cross_entropy_with_logits(
        refined[..., 4], positive, pos_weight=refined.new_tensor([2.0]), reduction="none"
    )
    return {
        "mask": F.binary_cross_entropy_with_logits(pred["search_mask_pred"], mask),
        "objectness": scores.sum() / (scores.numel() + 1e-6),
        "bbox": regression(refined[..., :4], box),
        "center": masked_mean(delta.square(), mask),
        "alpha": regression(pred["estimation_alpha"], alpha),
    }


class HVTrackTask(BaseTask):
    def training_step(self, batch, batch_idx):
        predictions = self.model(batch)
        losses = {}
        for i, pred in enumerate(predictions):
            terms = frame_losses(
                pred,
                batch["search_mask_gt"][:, i],
                batch["search_bbox_gt"][:, i],
                batch["search_alpha_gt"][:, i],
            )
            for key, value in terms.items():
                losses[key] = losses.get(key, 0) + value
        total = sum(value * self.cfg.loss_cfg[key] for key, value in losses.items())
        self.log_dict({f"loss/{key}": value for key, value in losses.items()})
        self.log("train_loss", total, prog_bar=True)
        return total

    @torch.no_grad()
    def forward_on_tracklet(self, tracklet):
        cfg = self.cfg.dataset_cfg
        first = tracklet[0]
        boxes = [first["bbox"]]
        cloud = crop_frame(first, boxes[0], cfg, training=False, first=True)
        local = transform_box(boxes[0], boxes[0])
        mask = get_pcd_in_box_mask(cloud, local, scale=cfg.model_scale)

        def tensor(array):
            return torch.as_tensor(array, device=self.device, dtype=torch.float32)[None]

        templates = self.model(
            {
                "template_pcd": tensor(cloud.points.T),
                "template_mask_ref": tensor(mask),
                "template_alpha": tensor(observation_angle(first, local)),
            }
        )["templates"]
        last_offset = np.zeros(4)
        for frame in tracklet[1:]:
            reference = boxes[-1]
            cloud = crop_frame(frame, reference, cfg, training=False)
            if cloud is not None:
                pred = self.model({"search_pcd": tensor(cloud.points.T), "templates": templates})
                updated = pred["templates"]
                offset = pred["best_box"][0].cpu().numpy()
                confidence = updated[-1].mask.max().item()
                if (
                    np.isfinite(offset).all()
                    and confidence >= self.cfg.eval_cfg.missing_threshold
                    and torch.isfinite(updated[-1].alpha).all()
                ):
                    last_offset = offset
                else:
                    updated = (*updated[:-1], updated[-1]._replace(alpha=templates[-1].alpha))
                templates = updated
            boxes.append(
                get_offset_box(
                    reference,
                    last_offset,
                    use_z=cfg.eval_cfg.use_z,
                    degree=cfg.degree,
                    is_training=False,
                )
            )
        return boxes, [frame["bbox"] for frame in tracklet]

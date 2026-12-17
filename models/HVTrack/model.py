"""HVTrack with a sequence-local template history and a shared train/test forward pass."""

import torch
from torch import nn

from .backbone import DGCNN
from .exrpn import EXRPN
from .transformer import Template, Transformer


class HVTrack(nn.Module):
    def __init__(self, cfg, log=None):
        super().__init__()
        self.cfg = cfg
        self.backbone_net = DGCNN(cfg.backbone_cfg)
        self.transformer = Transformer(cfg.transformer_cfg)
        self.loc_net = EXRPN(cfg.exrpn_cfg)

    def initial_template(self, frame, mask, alpha=None):
        mask = mask.gather(1, frame["idx"]).to(frame["feat"])
        if alpha is None:
            alpha = mask.new_tensor([0.0, 1.0]).expand(len(mask), -1)
        _, features = self.transformer(frame, (), mask, alpha)
        return Template(frame["xyz"], features, mask, alpha)

    def track(self, frame, templates):
        feat, features = self.transformer(frame, templates)
        pred = self.loc_net(frame["xyz"], feat)
        boxes = pred["refined_bboxes"]
        scores = boxes[..., 4]
        if not self.training:
            scores = scores.masked_fill(scores.isnan(), -1e6)
        best = scores.argmax(1)
        rows = torch.arange(len(best), device=best.device)
        pred["best_box"] = boxes[rows, best, :4]
        pred["search_idx"] = frame["idx"]
        # Only the selected angle is detached. Mask and layer features retain gradients.
        alpha = pred["estimation_alpha"][rows, best].detach()
        template = Template(frame["xyz"], features, pred["search_mask_pred"].sigmoid(), alpha)
        limit = self.cfg.train_templates if self.training else self.cfg.eval_templates
        return pred, (*templates, template)[-limit:]

    def forward(self, batch):
        """Encode a training clip jointly, or a single new cloud during online tracking."""
        if "templates" in batch:
            frame = self.backbone_net(batch["search_pcd"])
            pred, templates = self.track(frame, batch["templates"])
            return {**pred, "templates": templates}

        template = batch["template_pcd"]
        search = batch.get("search_pcd")
        if search is None:
            first = self.initial_template(
                self.backbone_net(template), batch["template_mask_ref"], batch.get("template_alpha")
            )
            return {"templates": (first,)}

        pair = search.ndim == 3
        clouds = torch.cat((template[:, None], search[:, None] if pair else search), 1)
        size, duration = clouds.shape[:2]
        encoded = self.backbone_net(clouds.flatten(0, 1))
        encoded = {k: v.unflatten(0, (size, duration)) for k, v in encoded.items()}

        def frame(i):
            return {k: v[:, i] for k, v in encoded.items()}

        templates = (
            self.initial_template(
                frame(0), batch["template_mask_ref"], batch.get("template_alpha")
            ),
        )
        predictions = []
        for i in range(1, duration):
            pred, templates = self.track(frame(i), templates)
            predictions.append(pred)
        return predictions[0] if pair else predictions

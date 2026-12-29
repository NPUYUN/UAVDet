"""Small-object extent supervision for the two P2 towers of HHFNet BoxDetail."""

import torch
from torch.nn import functional as F
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss


class P2SizeBboxLoss(BboxLoss):
    """Keep CIoU and DFL, adding only a small, scale-normalized extent penalty."""

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        box, dfl = super().forward(pred_dist, pred_bboxes, anchor_points, target_bboxes,
                                   target_scores, target_scores_sum, fg_mask)
        # Ultralytics already divided xyxy by stride. Three P2 cells correspond to 12 input pixels.
        mask = fg_mask[:, :self.p2_cells]
        pred = pred_bboxes[:, :self.p2_cells][mask].float()
        gt = target_bboxes[:, :self.p2_cells][mask].float()
        extent = gt[:, 2:] - gt[:, :2]
        width_height = pred[:, 2:] - pred[:, :2]
        # Symmetric error in [-1, 1] for valid boxes. Avoid exploding gradients for tiny GTs.
        diff = (width_height - extent) / (width_height + extent).clamp_min(1.0)
        err = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.1, reduction="none").mean(-1)
        weights = target_scores[:, :self.p2_cells][mask].sum(-1)
        small = extent.amin(-1) < 3.0
        extra = (weights * err * small).sum() / target_scores_sum
        return box + 0.2 * extra, dfl


class P2SizeLoss(v8DetectionLoss):
    """Read the actual grid dimensions, including rectangular batches."""

    def __init__(self, model):
        super().__init__(model)
        if self.stride.tolist() != [4, 4, 16]:
            raise ValueError("P2SizeLoss expects HHFNet strides 4, 4, 16")
        self.bbox_loss = P2SizeBboxLoss(self.reg_max).to(self.device)

    def __call__(self, preds, batch):
        maps = preds[1] if isinstance(preds, tuple) else preds
        if len(maps) != 3 or maps[0].shape != maps[1].shape:
            raise ValueError("Expected two matching P2 maps and a P4 map")
        self.bbox_loss.p2_cells = sum(f.size(2) * f.size(3) for f in maps[:2])
        return super().__call__(preds, batch)

"""Small-box assignment for the DUT 640-pixel experiment."""

import torch
from ultralytics.utils.tal import TaskAlignedAssigner


class TinyNWDAssigner(TaskAlignedAssigner):
    """Mix NWD into TAL quality for small GT boxes, in input-pixel coordinates.

    NWD follows Wang et al., https://arxiv.org/abs/2110.13389, equations 7-8.
    The mixing rule and its thresholds are specific to this project.
    """

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        ciou = super().iou_calculation(gt_bboxes, pd_bboxes)
        # In xyxy, ||delta||^2 / 2 equals the squared distance between
        # (center_x, center_y, half_width, half_height) representations.
        delta = gt_bboxes.float() - pd_bboxes.float()
        distance = (0.5 * delta.square().sum(dim=-1)).sqrt()
        nwd = torch.exp(-distance / 11.0)
        wh = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).float().clamp_min(0)
        size = (wh[..., 0] * wh[..., 1]).sqrt()
        weight = 0.25 * ((32.0 - size) / 16.0).clamp(0, 1)
        return torch.lerp(ciou.float(), nwd, weight).to(ciou.dtype)

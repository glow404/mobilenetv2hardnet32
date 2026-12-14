"""Hadamard 硬码的双向 Top-K 排序损失与单向目标图 ratio 损失。"""

from __future__ import annotations

import math

import torch
from torch import nn

from .loss import normalize_hard_negative_strategy, select_hard_negatives, weighted_topk_hinge
from .negative_sampling import normalize_min_coordinate_separation

if __package__ == "hardnet_train":
    from match_new.hadamard_binarization import fwht_torch
else:
    from ..match_new.hadamard_binarization import fwht_torch


def _hadamard_codes(descriptors: torch.Tensor) -> torch.Tensor:
    coefficients = fwht_torch(descriptors.float(), normalize=False)
    hard = torch.where(coefficients >= 0, 1.0, -1.0)
    soft = coefficients.tanh()
    # 先消去软值，再加硬码，避免浮点舍入改变 ±1 和严格 ratio 判定。
    return hard + (soft - soft.detach())


class HammingRatioLoss(nn.Module):
    """训练与验证均使用归一化 Hamming 距离，反向传播使用 tanh 的梯度。"""

    @staticmethod
    def encode(model: nn.Module, patches: torch.Tensor) -> torch.Tensor:
        features = model.forward_features(patches)
        # 原生二值头已包含投影与温度退火，保留部署码与模型的连续梯度。
        hard = features.codes.float().mul(2).sub(1)
        return hard + (features.continuous - features.continuous.detach()).float()

    def __init__(
        self,
        margin: float = 0.08,
        hard_negative_strategy: str = "same_finger_allowed",
        hard_negative_top_k: int = 3,
        hard_negative_top1_weight: float = 0.6,
        same_finger_min_coordinate_separation_px: float = 16.0,
        ratio_threshold: float = 0.90,
        ratio_loss_weight: float = 0.5,
        positive_tail_loss_weight: float = 0.0,
        positive_tail_fraction: float = 0.10,
        positive_tail_target: float = 0.30,
    ) -> None:
        super().__init__()
        self.margin = float(margin)
        self.hard_negative_strategy = normalize_hard_negative_strategy(hard_negative_strategy)
        self.hard_negative_top_k = int(hard_negative_top_k)
        self.hard_negative_top1_weight = float(hard_negative_top1_weight)
        self.same_finger_min_coordinate_separation_px = normalize_min_coordinate_separation(
            same_finger_min_coordinate_separation_px
        )
        self.ratio_threshold = float(ratio_threshold)
        self.ratio_loss_weight = float(ratio_loss_weight)
        self.positive_tail_loss_weight = float(positive_tail_loss_weight)
        self.positive_tail_fraction = float(positive_tail_fraction)
        self.positive_tail_target = float(positive_tail_target)
        if self.hard_negative_top_k < 1:
            raise ValueError("hard_negative_top_k must be >= 1.")
        if not 0 < self.hard_negative_top1_weight <= 1:
            raise ValueError("hard_negative_top1_weight must be in (0, 1].")
        if not 0 < self.ratio_threshold <= 1:
            raise ValueError("ratio_threshold must be in (0, 1].")
        if not 0 < self.positive_tail_fraction <= 1:
            raise ValueError("positive_tail_fraction must be in (0, 1].")
        if not 0 <= self.margin <= 1 or not 0 <= self.positive_tail_target <= 1:
            raise ValueError("Normalized Hamming margin and tail target must be in [0, 1].")
        weights = (self.ratio_loss_weight, self.positive_tail_loss_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Loss weights must be finite and non-negative.")

    @staticmethod
    def _codes(descriptors: torch.Tensor) -> torch.Tensor:
        return descriptors.float()

    def _ratio(
        self,
        distances: torch.Tensor,
        point_group: torch.Tensor | None,
        positive_xy: torch.Tensor | None,
        positive_frame: torch.Tensor | None,
        extra_xy: torch.Tensor | None,
        extra_point_group: torch.Tensor | None,
        extra_frame_group: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """只比较 A_i 到 P_i 所在图的候选，不沿用双向采样的手指限制。"""
        batch, total = distances.shape
        device = distances.device
        if batch == 0 or positive_frame is None:
            count = torch.zeros((), device=device, dtype=torch.long)
            return distances.sum() * 0.0, count, count

        frames = positive_frame.to(device).reshape(-1)
        points = (
            point_group.to(device).reshape(-1)
            if point_group is not None else torch.arange(batch, device=device)
        )
        xy = positive_xy.to(device) if positive_xy is not None else None
        if frames.numel() != batch:
            raise ValueError("positive_coordinate_frame_group length must match batch size.")
        if total > batch:
            if (
                point_group is None or extra_point_group is None
                or extra_frame_group is None or extra_xy is None
            ):
                raise ValueError("Extra candidates require point_group and all extra metadata.")
            size = total - batch
            if (
                extra_xy.shape != (size, 2)
                or extra_point_group.shape != (size,)
                or extra_frame_group.shape != (size,)
            ):
                raise ValueError("Extra metadata shapes must match extra_desc.")
            frames = torch.cat((frames, extra_frame_group.to(device)))
            points = torch.cat((points, extra_point_group.to(device)))
            if xy is not None:
                xy = torch.cat((xy, extra_xy.to(device)))

        valid = frames[:batch, None].eq(frames[None, :]) & points[:batch, None].ne(points[None, :])
        separation = self.same_finger_min_coordinate_separation_px
        if separation > 0:
            if xy is None or xy.shape != (total, 2):
                raise ValueError("Ratio coordinate filtering requires positive_xy of shape [batch, 2].")
            xy = xy.float()
            valid &= (xy[:batch, None] - xy[None, :]).abs().amax(dim=-1) >= separation

        nearest = distances.masked_fill(~valid, torch.inf).min(dim=1).values
        has_negative = valid.any(dim=1)
        valid_count = has_negative.sum()
        bound = self.ratio_threshold * nearest
        dpos = distances.diagonal()
        hinge = torch.relu(dpos - bound + 0.01)
        correct = has_negative & (dpos <= 0.5) & (dpos < bound)
        return hinge.sum() / valid_count.clamp_min(1), correct.sum(), valid_count

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        point_group: torch.Tensor | None = None,
        finger_group: torch.Tensor | None = None,
        anchor_xy: torch.Tensor | None = None,
        positive_xy: torch.Tensor | None = None,
        anchor_coordinate_frame_group: torch.Tensor | None = None,
        positive_coordinate_frame_group: torch.Tensor | None = None,
        extra_desc: torch.Tensor | None = None,
        extra_xy: torch.Tensor | None = None,
        extra_point_group: torch.Tensor | None = None,
        extra_frame_group: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if anchor.ndim != 2 or anchor.shape != positive.shape:
            raise ValueError("anchor and positive must have the same [batch, dim] shape.")
        batch, dim = anchor.shape
        targets = positive
        if extra_desc is not None:
            if extra_desc.ndim != 2 or extra_desc.shape[1] != dim:
                raise ValueError("extra_desc must have shape [extra, dim].")
            targets = torch.cat((positive, extra_desc), dim=0)

        # ±1 内积为 D - 2 * 不同位数。前 B 列供两项共用，额外列仅参与 ratio。
        with torch.autocast(device_type=anchor.device.type, enabled=False):
            similarity = self._codes(anchor) @ self._codes(targets).t()
            distances = (1.0 - similarity / dim) * 0.5
        selection = select_hard_negatives(
            anchor,
            positive,
            distances=distances[:, :batch],
            mask_target_neighbors=True,
            hard_negative_strategy=self.hard_negative_strategy,
            hard_negative_top_k=self.hard_negative_top_k,
            same_finger_min_coordinate_separation_px=self.same_finger_min_coordinate_separation_px,
            point_group=point_group,
            finger_group=finger_group,
            anchor_xy=anchor_xy,
            positive_xy=positive_xy,
            anchor_coordinate_frame_group=anchor_coordinate_frame_group,
            positive_coordinate_frame_group=positive_coordinate_frame_group,
        )
        valid_pos = selection.positive_dist[selection.valid_anchor]
        tail_loss = selection.positive_dist.sum() * 0.0
        if valid_pos.numel():
            binary_loss = weighted_topk_hinge(selection, self.margin, self.hard_negative_top1_weight)
            p95, p99 = torch.quantile(valid_pos.detach(), valid_pos.new_tensor([0.95, 0.99]))
            if self.positive_tail_loss_weight > 0:
                k = math.ceil(self.positive_tail_fraction * valid_pos.numel())
                excess = torch.relu(valid_pos.topk(k).values - self.positive_tail_target)
                tail_loss = self.positive_tail_loss_weight * excess.square().mean()
        else:
            binary_loss = tail_loss
            p95 = p99 = distances.new_tensor(float("nan"))

        ratio_loss, correct, count = self._ratio(
            distances, point_group, positive_xy, positive_coordinate_frame_group,
            extra_xy, extra_point_group, extra_frame_group,
        )
        loss = binary_loss + self.ratio_loss_weight * ratio_loss + tail_loss
        stats = selection.stats(p95, p99, tail_loss)
        stats.update(
            binary_loss=binary_loss.detach(),
            ratio_loss=ratio_loss.detach(),
            ratio_correct_count=correct.detach(),
            ratio_valid_count=count.detach(),
        )
        return loss, stats


class HadamardRatioLoss(HammingRatioLoss):
    """浮点网络先执行部署所用的 Hadamard 变换，再与原生二值头共用损失。"""

    @staticmethod
    def encode(model: nn.Module, patches: torch.Tensor) -> torch.Tensor:
        return model(patches)

    _codes = staticmethod(_hadamard_codes)

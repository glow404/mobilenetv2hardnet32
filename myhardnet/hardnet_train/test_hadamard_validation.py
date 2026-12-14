"""固定验证样本、Ratio 分母和选模协议的回归测试。"""

from types import SimpleNamespace

import pytest
import torch

from .checkpoint_selection import BINARY_RATIO, checkpoint_selection_metrics
from .hadamard_loss import HadamardRatioLoss
from .validation import (
    FixedValidationBatchPlan,
    build_fixed_validation_batch_plan,
    evaluate_fixed_validation_batches,
)


def test_fixed_plan_redistributes_sparse_finger_slots_before_repeating():
    records = [SimpleNamespace(finger_id=str(i > 0), image_pair_id=str(i // 3)) for i in range(18)]
    options = dict(finger_count="auto", batch_size=4, batch_count=5, seed=7, unique_records=True)
    plan = build_fixed_validation_batch_plan(records, **options)
    assert plan == build_fixed_validation_batch_plan(records, **options)
    ids = [i for batch in plan.batches for i in batch]
    assert len(ids) == 20
    assert len(set(ids[:18])) == 18
    assert ids[:4].count(0) == 1


def _batch(extra_frames):
    # 两个不同目标帧。第一个 anchor 的正样本完全相同，第二个与正样本相反。
    same = torch.tensor([1.0, 0, 0, 0])
    return {
        "anchor": torch.stack([same, same]),
        "positive": torch.stack([same, -same]),
        "point_group": torch.arange(2),
        "finger_group": torch.arange(2),
        "anchor_xy": torch.zeros(2, 2),
        "positive_xy": torch.zeros(2, 2),
        "anchor_coordinate_frame_group": torch.tensor([2, 3]),
        "positive_coordinate_frame_group": torch.arange(2),
        "extra_patches": -same.repeat(len(extra_frames), 1),
        "extra_frame_group": torch.tensor(extra_frames),
        "extra_xy": torch.full((len(extra_frames), 2), 16.0),
        "extra_point_group": torch.arange(len(extra_frames)) + 4,
    }


def _evaluate(batches):
    plan = FixedValidationBatchPlan(((0, 1),) * len(batches), ("a", "b"), (), 2, 42)
    return evaluate_fixed_validation_batches(
        torch.nn.Identity(), batches, plan, HadamardRatioLoss(), torch.device("cpu"),
        False, None, False,
    )


def test_ratio_recall_uses_total_eligible_anchors_and_separate_roc_pool():
    metrics = _evaluate([_batch([0]), _batch([0, 1])])
    assert metrics["ratio_valid_count"] == 3
    assert metrics["ratio_recall"] == pytest.approx(2 / 3)
    assert metrics["tpr_at_fpr_1e_4"] == 0
    assert metrics["pos_mean"] == metrics["neg_mean"] == 0.5


def test_no_eligible_ratio_queries_cannot_select_checkpoint():
    with pytest.raises(RuntimeError, match="No valid same-image"):
        _evaluate([_batch([])])


def test_binary_selection_ignores_diagnostics_and_requires_both_metrics():
    config = {"checkpoint_selection": {"strategy": BINARY_RATIO}}
    metrics = {"ratio_recall": 0.7, "tpr_at_fpr_1e_4": 0.9, "loss": 100, "fpr_at_tpr95": 1}
    assert checkpoint_selection_metrics(metrics, config) == {"checkpoint_selection_score": 0.8}
    for value in (None, -0.01, float("nan"), 1.01):
        with pytest.raises(ValueError, match="requires valid"):
            checkpoint_selection_metrics(dict(metrics, ratio_recall=value), config)
    config["checkpoint_selection"]["weights"] = {"loss": 1.0}
    with pytest.raises(ValueError, match="Remove weights"):
        checkpoint_selection_metrics(metrics, config)

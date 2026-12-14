import pytest
import torch

from . import loss as legacy
from .hadamard_loss import HadamardRatioLoss, _hadamard_codes, fwht_torch


def _descriptors(*negative_bits, dim=4):
    # H 的逆为 H / D。构造前 n 位为 -1 的码，码间距离为 |n_i - n_j| / D。
    codes = torch.arange(dim)[None, :] >= torch.tensor(negative_bits)[:, None]
    return fwht_torch(codes.float() * 2 - 1) / dim


def _metadata(*frames):
    n = len(frames)
    xy = torch.stack((torch.arange(n) * 16, torch.zeros(n)), dim=1)
    return dict(
        point_group=torch.arange(n),
        finger_group=torch.zeros(n, dtype=torch.long),
        anchor_xy=xy.clone(),
        positive_xy=xy,
        anchor_coordinate_frame_group=torch.arange(n) + 100,
        positive_coordinate_frame_group=torch.tensor(frames),
    )


def test_hard_codes_are_exact_and_have_unnormalized_tanh_gradient():
    descriptors = torch.linspace(-0.1, 0.1, 256).reshape(4, 64).requires_grad_()
    transformed = fwht_torch(descriptors)
    weights = torch.arange(64).float()
    codes = _hadamard_codes(descriptors)
    assert torch.equal(codes, torch.where(transformed >= 0, 1.0, -1.0))
    assert torch.equal(_hadamard_codes(torch.zeros(1, 4)), torch.ones(1, 4))
    expected = torch.autograd.grad((transformed.tanh() * weights).sum(), descriptors)[0]
    (codes * weights).sum().backward()
    torch.testing.assert_close(descriptors.grad, expected)


def test_bidirectional_topk_hamming_in_train_and_eval(monkeypatch):
    anchor = _descriptors(0, 1, 3).requires_grad_()
    positive = _descriptors(2, 0, 4).requires_grad_()
    metadata = _metadata(1, 2, 3)
    _, old = legacy.HardNetLoss()(anchor, positive, **metadata)
    monkeypatch.setattr(legacy, "pairwise_l2_for_unit_vectors", lambda *args: pytest.fail("L2"))
    criterion = HadamardRatioLoss()
    assert criterion.margin == 0.08
    loss, stats = criterion(anchor, positive, **metadata)
    expected = (0.6 * 0.58 + 0.4 * 0.33 + 0.6 * 0.33 + 0.2 * 0.08 + 0.6 * 0.08) / 3
    assert loss.item() == pytest.approx(expected)
    assert stats["binary_loss"].item() == pytest.approx(expected)
    assert stats["ratio_valid_count"] == stats["ratio_loss"] == 0
    assert stats["pos_dist"].tolist() == [0.5, 0.25, 0.25]
    assert stats["selected_negative_dist"].tolist() == [
        [0, 0.25, 0.25], [0, 0.25, 0.75], [0.25, 0.75, 0.75]
    ]
    assert stats.keys() - old.keys() == {
        "binary_loss", "ratio_loss", "ratio_correct_count", "ratio_valid_count"
    }
    assert all(stats[k].shape == value.shape for k, value in old.items())
    assert all(stats[k].ndim == 0 for k in stats.keys() - old.keys())
    assert all(not value.requires_grad for value in stats.values())
    loss.backward()
    for tensor in (anchor, positive):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        val_loss, val_stats = criterion.eval()(anchor, positive, **metadata)
    torch.testing.assert_close(val_loss, loss, rtol=0, atol=0)
    torch.testing.assert_close(val_stats, stats, rtol=0, atol=0)


def test_target_neighbors_are_masked_for_both_directions_only_in_new_loss():
    desc = _descriptors(0, 0, 0, 0)
    metadata = _metadata(7, 7, 7, 8)
    metadata["positive_xy"] = torch.tensor([[0, 0], [15, -15], [0, 16], [0, 1]])
    _, old = legacy.HardNetLoss()(desc, desc, **metadata)
    assert old["candidate_mask"][0].tolist() == [False, True, True, True, False, False, True, True]
    _, stats = HadamardRatioLoss()(desc, desc, **metadata)
    assert stats["candidate_mask"][0].tolist() == [False, False, True, True] * 2
    assert stats["ratio_valid_count"] == 3
    assert stats["ratio_correct_count"] == 0  # dpos == dneg == 0
    assert stats["ratio_loss"].item() == pytest.approx(0.01)


def test_ratio_is_one_way_and_independent_of_finger_strategy():
    anchor = _descriptors(0, 0, 0)
    positive = _descriptors(2, 1, 0)
    criterion = HadamardRatioLoss(hard_negative_strategy="different_finger")
    loss, stats = criterion(anchor, positive, **_metadata(7, 7, 8))
    assert not stats["valid_triplets"].any()
    assert stats["binary_loss"] == 0
    assert stats["ratio_valid_count"] == 2
    assert stats["ratio_correct_count"] == 1
    assert stats["ratio_loss"].item() == pytest.approx((0.5 - 0.9 * 0.25 + 0.01) / 2)
    assert loss == 0.5 * stats["ratio_loss"]


def test_extra_candidates_use_same_frame_other_point_and_positive_neighborhood():
    anchor = _descriptors(0).requires_grad_()
    positive = _descriptors(2).requires_grad_()
    extra = _descriptors(0, 0, 0, 1, 3).requires_grad_()
    metadata = _metadata(7)
    metadata["anchor_xy"] += 16
    loss, stats = HadamardRatioLoss()(
        anchor, positive, **metadata,
        extra_desc=extra,
        extra_xy=torch.tensor([[20, 0], [20, 0], [15, 15], [16, 16], [30, 0]]),
        extra_frame_group=torch.tensor([8, 7, 7, 7, 7]),
        extra_point_group=torch.tensor([1, 0, 2, 3, 4]),
    )
    assert stats["candidate_mask"].shape == (1, 2)
    assert stats["binary_loss"] == stats["ratio_correct_count"] == 0
    assert stats["ratio_valid_count"] == 1
    assert stats["ratio_loss"].item() == pytest.approx(0.5 - 0.9 * 0.25 + 0.01)
    loss.backward()
    assert extra.grad.abs().sum(dim=1).ne(0).tolist() == [False, False, False, True, False]


def test_ratio_chooses_nearest_across_batch_and_extra_without_changing_binary():
    anchor = _descriptors(0, 4)
    positive = _descriptors(3, 2)
    metadata = _metadata(1, 1)
    criterion = HadamardRatioLoss()
    _, baseline = criterion(anchor, positive, **metadata)
    _, stats = criterion(
        anchor, positive, **metadata,
        extra_desc=_descriptors(1), extra_xy=torch.tensor([[32, 0]]),
        extra_point_group=torch.tensor([2]), extra_frame_group=torch.tensor([1]),
    )
    # 第一行最近的是额外候选，第二行最近的是批内的第一个 positive。
    expected = ((0.75 - 0.9 * 0.25 + 0.01) + (0.5 - 0.9 * 0.25 + 0.01)) / 2
    assert stats["ratio_valid_count"] == 2
    assert stats["ratio_loss"].item() == pytest.approx(expected)
    assert stats["binary_loss"] == baseline["binary_loss"]


def test_ratio_counts_use_strict_threshold_and_half_distance_cap():
    # 四个独立帧，最后一帧没有负样本。前三个依次为上限、ratio 等号、超过上限。
    loss, stats = HadamardRatioLoss(ratio_threshold=0.75)(
        _descriptors(0, 0, 0, 0, dim=8), _descriptors(4, 3, 5, 0, dim=8), **_metadata(1, 2, 3, 4),
        extra_desc=_descriptors(8, 4, 8, dim=8),
        extra_xy=torch.full((3, 2), 100),
        extra_point_group=torch.tensor([10, 11, 12]),
        extra_frame_group=torch.tensor([1, 2, 3]),
    )
    assert stats["ratio_valid_count"] == 3
    assert stats["ratio_correct_count"] == 1
    assert stats["ratio_loss"].item() == pytest.approx(0.01 / 3)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("size", [0, 1, 2])
def test_empty_or_fully_masked_batch_can_backpropagate(size):
    metadata = _metadata(*([7] * size))
    metadata["point_group"].zero_()
    anchor = torch.randn(size, 4, requires_grad=True)
    positive = torch.randn(size, 4, requires_grad=True)
    loss, stats = HadamardRatioLoss(positive_tail_loss_weight=1)(
        anchor, positive, **metadata, extra_desc=torch.empty(0, 4),
        extra_xy=torch.empty(0, 2), extra_point_group=torch.empty(0, dtype=torch.long),
        extra_frame_group=torch.empty(0, dtype=torch.long),
    )
    assert loss == stats["binary_loss"] == stats["ratio_loss"] == stats["positive_tail_loss"] == 0
    assert stats["ratio_valid_count"] == stats["ratio_correct_count"] == 0
    assert stats["positive_p95"].isnan() and stats["positive_p99"].isnan()
    loss.backward()
    assert anchor.grad.count_nonzero() == positive.grad.count_nonzero() == 0


def test_cvar_uses_ceiling_and_only_valid_positive_distances():
    metadata = _metadata(1, 2, 3, 4)
    metadata["anchor_coordinate_frame_group"].zero_()
    # 最后一行与第 0 行同点、与第 1 行同坐标、与第 2 行相距不足 16。
    metadata["anchor_xy"] = torch.tensor([[0, 0], [16, 0], [30, 0], [16, 0]])
    metadata["point_group"] = torch.tensor([0, 1, 2, 0])
    anchor = _descriptors(0, 0, 0, 0)
    positive = _descriptors(3, 2, 1, 4)
    criterion = HadamardRatioLoss(positive_tail_loss_weight=2, positive_tail_fraction=0.4)
    loss, stats = criterion(anchor, positive, **metadata)
    assert stats["valid_triplets"].tolist() == [True, True, True, False]
    expected = (0.75 - 0.3) ** 2 + (0.5 - 0.3) ** 2
    assert stats["positive_tail_loss"].item() == pytest.approx(expected)
    assert loss.item() == pytest.approx(stats["binary_loss"].item() + expected)

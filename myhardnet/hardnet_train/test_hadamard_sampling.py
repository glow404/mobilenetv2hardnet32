"""多图对采样和目标帧候选的回归测试。"""

import csv
import random
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, default_collate

from .data import FingerImagePairBatchSampler, FingerprintPairDataset, TargetCandidateCollator


def _records(fingers, pairs):
    return [
        SimpleNamespace(finger_id=str(f), image_pair_id=str(p), point_group=f * 100 + point)
        for f in range(fingers)
        for p, points in enumerate(pairs)
        for point in points
    ]


def test_legacy_sparse_sequence():
    records = _records(3, [[0], [0, 1]])
    # 旧版单图对 sampler 在该 seed 下的输出，包括图对内的重复补采样。
    expected = [[8, 8, 7, 0, 0, 0, 0], [5, 4, 2, 2, 5, 5, 1], [6, 6, 1, 1, 6, 2, 6]]
    assert list(FingerImagePairBatchSampler(records, 7, 2, 3, seed=37)) == expected
    assert list(FingerImagePairBatchSampler(records, 7, 2, 3, 37, False, 1)) == expected


def test_multiframe_balanced_unique_and_reproducible():
    # 末图对虽有 20 行，但仅有一个物理点。
    records = _records(18, [range(16)] * 5 + [[16] * 20])
    sampler = FingerImagePairBatchSampler(records, 256, 16, 4, seed=19, image_pairs_per_finger=4)
    first = list(sampler)
    assert len(first) == len(sampler) == 4
    assert list(sampler) != first
    sampler.set_epoch(0)
    assert list(sampler) == first
    for batch in first:
        rows = [records[i] for i in batch]
        assert len(rows) == len({r.point_group for r in rows}) == 256
        assert sorted(Counter(r.finger_id for r in rows).values()) == [16] * 16
        assert sorted(Counter((r.finger_id, r.image_pair_id) for r in rows).values()) == [4] * 64
        assert all(r.image_pair_id != "5" for r in rows)


def test_multiframe_avoids_overlapping_pairs_when_other_pairs_available():
    records = _records(1, [[0, 1], [0, 1], [2, 3]])
    sampler = FingerImagePairBatchSampler(records, 4, 1, 10, image_pairs_per_finger=2)
    for batch in sampler:
        assert {records[i].point_group for i in batch} == set(range(4))


def test_sparse_pair_keeps_its_only_point_when_also_in_dense_pair():
    records = _records(1, [range(8), [0]])
    sampler = FingerImagePairBatchSampler(records, 8, 1, 30, image_pairs_per_finger=2)
    for batch in sampler:
        assert {records[i].image_pair_id for i in batch} == {"0", "1"}
        assert {records[i].point_group for i in batch} == set(range(8))


@pytest.mark.parametrize("drop", [True, False])
def test_sparse_redistribution_then_replacement_keeps_all_batches(drop):
    records = _records(2, [[0], range(1, 8)])
    sampler = FingerImagePairBatchSampler(records, 17, 2, 6, 12, drop, 4)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 6
    for batch in batches:
        assert len(batch) == 17
        assert len({records[i].point_group for i in batch}) == 16
        assert sorted(Counter(records[i].finger_id for i in batch).values()) == [8, 9]


@pytest.mark.parametrize("pairs", [0, 3])
def test_invalid_pair_quota(pairs):
    with pytest.raises(ValueError, match="image_pairs_per_finger"):
        FingerImagePairBatchSampler(_records(1, [[0]]), 2, 1, 1, image_pairs_per_finger=pairs)


@pytest.fixture
def dataset(tmp_path):
    # 在两根手指复用图名 T。第 2、3 行的 T.2 是同一物理点的两次标注。
    edges = [
        (0, "A", "T", 0), (0, "B", "T", 1), (0, "T", "C", 2),
        (0, "D", "T", 2), (0, "D", "T", 3), (1, "X", "T", 0),
        (1, "X", "T", 1), (1, "X", "T", 2), (0, "A", "W", 4),
        (0, "T", "C", 4), (0, "A", "W", 0),
    ]
    path = tmp_path / "split.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow("finger_id image_pair_id image_a_id image_b_id kp_a_idx kp_b_idx "
                        "x_a y_a x_b y_b patch_a_path patch_p_path".split())
        for finger, a, b, point in edges:
            values = [finger * 100 + (ord(image) - 65) * 4 + point for image in (a, b)]
            paths = [tmp_path / f"{value}.png" for value in values]
            for value, patch_path in zip(values, paths):
                Image.new("L", (32, 32), value).save(patch_path)
            x, y = values
            writer.writerow([finger, a + b, a, b, point, point, x, -x, y, -y, *paths])
    return FingerprintPairDataset(path, normalize=False)


def test_candidates_use_both_csv_sides_only_in_target_frame(dataset):
    batch = [dataset[i] for i in (0, 1, 5, 8)]
    result = TargetCandidateCollator(dataset, limit=10, seed=42)(batch)
    original = default_collate(batch)
    assert "image_pair_group" not in original
    assert result.keys() - original.keys() == {
        "extra_patches", "extra_xy", "extra_point_group", "extra_frame_group"
    }
    for key, value in original.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(result[key], value)
        else:
            assert result[key] == value

    # 第 10 行的点也是第 0 行的 positive，但在 W 帧仍可作为候选。
    expected = {}
    for index, side in [(2, "anchor"), (4, "positive"), (9, "anchor"),
                        (6, "positive"), (7, "positive"), (10, "positive")]:
        sample = dataset[index]
        key = (int(sample[side + "_coordinate_frame_group"]), int(sample["point_group"]))
        expected[key] = (sample[side], sample[side + "_xy"])
    assert result["extra_patches"].shape == (len(expected), 1, 32, 32)
    assert result["extra_xy"].shape == (len(expected), 2)
    for i, (frame, group) in enumerate(zip(result["extra_frame_group"], result["extra_point_group"])):
        patch, xy = expected.pop((int(frame), int(group)))
        assert torch.equal(result["extra_patches"][i], patch)
        assert torch.equal(result["extra_xy"][i], xy)
    assert not expected


@pytest.mark.parametrize("limit,indices", [(0, [0]), (4, [8, 10])])
def test_no_candidates_has_typed_empty_tensors(dataset, limit, indices):
    result = TargetCandidateCollator(dataset, limit, None)([dataset[i] for i in indices])
    for key, shape, dtype in [
        ("extra_patches", (0, 1, 32, 32), torch.float32), ("extra_xy", (0, 2), torch.float32),
        ("extra_point_group", (0,), torch.long), ("extra_frame_group", (0,), torch.long),
    ]:
        assert result[key].shape == shape and result[key].dtype == dtype


def test_validation_frame_limit_independent_of_workers_and_order(dataset):
    collate = TargetCandidateCollator(dataset, limit=1, seed=0)
    expected = collate([dataset[i] for i in [0, 1, 5]])
    assert len(set(expected["extra_frame_group"].tolist())) == len(expected["extra_patches"]) == 2
    loader = DataLoader(dataset, batch_sampler=[[5, 1, 0], [0, 1, 5]], collate_fn=collate,
                        num_workers=2, multiprocessing_context="spawn")
    for result in loader:
        for key in ("extra_frame_group", "extra_point_group", "extra_patches", "extra_xy"):
            assert torch.equal(result[key], expected[key])


def test_training_resamples_and_respects_dataset_limits(dataset):
    limited = FingerprintPairDataset(dataset.csv_path, max_rows=5, normalize=False)
    collate = TargetCandidateCollator(limited, limit=1, seed=None)
    batch = [limited[0], limited[1]]
    state = random.getstate()
    try:
        random.seed(7)
        sampled = {int(collate(batch)["extra_point_group"].item()) for _ in range(16)}
    finally:
        random.setstate(state)
    assert sampled == {limited.records[i].point_group for i in [2, 4]}

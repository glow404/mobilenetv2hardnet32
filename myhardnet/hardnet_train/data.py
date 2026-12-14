"""HardNet 指纹正样本数据集与 batch 采样器。

作用：
    1. 读取 `pair_build` 生成的 `train_pairs.csv` / `val_pairs.csv`。
    2. 使用 PIL 加载 32x32 灰度 patch，避免训练进程同时导入 OpenCV 和
       PyTorch 时触发 Windows 上的 Intel OpenMP 冲突。
    3. 按 HardNet 论文要求返回正样本对 `(anchor, positive)`。
    4. 一个 batch 包含多个手指；每指默认只选一个 `image_pair_id`，
       也可分配到多个图对，并在同一手指内优先抽取不同物理点。
    5. 使用 union-find 把跨图连通的关键点合并为同一个 `point_group`，
       训练 loss 会屏蔽同组样本，避免同一物理点被当成负样本。
"""

from __future__ import annotations

import csv
import math
import random
from array import array
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, Sampler, default_collate


@dataclass(frozen=True)
class PairRecord:
    """CSV 中一条正样本 pair 的轻量索引记录。

    注意这里不提前读图，只保存路径和采样所需元数据。这样可以避免启动训练
    时把百万级 patch 全部载入内存。
    """

    patch_a_path: str
    patch_p_path: str
    finger_id: str
    finger_group: int
    image_pair_id: str
    image_a_id: str
    image_b_id: str
    anchor_coordinate_frame_group: int
    positive_coordinate_frame_group: int
    anchor_x: float
    anchor_y: float
    positive_x: float
    positive_y: float
    point_key: str
    point_group: int
    pair_id: str
    source: str
    stability_score: float


@dataclass(frozen=True)
class PatchAugmentationConfig:
    """方向对齐后的 32×32 patch 使用的轻量在线增强。"""

    enabled: bool = False
    probability: float = 0.8
    max_rotation_degrees: float = 5.0
    max_translation_pixels: float = 1.0
    scale_jitter: float = 0.03
    contrast_jitter: float = 0.10
    gamma_jitter: float = 0.10
    blur_probability: float = 0.15
    max_blur_radius: float = 0.40
    noise_probability: float = 0.25
    max_noise_std: float = 2.0

    @classmethod
    def from_mapping(
        cls,
        config: Mapping[str, Any] | None,
    ) -> PatchAugmentationConfig:
        values = dict(config or {})
        augmentation = cls(
            enabled=bool(values.get("enabled", False)),
            probability=float(values.get("probability", 0.8)),
            max_rotation_degrees=float(values.get("max_rotation_degrees", 5.0)),
            max_translation_pixels=float(values.get("max_translation_pixels", 1.0)),
            scale_jitter=float(values.get("scale_jitter", 0.03)),
            contrast_jitter=float(values.get("contrast_jitter", 0.10)),
            gamma_jitter=float(values.get("gamma_jitter", 0.10)),
            blur_probability=float(values.get("blur_probability", 0.15)),
            max_blur_radius=float(values.get("max_blur_radius", 0.40)),
            noise_probability=float(values.get("noise_probability", 0.25)),
            max_noise_std=float(values.get("max_noise_std", 2.0)),
        )
        augmentation.validate()
        return augmentation

    def validate(self) -> None:
        for name in ("probability", "blur_probability", "noise_probability"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"train_augmentation.{name} must be in [0, 1], got {value}.")
        for name in (
            "max_rotation_degrees",
            "max_translation_pixels",
            "scale_jitter",
            "contrast_jitter",
            "gamma_jitter",
            "max_blur_radius",
            "max_noise_std",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"train_augmentation.{name} must be finite and non-negative, got {value}."
                )
        for name in ("scale_jitter", "contrast_jitter", "gamma_jitter"):
            value = float(getattr(self, name))
            if value >= 1.0:
                raise ValueError(f"train_augmentation.{name} must be < 1, got {value}.")

    def as_dict(self) -> dict[str, bool | float]:
        return {
            "enabled": self.enabled,
            "probability": self.probability,
            "max_rotation_degrees": self.max_rotation_degrees,
            "max_translation_pixels": self.max_translation_pixels,
            "scale_jitter": self.scale_jitter,
            "contrast_jitter": self.contrast_jitter,
            "gamma_jitter": self.gamma_jitter,
            "blur_probability": self.blur_probability,
            "max_blur_radius": self.max_blur_radius,
            "noise_probability": self.noise_probability,
            "max_noise_std": self.max_noise_std,
        }


def _symmetric_jitter(maximum: float) -> float:
    return random.uniform(-float(maximum), float(maximum)) if maximum > 0.0 else 0.0


def augment_patch(
    patch: np.ndarray,
    config: PatchAugmentationConfig,
) -> np.ndarray:
    """在标准化前对单个灰度 patch 施加轻微、独立的随机扰动。"""

    if not config.enabled or random.random() >= config.probability:
        return np.asarray(patch, dtype=np.float32)
    if patch.ndim != 2:
        raise ValueError(f"Patch augmentation expects a 2D grayscale image, got {patch.shape}.")

    values = np.clip(np.asarray(patch, dtype=np.float32), 0.0, 255.0)
    height, width = values.shape
    angle = math.radians(_symmetric_jitter(config.max_rotation_degrees))
    translation_x = _symmetric_jitter(config.max_translation_pixels)
    translation_y = _symmetric_jitter(config.max_translation_pixels)
    scale = 1.0 + _symmetric_jitter(config.scale_jitter)
    cosine = math.cos(angle) / scale
    sine = math.sin(angle) / scale
    center_x = (float(width) - 1.0) / 2.0
    center_y = (float(height) - 1.0) / 2.0
    affine = (
        cosine,
        sine,
        center_x - cosine * (center_x + translation_x) - sine * (center_y + translation_y),
        -sine,
        cosine,
        center_y + sine * (center_x + translation_x) - cosine * (center_y + translation_y),
    )
    image = Image.fromarray(values.astype(np.uint8), mode="L")
    image = image.transform(
        (width, height),
        Image.Transform.AFFINE,
        affine,
        resample=Image.Resampling.BILINEAR,
        fillcolor=int(round(float(np.median(values)))),
    )
    if config.max_blur_radius > 0.0 and random.random() < config.blur_probability:
        image = image.filter(
            ImageFilter.GaussianBlur(
                radius=random.uniform(0.0, config.max_blur_radius)
            )
        )

    values = np.asarray(image, dtype=np.float32)
    if config.contrast_jitter > 0.0:
        contrast = 1.0 + _symmetric_jitter(config.contrast_jitter)
        mean = float(values.mean())
        values = (values - mean) * contrast + mean
    if config.gamma_jitter > 0.0:
        gamma = 1.0 + _symmetric_jitter(config.gamma_jitter)
        values = 255.0 * np.power(np.clip(values, 0.0, 255.0) / 255.0, gamma)
    if config.max_noise_std > 0.0 and random.random() < config.noise_probability:
        noise_std = random.uniform(0.0, config.max_noise_std)
        values = values + np.random.normal(0.0, noise_std, size=values.shape)
    return np.clip(values, 0.0, 255.0).astype(np.float32, copy=False)


class UnionFind:
    """并查集，用于把“被正样本关系连接起来的关键点”合并为同一物理点组。"""

    def __init__(self) -> None:
        # parent[x] 存储 x 的父节点；根节点满足 parent[x] == x。
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        """查找 item 所在集合的根节点，并做路径压缩。"""
        if item not in self.parent:
            self.parent[item] = item
            return item
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        """把 left 和 right 所在集合合并。"""
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def _keypoint_node(row: dict[str, str], side: str) -> str:
    """把 CSV 中某一侧关键点转成全局节点 id。

    side="a" 表示 anchor 图上的关键点 `(image_a_id, kp_a_idx)`；
    side="p" 表示 positive 图上的关键点 `(image_b_id, kp_b_idx)`。
    同一个 finger_id 下的同一张图、同一个 kp_idx 会得到同一个节点 id。
    """
    if side == "a":
        image_id = row.get("image_a_id", "")
        kp_idx = row.get("kp_a_idx", "")
    elif side == "p":
        image_id = row.get("image_b_id", "")
        kp_idx = row.get("kp_b_idx", "")
    else:
        raise ValueError(f"Unsupported side: {side}")
    return "|".join([row.get("finger_id", ""), image_id, kp_idx])


_REQUIRED_COORDINATE_FIELDS = (
    "image_a_id",
    "image_b_id",
    "x_a",
    "y_a",
    "x_b",
    "y_b",
)


def _parse_coordinate(row: dict[str, str], key: str, row_number: int) -> float:
    """读取有限坐标；空间负样本规则不接受缺失或非法值。"""

    raw = row.get(key, "")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid coordinate {key}={raw!r} at CSV row {row_number}."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Coordinate {key} must be finite at CSV row {row_number}, got {raw!r}."
        )
    return value


class FingerprintPairDataset(Dataset):
    """读取 `pair_build` 输出的正样本 patch 对。"""

    def __init__(
        self,
        csv_path: str | Path,
        max_rows: int | None = None,
        max_rows_per_finger: int | None = None,
        normalize: bool = True,
        augmentation: Mapping[str, Any] | PatchAugmentationConfig | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.normalize = bool(normalize)
        self.augmentation = (
            augmentation
            if isinstance(augmentation, PatchAugmentationConfig)
            else PatchAugmentationConfig.from_mapping(augmentation)
        )

        # rows 暂存被采纳的 CSV 行。先扫描并建立 union-find，再生成 PairRecord；
        # 因为 point_group 需要等所有正样本边都合并完才能确定。
        rows: list[dict[str, str]] = []
        union_find = UnionFind()
        per_finger_counts: dict[str, int] = defaultdict(int)

        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            missing_fields = [
                field for field in _REQUIRED_COORDINATE_FIELDS if field not in fieldnames
            ]
            if missing_fields:
                raise ValueError(
                    f"CSV {self.csv_path} is missing coordinate fields required by "
                    f"same-finger negative filtering: {missing_fields}."
                )
            for row_number, row in enumerate(reader, start=2):
                # max_rows 用于 smoke test 或快速小实验；正式训练保持 None。
                if max_rows is not None and len(rows) >= int(max_rows):
                    break
                finger_id = row["finger_id"]
                # CSV 往往按手指聚集，max_rows_per_finger 可以做均衡小样本抽查。
                if max_rows_per_finger is not None and per_finger_counts[finger_id] >= int(max_rows_per_finger):
                    continue

                for image_field in ("image_a_id", "image_b_id"):
                    if not str(row.get(image_field, "")).strip():
                        raise ValueError(
                            f"CSV row {row_number} has an empty {image_field}; "
                            "coordinate frames must be explicit."
                        )
                for coordinate_field in ("x_a", "y_a", "x_b", "y_b"):
                    _parse_coordinate(row, coordinate_field, row_number)

                # 一条正样本边说明 A 图关键点和 P 图关键点应属于同一个物理点。
                union_find.union(_keypoint_node(row, "a"), _keypoint_node(row, "p"))
                current = dict(row)
                current["_csv_row_number"] = str(row_number)
                rows.append(current)
                per_finger_counts[finger_id] += 1

        if not rows:
            raise ValueError(f"No usable rows found in {self.csv_path}")

        root_to_group: dict[str, int] = {}
        finger_to_group: dict[str, int] = {}
        coordinate_frame_to_group: dict[tuple[str, str], int] = {}
        self.records = []
        for row_index, row in enumerate(rows):
            # union-find 的 root 是字符串，不适合直接搬到 GPU；这里映射成连续 int。
            root = union_find.find(_keypoint_node(row, "a"))
            point_group = root_to_group.setdefault(root, len(root_to_group))
            finger_group = finger_to_group.setdefault(row["finger_id"], len(finger_to_group))
            anchor_frame = (row["finger_id"], row["image_a_id"])
            positive_frame = (row["finger_id"], row["image_b_id"])
            anchor_coordinate_frame_group = coordinate_frame_to_group.setdefault(
                anchor_frame, len(coordinate_frame_to_group)
            )
            positive_coordinate_frame_group = coordinate_frame_to_group.setdefault(
                positive_frame, len(coordinate_frame_to_group)
            )
            csv_row_number = int(row["_csv_row_number"])
            self.records.append(
                PairRecord(
                    patch_a_path=row["patch_a_path"],
                    patch_p_path=row["patch_p_path"],
                    finger_id=row["finger_id"],
                    finger_group=finger_group,
                    image_pair_id=row["image_pair_id"],
                    image_a_id=row["image_a_id"],
                    image_b_id=row["image_b_id"],
                    anchor_coordinate_frame_group=anchor_coordinate_frame_group,
                    positive_coordinate_frame_group=positive_coordinate_frame_group,
                    anchor_x=_parse_coordinate(row, "x_a", csv_row_number),
                    anchor_y=_parse_coordinate(row, "y_a", csv_row_number),
                    positive_x=_parse_coordinate(row, "x_b", csv_row_number),
                    positive_y=_parse_coordinate(row, "y_b", csv_row_number),
                    point_key=root,
                    point_group=point_group,
                    pair_id=row.get("pair_id", str(row_index)),
                    source=row.get("source", ""),
                    stability_score=float(row.get("stability_score", "0") or 0.0),
                )
            )

    def __len__(self) -> int:
        """返回可训练正样本对数量。"""
        return len(self.records)

    @staticmethod
    def _read_patch(path: str) -> np.ndarray:
        """用 PIL 读取灰度 patch。

        不使用 cv2.imread，是为了绕开当前 Windows 环境里 torch/cv2 同进程导入
        可能出现的 OpenMP runtime 重复初始化问题。
        """
        image = Image.open(path).convert("L")
        return np.asarray(image, dtype=np.float32)

    def _normalize_patch(self, patch: np.ndarray) -> np.ndarray:
        """按论文方式做单 patch 标准化。

        HardNet 论文中输入 patch 会减去自身均值、除以自身标准差。
        这比全局均值方差更适合局部 patch 描述子，能弱化曝光/整体灰度差异。
        """
        if not self.normalize:
            return patch / 255.0
        mean = float(patch.mean())
        std = max(float(patch.std()), 1e-6)
        return (patch - mean) / std

    def load_patch(self, index: int, side: str) -> torch.Tensor:
        """按记录索引和分支读取一个标准化 patch。

        固定验证协议通过 `(record_index, side)` 引用 patch，因此把图像读取集中在
        数据集内，确保训练与验证使用完全相同的归一化规则。
        """
        record = self.records[index]
        if side == "anchor":
            path = record.patch_a_path
        elif side == "positive":
            path = record.patch_p_path
        else:
            raise ValueError(f"Unsupported patch side: {side!r}")
        patch = self._read_patch(path)
        patch = augment_patch(patch, self.augmentation)
        patch = self._normalize_patch(patch)[None, :, :]
        return torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32))

    def __getitem__(self, index: int) -> dict[str, object]:
        """返回 DataLoader 需要的一条训练样本。"""
        record = self.records[index]
        return {
            "anchor": self.load_patch(index, "anchor"),
            "positive": self.load_patch(index, "positive"),
            "point_group": torch.tensor(record.point_group, dtype=torch.long),
            "finger_group": torch.tensor(record.finger_group, dtype=torch.long),
            "anchor_xy": torch.tensor(
                (record.anchor_x, record.anchor_y), dtype=torch.float32
            ),
            "positive_xy": torch.tensor(
                (record.positive_x, record.positive_y), dtype=torch.float32
            ),
            "anchor_coordinate_frame_group": torch.tensor(
                record.anchor_coordinate_frame_group, dtype=torch.long
            ),
            "positive_coordinate_frame_group": torch.tensor(
                record.positive_coordinate_frame_group, dtype=torch.long
            ),
            "finger_id": record.finger_id,
            "image_pair_id": record.image_pair_id,
            "pair_id": record.pair_id,
            "source": record.source,
        }


class TargetCandidateCollator:
    """按目标坐标帧共享当前 split 内已标注的额外候选。"""

    def __init__(
        self, dataset: FingerprintPairDataset, limit: int, seed: int | None
    ) -> None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        self.dataset = dataset
        self.limit = int(limit)
        self.seed = seed
        self._by_frame: dict[int, array] = {}
        if not self.limit:
            return

        # 低位区分 anchor / positive。只存紧凑的行号引用，避免 Windows
        # spawn 时为每个 worker 复制逐点的 Python 元组、路径和坐标。
        by_frame = defaultdict(lambda: array("I"))
        for index, record in enumerate(dataset.records):
            by_frame[record.anchor_coordinate_frame_group].append(index * 2)
            by_frame[record.positive_coordinate_frame_group].append(index * 2 + 1)

        # 逐帧去重以限制临时字典大小。验证时一次性固定每帧的候选优先级。
        for frame, refs in by_frame.items():
            unique: dict[int, int] = {}
            for ref in refs:
                unique.setdefault(dataset.records[ref // 2].point_group, ref)
            candidates = array("I", unique.values())
            if seed is not None:
                random.Random(f"{seed}:{frame}").shuffle(candidates)
            self._by_frame[frame] = candidates

    def __call__(self, batch: list[dict[str, object]]) -> dict[str, Any]:
        result = default_collate(batch)
        excluded: dict[int, set[int]] = defaultdict(set)
        for frame, group in zip(
            result["positive_coordinate_frame_group"].tolist(), result["point_group"].tolist()
        ):
            excluded[frame].add(group)

        patches, xy, groups, frames = [], [], [], []
        for frame in sorted(excluded):
            blocked = excluded[frame]
            candidates = self._by_frame.get(frame)
            if not candidates:
                continue
            if self.seed is None:
                # 每个被排除的 group 至多占一个位置。使用 DataLoader 各 worker
                # 自己的随机状态，只抽取填满 limit 所需的候选前缀。
                count = min(len(candidates), self.limit + len(blocked))
                candidates = random.sample(candidates, count)
            remaining = self.limit
            for ref in candidates:
                index, positive = divmod(ref, 2)
                record = self.dataset.records[index]
                if record.point_group in blocked:
                    continue
                patches.append(self.dataset.load_patch(index, "positive" if positive else "anchor"))
                xy.append((record.positive_x, record.positive_y) if positive
                          else (record.anchor_x, record.anchor_y))
                groups.append(record.point_group)
                frames.append(frame)
                remaining -= 1
                if not remaining:
                    break

        result["extra_patches"] = (
            torch.stack(patches) if patches else torch.empty((0, 1, 32, 32), dtype=torch.float32)
        )
        result["extra_xy"] = torch.tensor(xy, dtype=torch.float32).reshape(-1, 2)
        result["extra_point_group"] = torch.tensor(groups, dtype=torch.long)
        result["extra_frame_group"] = torch.tensor(frames, dtype=torch.long)
        return result


def build_finger_image_pair_index(
    records: list[PairRecord],
) -> dict[str, dict[str, list[int]]]:
    """建立训练与验证共用的 `finger_id -> image_pair_id -> indices` 索引。"""

    groups: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for index, record in enumerate(records):
        groups[record.finger_id][record.image_pair_id].append(index)
    return {
        finger_id: dict(image_pairs)
        for finger_id, image_pairs in groups.items()
    }


def allocate_finger_pair_counts(
    batch_size: int,
    finger_count: int,
) -> list[int]:
    """尽量均匀地分配一个 batch 中每根手指贡献的正样本数。"""

    batch_size = int(batch_size)
    finger_count = int(finger_count)
    if finger_count < 1:
        raise ValueError("finger_count must be >= 1")
    if batch_size < finger_count:
        raise ValueError("batch_size must be >= finger_count")
    base = batch_size // finger_count
    remainder = batch_size % finger_count
    return [
        base + (1 if index < remainder else 0)
        for index in range(finger_count)
    ]


def sample_unique_point_indices(
    records: list[PairRecord],
    candidates: list[int],
    count: int,
    rng: random.Random,
) -> list[int]:
    """从一个 image pair 中抽取尽量不重复物理点的正样本。"""

    shuffled = list(candidates)
    rng.shuffle(shuffled)
    selected: list[int] = []
    seen: set[int] = set()
    for index in shuffled:
        point_group = records[index].point_group
        if point_group in seen:
            continue
        selected.append(index)
        seen.add(point_group)
        if len(selected) >= int(count):
            break

    # 与训练现有行为保持一致：image pair 内独立物理点不足时，从已选正样本
    # 重复补齐。重复项会继续由 point_group mask 排除，不能互相充当负样本。
    if len(selected) < int(count) and selected:
        selected.extend(rng.choices(selected, k=int(count) - len(selected)))
    return selected


class FingerImagePairBatchSampler(Sampler[list[int]]):
    """每指默认随机选一个图对，多图对时均分配额并优先选不同物理点。

    例如 batch_size=256、fingers_per_batch=16、image_pairs_per_finger=4
    时，每指优先选 4 个不同图对、每图对 4 个点。
    """

    def __init__(
        self,
        records: list[PairRecord],
        batch_size: int,
        fingers_per_batch: int,
        batches_per_epoch: int,
        seed: int = 42,
        drop_incomplete: bool = True,
        image_pairs_per_finger: int = 1,
    ) -> None:
        if fingers_per_batch < 1:
            raise ValueError("fingers_per_batch must be >= 1")
        if batch_size < fingers_per_batch:
            raise ValueError("batch_size must be >= fingers_per_batch")
        if image_pairs_per_finger < 1:
            raise ValueError("image_pairs_per_finger must be >= 1")
        if batch_size // fingers_per_batch < image_pairs_per_finger:
            raise ValueError(
                "Each finger must receive at least one positive per configured "
                "image pair; reduce image_pairs_per_finger or fingers_per_batch."
            )
        self.records = records
        self.batch_size = int(batch_size)
        self.fingers_per_batch = int(fingers_per_batch)
        self.batches_per_epoch = int(batches_per_epoch)
        self.seed = int(seed)
        self.drop_incomplete = bool(drop_incomplete)
        self.image_pairs_per_finger = int(image_pairs_per_finger)
        self._iteration = 0

        self.groups = build_finger_image_pair_index(records)
        # 只在多图对模式预计算独立物理点数，索引列表直接复用。
        self._pair_pools: dict[str, list[tuple[int, list[int]]]] = {}
        if self.image_pairs_per_finger > 1:
            for finger, pairs in self.groups.items():
                self._pair_pools[finger] = [
                    (len({records[i].point_group for i in indices}), indices)
                    for indices in pairs.values()
                ]
        self.finger_ids = [
            finger for finger, image_pairs in self.groups.items() if image_pairs
        ]
        if len(self.finger_ids) < self.fingers_per_batch:
            raise ValueError(
                f"Need at least {self.fingers_per_batch} fingers, found {len(self.finger_ids)} in dataset."
            )

    def __len__(self) -> int:
        """一个 epoch 产生多少个 batch。"""
        return self.batches_per_epoch

    def set_epoch(self, epoch: int) -> None:
        """按从0开始的epoch恢复采样序列；未调用时仍沿用原自动递增行为。"""
        if int(epoch) < 0:
            raise ValueError("Sampler epoch must be >= 0.")
        self._iteration = int(epoch)

    def _sample_multiple_pairs(
        self, finger_id: str, count: int, rng: random.Random
    ) -> list[int]:
        pools = self._pair_pools[finger_id].copy()
        rng.shuffle(pools)
        quotas = allocate_finger_pair_counts(
            count, min(self.image_pairs_per_finger, len(pools))
        )
        seen: set[int] = set()
        selected_pairs: list[list[int]] = []
        selections: list[list[int]] = []
        for quota in quotas:
            # 优先选能提供足够新点的图对。独立点数足够大时无需扫描记录。
            best, best_count = 0, -1
            for pos, (capacity, indices) in enumerate(pools):
                if capacity <= best_count:
                    continue
                available = capacity
                if seen and capacity < quota + len(seen):
                    available = len({self.records[i].point_group for i in indices} - seen)
                if available > best_count:
                    best, best_count = pos, available
                    if available >= quota:
                        break

            capacity, indices = pools.pop(best)
            selected_pairs.append(indices)
            # 每行对应不同点时，随机前缀足以覆盖配额及所有可能的冲突。
            size = min(len(indices), quota + len(seen)) if capacity == len(indices) else len(indices)
            candidates = rng.sample(indices, size)
            chosen = []
            for index in candidates:
                point = self.records[index].point_group
                if point not in seen:
                    chosen.append(index)
                    seen.add(point)
                    if len(chosen) == quota:
                        break
            if not chosen:
                # 该图对的点都已用过。尽量把重叠点从有余量的图对挪过来，
                # 保证每个选中的图对至少有一条记录。
                donors = {
                    self.records[i].point_group: (previous, i)
                    for previous in selections if len(previous) > 1 for i in previous
                }
                for index in candidates:
                    donor = donors.get(self.records[index].point_group)
                    if donor is not None:
                        previous, old_index = donor
                        previous.remove(old_index)
                        chosen.append(index)
                        break
                if not chosen:
                    chosen.append(candidates[0])
            selections.append(chosen)

        selected = [i for chosen in selections for i in chosen]
        # 先从已选图对补采其它物理点，确实不足才按缺口在原图对内重复。
        if len(selected) < count:
            shortfalls = [
                indices for indices, chosen, quota in zip(selected_pairs, selections, quotas)
                for _ in range(quota - len(chosen))
            ]
            remaining = [
                i for indices in selected_pairs for i in indices
                if self.records[i].point_group not in seen
            ]
            rng.shuffle(remaining)
            for index in remaining:
                point = self.records[index].point_group
                if point not in seen:
                    selected.append(index)
                    seen.add(point)
                    shortfalls.pop()
                    if not shortfalls:
                        break
            selected.extend(rng.choice(indices) for indices in shortfalls)
        return selected

    def __iter__(self) -> Iterator[list[int]]:
        """逐 batch 产生 dataset index 列表。"""
        # 同一个 sampler 会被 DataLoader 在每个 epoch 重新迭代。
        # seed + iteration 能保证可复现，同时不同 epoch 采样不同 batch。
        rng = random.Random(self.seed + self._iteration)
        self._iteration += 1
        for _ in range(self.batches_per_epoch):
            selected_fingers = rng.sample(self.finger_ids, self.fingers_per_batch)
            per_finger_counts = allocate_finger_pair_counts(
                self.batch_size,
                self.fingers_per_batch,
            )
            rng.shuffle(per_finger_counts)
            batch: list[int] = []
            for finger_id, finger_count in zip(selected_fingers, per_finger_counts):
                if self.image_pairs_per_finger == 1:
                    # 保持旧模式的随机调用顺序和稀疏图对补采样方式。
                    image_pair_id = rng.choice(list(self.groups[finger_id]))
                    candidates = self.groups[finger_id][image_pair_id]
                    batch.extend(sample_unique_point_indices(self.records, candidates, finger_count, rng))
                else:
                    batch.extend(self._sample_multiple_pairs(finger_id, finger_count, rng))

            # 两种模式均在指内补齐，不因稀疏图对缩短 epoch。
            rng.shuffle(batch)
            yield batch

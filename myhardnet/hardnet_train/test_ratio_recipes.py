"""不同输出头的采样、硬码距离与选模协议。"""

from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from .hadamard_loss import HammingRatioLoss
from .validation import descriptor_batch_loss


def test_ratio_recipes_share_matching_protocol():
    root = Path(__file__).parent
    reference = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    fields = (
        "batch_size", "fingers_per_batch", "image_pairs_per_finger", "extra_candidates_per_image",
        "hard_negative_strategy", "same_finger_min_coordinate_separation_px", "hard_negative_top_k",
        "hard_negative_top1_weight", "margin", "ratio_threshold", "ratio_loss_weight",
        "positive_tail_loss_weight", "positive_tail_fraction", "positive_tail_target",
    )
    outputs = set()
    for path in root.glob("config*.yaml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        native = "binary_model" in config
        training = config["training"]
        assert training["loss"] == ("native_ratio_v1" if native else "hadamard_ratio_v1"), path
        assert all(training[key] == reference["training"][key] for key in fields), path
        assert config["validation"] == reference["validation"], path
        assert config["checkpoint_selection"] == {"strategy": "binary_ratio_v1"}, path
        assert not config.get("teacher", {}).get("enabled") and not config.get("binary_loss"), path
        assert config["output_dir"] not in outputs, path
        outputs.add(config["output_dir"])


def test_native_ratio_matches_deployment_bits_and_backpropagates():
    class NativeHead(torch.nn.Module):
        def forward_features(self, patches):
            return SimpleNamespace(codes=patches >= 0, continuous=patches.tanh())

    # 两个正样本分别有 1/4 和 2/4 位不同。额外候选只与第一个查询同帧。
    anchor = torch.tensor([[1., -1., 0., 1.], [-1., 1., -1., 1.]], requires_grad=True)
    positive = torch.tensor([[1., -1., -1., 1.], [-1., 1., 1., -1.]])
    extra = anchor[:1].detach().clone().requires_grad_()
    batch = {
        "anchor": anchor, "positive": positive, "extra_patches": extra,
        "point_group": torch.arange(2), "finger_group": torch.arange(2),
        "anchor_xy": torch.zeros(2, 2), "positive_xy": torch.zeros(2, 2),
        "anchor_coordinate_frame_group": torch.tensor([2, 3]),
        "positive_coordinate_frame_group": torch.arange(2),
        "extra_xy": torch.tensor([[20., 0.]]), "extra_point_group": torch.tensor([3]),
        "extra_frame_group": torch.tensor([0]),
    }
    loss, stats = descriptor_batch_loss(
        NativeHead(), HammingRatioLoss(), batch, torch.device("cpu"), False, None, False
    )
    expected = ((anchor >= 0) != (positive >= 0)).float().mean(dim=1)
    torch.testing.assert_close(stats["pos_dist"], expected)
    assert stats["ratio_valid_count"] == 1 and stats["ratio_correct_count"] == 0
    torch.testing.assert_close(stats["ratio_loss"], torch.tensor(0.26))
    loss.backward()
    assert anchor.grad.abs().sum() > 0 and extra.grad.abs().sum() > 0

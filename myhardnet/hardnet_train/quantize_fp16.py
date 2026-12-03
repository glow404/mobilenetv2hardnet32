"""Create a half-precision, inference-only copy of a float descriptor checkpoint.

Run from the ``myhardnet`` directory:
    python -m hardnet_train.quantize_fp16

Optional paths:
    python -m hardnet_train.quantize_fp16 \
        --input models/m0_256_v2/best.pt \
        --output models/m0_256_v2/best_fp16.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

import torch

from .model import (
    build_descriptor_model,
    checkpoint_model_architecture,
    checkpoint_model_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "models" / "m0_256_v2" / "best.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "m0_256_v2" / "best_fp16.pt"


def _load_checkpoint(path: Path) -> Mapping[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Expected a checkpoint dictionary, got {type(checkpoint).__name__}.")
    return checkpoint


def _tensor_bytes(state: Mapping[str, torch.Tensor]) -> int:
    return sum(value.numel() * value.element_size() for value in state.values())


def convert_checkpoint(input_path: Path, output_path: Path) -> None:
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if input_path == output_path:
        raise ValueError("Input and output paths must be different; the source checkpoint is preserved.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input checkpoint does not exist: {input_path}")

    checkpoint = _load_checkpoint(input_path)
    descriptor_kind = str(checkpoint.get("descriptor_kind", "float")).strip().lower()
    if descriptor_kind not in {"float", "l2", "float_l2"}:
        raise ValueError(f"Only floating-point descriptor checkpoints are supported, got {descriptor_kind!r}.")

    state = checkpoint.get("model")
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint must contain a model state dictionary under the 'model' key.")

    model_config = checkpoint_model_config(checkpoint)
    model_config["architecture"] = checkpoint_model_architecture(checkpoint)
    model_config["descriptor_dim"] = int(checkpoint.get("descriptor_dim", model_config.get("descriptor_dim", 0)))
    if model_config["descriptor_dim"] <= 0:
        raise ValueError("Could not determine a valid descriptor_dim from the checkpoint.")

    model = build_descriptor_model(model_config)
    model.load_state_dict(state)
    model.eval().to(dtype=torch.float16)
    fp16_state = model.state_dict()

    # Keep inference metadata and model configuration, while omitting training-only
    # optimizer/scaler state so the output contains only the deployable model.
    output_checkpoint = dict(checkpoint)
    output_checkpoint["model"] = fp16_state
    output_checkpoint["inference_dtype"] = "float16"
    output_checkpoint["inference_only"] = True
    output_checkpoint.pop("optimizer", None)
    output_checkpoint.pop("amp_scaler", None)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_checkpoint, output_path)

    source_model_bytes = _tensor_bytes(state)
    fp16_model_bytes = _tensor_bytes(fp16_state)
    source_file_bytes = input_path.stat().st_size
    output_file_bytes = output_path.stat().st_size
    reduction = 100.0 * (1.0 - fp16_model_bytes / source_model_bytes) if source_model_bytes else 0.0

    print(f"Input checkpoint:       {input_path} ({source_file_bytes:,} bytes)")
    print(f"Output checkpoint:      {output_path} ({output_file_bytes:,} bytes)")
    print(f"FP32 model tensors:     {source_model_bytes:,} bytes")
    print(f"FP16 model tensors:     {fp16_model_bytes:,} bytes")
    print(f"Model tensor reduction: {reduction:.2f}%")
    print("The original checkpoint was not modified.")
    print("Use FP16 inputs and an inference backend that supports FP16 to run this model.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a float HardNet checkpoint to FP16 inference weights.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help=f"Source checkpoint (default: {DEFAULT_INPUT})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"FP16 output checkpoint (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()
    convert_checkpoint(args.input, args.output)


if __name__ == "__main__":
    main()

import json

import numpy as np
import pytest
import torch

from myhardnet.hardnet_train.model import HardNet
from myhardnet.match_new.cpu_inference_backends import ensure_onnx_model
from myhardnet.match_new.runtime import HardNetDescriptor


@pytest.fixture
def checkpoints(tmp_path):
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = HardNet(descriptor_dim=8).eval()
        metadata = {"model_architecture": "hardnet", "descriptor_dim": 8}
        fp32 = tmp_path / "fp32.pt"
        fp16 = tmp_path / "fp16.pt"
        torch.save({**metadata, "model": model.state_dict()}, fp32)
        torch.save(
            {**metadata, "model": model.half().state_dict(), "inference_dtype": "float16"},
            fp16,
        )
        yield fp32, fp16
    finally:
        torch.set_num_threads(original_threads)


def _config(path, **model_options):
    return {"model": {
        "checkpoint": str(path),
        "device": "cpu",
        "cpu_num_threads": 1,
        "backend_num_threads": 1,
        "batch_size": 2,
        "fixed_inference_batch_size": 2,
        **model_options,
    }}


def _patches():
    return np.random.default_rng(42).standard_normal((3, 32, 32), dtype=np.float32)


@pytest.mark.parametrize("backend", ["pytorch", "onnxruntime", "openvino"])
def test_cpu_accepts_fp16_weight_file(checkpoints, tmp_path, backend):
    if backend != "pytorch":
        pytest.importorskip("onnx")
        pytest.importorskip(backend)
    fp32, fp16 = checkpoints
    options = dict(inference_backend=backend, inference_precision="fp16")
    if backend != "pytorch":
        options["onnx_path"] = str(tmp_path / "descriptors.onnx")
    original = HardNetDescriptor(_config(fp32, **options))
    expected, original_timing = original.describe_with_timing(_patches())
    with pytest.warns(RuntimeWarning, match="uses FP32 inference"):
        rounded = HardNetDescriptor(_config(fp16, **options))
    actual, timing = rounded.describe_with_timing(_patches())

    assert actual.shape == (3, 8)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=3e-3, rtol=0)
    assert original_timing["hardnet_checkpoint_storage_dtype"] == "float32"
    assert timing["hardnet_checkpoint_storage_dtype"] == "float16"
    assert timing["hardnet_inference_weight_dtype"] == "float32"
    assert timing["hardnet_inference_input_dtype"] == "float32"
    assert timing["hardnet_inference_precision"] == "fp32"
    assert timing["hardnet_inference_precision_mode"] == "native"


def test_hadamard_keeps_packed_output(checkpoints):
    _, fp16 = checkpoints
    with pytest.warns(RuntimeWarning, match="uses FP32 inference"):
        runtime = HardNetDescriptor(_config(
            fp16, hadamard_binarization={"enabled": True, "order": 8},
        ))
    codes = runtime.describe(_patches())
    assert codes.shape == (3, 1)
    assert codes.dtype == np.uint8


def test_rejects_mismatched_dtype_metadata(checkpoints, tmp_path):
    fp32, _ = checkpoints
    checkpoint = torch.load(fp32, map_location="cpu")
    checkpoint["inference_dtype"] = "float16"
    mislabeled = tmp_path / "mislabeled.pt"
    torch.save(checkpoint, mislabeled)
    with pytest.raises(ValueError, match="inference_dtype=.*float16.*float32"):
        HardNetDescriptor(_config(mislabeled))


def test_onnx_cache_reexports_when_input_dtype_changes(tmp_path):
    onnx = pytest.importorskip("onnx")
    checkpoint = tmp_path / "weights.pt"
    model = torch.nn.Conv2d(1, 1, kernel_size=1)
    torch.save(model.state_dict(), checkpoint)
    onnx_path = tmp_path / "descriptors.onnx"
    options = dict(
        checkpoint_path=checkpoint,
        native_binary=False,
        patch_size=32,
        fused_conv_bn_pairs=0,
        configured_path=onnx_path,
    )
    for dtype, name, element_type in (
        (torch.float32, "float32", onnx.TensorProto.FLOAT),
        (torch.float16, "float16", onnx.TensorProto.FLOAT16),
    ):
        ensure_onnx_model(model.to(dtype=dtype), **options)
        graph_input = onnx.load(onnx_path).graph.input[0]
        assert graph_input.type.tensor_type.elem_type == element_type
        manifest = onnx_path.with_suffix(".onnx.json")
        assert json.loads(manifest.read_text(encoding="utf-8"))["input_dtype"] == name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_distinguishes_native_fp16_and_fp32_autocast(checkpoints):
    fp32, fp16 = checkpoints
    options = dict(device="cuda", inference_precision="fp16", fallback_to_cpu=False)
    for path, model_dtype, mode in (
        (fp32, torch.float32, "autocast"),
        (fp16, torch.float16, "native"),
    ):
        runtime = HardNetDescriptor(_config(path, **options))
        actual, timing = runtime.describe_with_timing(_patches())
        assert actual.shape == (3, 8)
        assert actual.dtype == np.float32
        assert np.isfinite(actual).all()
        assert next(runtime.model.parameters()).dtype == model_dtype
        assert timing["hardnet_inference_precision"] == "fp16"
        assert timing["hardnet_inference_precision_mode"] == mode

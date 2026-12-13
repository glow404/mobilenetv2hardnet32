"""随机抽样、RSS 口径及独立进程的最小回归测试。"""

import csv
import json
import subprocess
import sys

import pytest
import yaml

from myhardnet.match_new.benchmark_matching import HERE, read_settings, sample_workload
from myhardnet.match_new.benchmark_metrics import RssSampler, summarize_ms


def test_percentiles_use_linear_interpolation():
    assert summarize_ms([30., 10., 20.]) == {"mean": 20., "p50": 20., "p95": 29., "max": 30.}


def test_rss_peaks_are_reset_at_each_window():
    values = iter([10, 20, 30, 11, 12])
    sampler = RssSampler(1000, lambda: next(values))
    with sampler.window("sift") as first:
        sampler.mark("hardnet")
    with sampler.window("matching") as second:
        pass
    assert first["stage_peak_rss_bytes"] == {"sift": 20, "hardnet": 30}
    assert first["peak_rss_stage"] == "hardnet"
    assert second["peak_rss_bytes"] == 12
    assert second["rss_sample_count"] == 2


def test_sampling_is_fixed_and_separates_gallery_from_genuine():
    rows = [{"identity_id": identity, "image_path": f"{identity}/{i}.bmp"}
            for identity in ("a", "b", "c") for i in range(7)]
    workload = {"seed": 42, "genuine_queries": 2, "impostor_queries": 3}
    enrollment = {"enrollment_images_per_identity": 4, "selection_strategy": "random", "random_seed": 42}
    chosen = sample_workload(rows, enrollment, workload)
    assert chosen == sample_workload(list(reversed(rows)), enrollment, workload)
    gallery = {r["image_path"] for r in chosen["gallery"]}
    assert len(gallery) == 4
    assert len(chosen["queries"]) == 5
    for query in chosen["queries"]:
        assert query["row"]["image_path"] not in gallery
        assert (query["row"]["identity_id"] == chosen["target_identity"]) == (query["query_kind"] == "genuine")


def test_rejects_variants_with_different_dataset(tmp_path):
    path = tmp_path / "bench.yaml"
    path.write_text("variants: [{id: test, overrides: {data: {image_root: other}}}]", encoding="utf-8")
    with pytest.raises(ValueError, match="全组共享"):
        read_settings(path)


def test_benchmark_smoke_both_modes(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("psutil")
    from myhardnet.hardnet_train.model import HardNet

    image_root = tmp_path / "images"
    rng = np.random.default_rng(42)
    for identity in ("a", "b"):
        folder = image_root / identity
        folder.mkdir(parents=True)
        for index in range(3):
            image = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
            encoded, content = cv2.imencode(".png", image)
            assert encoded
            (folder / f"{index}.png").write_bytes(content.tobytes())
    checkpoint = tmp_path / "weights.pt"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = HardNet(descriptor_dim=8)
        torch.save({"model": model.state_dict(), "model_architecture": "hardnet", "descriptor_dim": 8}, checkpoint)
    finally:
        torch.set_num_threads(threads)

    source = tmp_path / "source.yaml"
    source.write_text(yaml.safe_dump({
        "model": {"checkpoint": checkpoint.name, "device": "cpu", "cpu_num_threads": 1, "batch_size": 4},
        "data": {"image_root": image_root.name}, "output": {"output_dir": "reports"},
        "patch": {"min_overlap_ratio": 0.1}, "keypoint_filter": {"max_keypoints": 8},
        "enrollment": {"enrollment_images_per_identity": 2},
        # 即使所有分数达标也必须比完两张。
        "identification": {"match_score_threshold": 0.0},
    }), encoding="utf-8")
    bench = tmp_path / "bench.yaml"
    bench.write_text(yaml.safe_dump({
        "base_config": source.name,
        "benchmark": {"modes": ["end_to_end", "match_only"], "repeats": 1, "warmup_repeats": 1},
        "workload": {"genuine_queries": 1, "impostor_queries": 1},
    }), encoding="utf-8")
    completed = subprocess.run([sys.executable, str(HERE / "benchmark_matching.py"), "--benchmark-config", str(bench)],
                               capture_output=True, timeout=240)
    run_dir, = list((tmp_path / "reports").iterdir())
    assert completed.returncode == 0, b"\n".join([completed.stderr, *(p.read_bytes() for p in run_dir.glob("*.log"))])
    with (run_dir / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["mode"] for row in rows} == {"match_only", "end_to_end"}
    for row in rows:
        assert row["status"] == "ok"
        assert row["time_requests"] == row["memory_requests"] == row["full_scan_requests"] == "2"
        assert int(row["max_delta_rss_bytes"]) == int(row["max_request_peak_rss_bytes"]) - int(row["warm_idle_rss_bytes"])
    records = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    for mode in {r["mode"] for r in records}:
        formal = [r for r in records if r["mode"] == mode and r["phase"] == "measured"]
        assert [r["query_id"] for r in formal if r["pass"] == "time"] == [r["query_id"] for r in formal if r["pass"] == "memory"]
    assert "最大实际间隔" in (run_dir / "报告.md").read_text(encoding="utf-8")
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["字段说明"]["summary.csv"]

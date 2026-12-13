"""随机抽样 HardNet 1:1 验证；分进程测量运行时间与进程 RSS。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

# 同时支持 python -m match_new.benchmark_matching 和直接运行脚本。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from match_new.benchmark_metrics import RssSampler, STAGES, TIMING_FIELDS, summarize_ms
from match_new.utils import _merge_config, load_config, resolve_path


HERE = Path(__file__).resolve().parent
MODES = ("end_to_end", "match_only")
DEFAULTS = {
    "benchmark": {
        "modes": ["end_to_end"], "repeats": 3, "warmup_repeats": 2,
        "sample_interval_ms": 1.0, "opencv_num_threads": 1,
        "max_delta_rss_bytes": 30_000_000, "max_mean_request_ms": 100.0,
    },
    "workload": {"seed": 42, "genuine_queries": 5, "impostor_queries": 5, "force_full_scan": True},
    "variants": [{"id": "default", "overrides": {}}],
}
SUMMARY_FIELDS = {
    "variant_id": "测试配置编号；具体有效参数见 run.json",
    "mode": "end_to_end=完整识别；match_only=预先生成查询模板后只匹配",
    "status": "ok=已完成；error=工作进程或输入失败；不等同于性能门槛通过",
    "inference_backend": "完整识别轮实际使用的推理后端；纯匹配不做推理",
    "inference_device": "完整识别轮实际使用的推理设备；RSS 不含 GPU 显存",
    "inference_precision": "完整识别轮实际推理精度，不一定等于 checkpoint 存储精度",
    "inference_batch_limit": "有效推理分批上限；非零固定批量优先于 batch_size",
    "backend_num_threads_config": "外部推理后端的线程配置（0 表示后端自选）；非实测线程总数",
    "opencv_num_threads": "实际 OpenCV 线程设置",
    "torch_num_threads": "完整识别轮的 PyTorch CPU 线程设置",
    "error": "失败阶段及日志位置；成功时留空",
    "time_requests": "正式耗时记录条数，不含预热",
    "memory_requests": "正式内存记录条数，不含冷请求和预热",
    "unique_queries": "固定清单中的不同查询图数，重复测量不算新图",
    "gallery_templates": "每次请求使用的指定身份的注册模板数",
    "full_scan_requests": "正式耗时轮实际对比全部注册模板的请求数",
    "ransac_requests": "正式耗时轮进入至少一次 RANSAC 的请求数",
    "texture_requests": "正式耗时轮进入至少一次纹理验证的请求数",
    "max_patches": "正式耗时轮每次 query 的最大有效 patch / 描述子数",
    "min_patches": "正式耗时轮每次 query 的最小有效 patch / 描述子数，用来判断是否覆盖目标负载",
    "max_inference_batch": "正式耗时轮最大实际推理批量，含固定批量的填充行；纯匹配不适用",
    **{f"request_{stat}_ms": f"正式完整请求耗时的{label}（毫秒）" for stat, label in
       (("mean", "平均值"), ("p50", "第 50 百分位"), ("p95", "第 95 百分位"), ("max", "最大值"))},
    "rss_before_load_bytes": "导入识别库和加载模型、模板之前的进程 RSS",
    "startup_peak_rss_bytes": "识别库导入和模型、模板、查询输入加载期间观测到的最高进程 RSS",
    "rss_loaded_bytes": "上述加载完成但尚未执行测量请求时的空闲 RSS",
    "first_request_peak_rss_bytes": "第一次识别请求（进程尚未跑过完整请求）的绝对峰值 RSS",
    "first_request_delta_rss_bytes": "第一次请求的观测峰值相对加载后空闲 RSS 的增量",
    "warmup_peak_rss_bytes": "其余预热请求的最大绝对峰值 RSS，不含首个冷请求",
    "warm_idle_rss_bytes": "完整路径预热后、稳态请求开始前的固定空闲 RSS 基线",
    "max_request_peak_rss_bytes": "正式内存轮所有请求的最大绝对峰值 RSS",
    "max_delta_rss_bytes": "最大稳态请求峰值减预热后空闲基线（有符号字节数）",
    "max_observed_rss_bytes": "该内存进程从加载、冷请求、预热到正式请求各测量窗口的最大 RSS",
    "worst_request_id": "稳态内存峰值对应的查询请求编号",
    "worst_peak_stage": "稳态内存峰值的采样阶段，具体含义见下方",
    "max_sample_gap_ms": "各 RSS 采样窗口中相邻样本的最大实际间隔；可大于目标间隔",
    "sample_mean_time_under_limit": "完整识别且强制全量扫描时，样本平均耗时是否严格小于配置阈值",
    "sample_delta_rss_under_limit": "完整识别且强制全量扫描时，样本最大稳态 ΔRSS 是否严格小于配置阈值",
}
REQUEST_FIELDS = {
    "variant_id": SUMMARY_FIELDS["variant_id"], "mode": SUMMARY_FIELDS["mode"],
    "pass": "time=不采样的耗时轮；memory=带采样的进程 RSS 轮",
    "phase": "first_request=冷请求；warmup=其余预热；measured=正式记录",
    "request_id": "本轮执行序号；不同轮使用同一采样清单，按序可对照",
    "query_id": "查询图在固定抽样清单中的编号",
    "query_kind": "genuine=本人验证；impostor=非本人验证",
    "image_hw": "输入灰度图的高、宽（像素）",
    "patches": "query 模板中的有效描述子数；纯匹配使用预先生成的描述子",
    "inference_batches": "该请求执行的推理 batch 大小及顺序（含固定批量补齐）；纯匹配为空列表",
    "templates_compared": "实际比较的注册模板张数",
    "early_stopped": "因达到接受阈值而未遍历全部注册模板",
    "ransac_templates": "实际尝试 RANSAC 的模板张数，不要求成功",
    "texture_templates": "实际触发纹理相似度计算的模板张数",
    "accepted": "是否按当前阈值接受；统计样本负载用，不生成 FAR/FRR",
    "score": "最终融合分数；允许早停时不保证是全部模板中的最大值",
    "acceptance_threshold": "该 query 实际生效的身份接受阈值",
    "timing_ms": "耗时轮的阶段明细（毫秒），字段说明见耗时节",
    "peak_rss_bytes": "本请求观测到的最高进程 RSS（字节）",
    "delta_rss_bytes": "相对固定预热后空闲基线的增量；仅正式内存请求",
    "peak_rss_stage": "观测峰值首次出现的阶段；同峰值取第一次",
    "stage_peak_rss_bytes": "各阶段观测到的绝对进程 RSS；不是阶段独占且不可相加",
    "rss_sample_count": "本请求的 RSS 样本数，含请求与阶段边界样本",
    "max_sample_gap_ms": SUMMARY_FIELDS["max_sample_gap_ms"],
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nonnegative_int(value: Any, key: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} 必须是大于等于 {minimum} 的整数")
    return value


def read_settings(path: Path | None) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path is not None else {}
    if not isinstance(raw, dict) or set(raw) - {*DEFAULTS, "base_config"}:
        raise ValueError("测试配置只接受 base_config、benchmark、workload、variants")
    for section in ("benchmark", "workload"):
        values = raw.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"{section} 必须是 YAML 映射")
        valid_keys = set(DEFAULTS[section])
        if section == "benchmark":
            valid_keys.add("output_dir")
        unknown = set(values) - valid_keys
        if unknown:
            raise ValueError(f"无效的 {section} 配置: {list(unknown)}")
    for key, value in (("base_config", raw.get("base_config")), ("benchmark.output_dir", raw.get("benchmark", {}).get("output_dir"))):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{key} 必须是路径字符串")
    settings = _merge_config(DEFAULTS, raw)
    benchmark, workload = settings["benchmark"], settings["workload"]
    modes = benchmark["modes"]
    if not isinstance(modes, list) or not modes or any(mode not in MODES for mode in modes) or len(set(modes)) != len(modes):
        raise ValueError(f"benchmark.modes 必须是不重复的模式列表: {MODES}")
    for key in ("repeats", "warmup_repeats", "max_delta_rss_bytes"):
        nonnegative_int(benchmark[key], key, 1)
    nonnegative_int(benchmark["opencv_num_threads"], "opencv_num_threads")
    for key in ("sample_interval_ms", "max_mean_request_ms"):
        value = benchmark[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} 必须是有限的正数")
    for key in ("seed", "genuine_queries", "impostor_queries"):
        nonnegative_int(workload[key], key)
    if not workload["genuine_queries"] + workload["impostor_queries"]:
        raise ValueError("至少要抽取 1 张查询图")
    if type(workload["force_full_scan"]) is not bool:
        raise ValueError("force_full_scan 必须是 true 或 false")
    variants = settings["variants"]
    if not isinstance(variants, list) or not variants:
        raise ValueError("variants 至少包含一个配置组合")
    ids = set()
    for variant in variants:
        if not isinstance(variant, dict) or set(variant) - {"id", "overrides"}:
            raise ValueError("每组配置只能包含 id 和 overrides")
        name, overrides = variant.get("id"), variant.get("overrides", {})
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name.casefold() in ids:
            raise ValueError(f"variant id 只能用字母、数字、下划线和连字符，且不可重复: {name!r}")
        if not isinstance(overrides, dict) or set(overrides) - {
            "model", "sift", "patch", "keypoint_filter", "matching", "texture_verification",
            "quality_adaptation", "identification", "frontend",
        } or any(not isinstance(value, dict) for value in overrides.values()):
            raise ValueError(f"{name}: overrides 必须按算法配置节书写，数据集、注册规则和输出目录全组共享")
        ids.add(name.casefold())
    return settings


def sample_workload(rows: list[dict[str, str]], enrollment: dict, workload: dict) -> dict:
    from match_new.template_builder import select_enrollment_rows

    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: (row["identity_id"], row["image_path"])):
        groups[row["identity_id"]].append(row)
    count = nonnegative_int(enrollment.get("enrollment_images_per_identity", 40), "注册张数", 1)
    genuine, impostor = workload["genuine_queries"], workload["impostor_queries"]
    eligible = [key for key, group in groups.items()
                if len(group) >= count + genuine and len(rows) - len(group) >= impostor]
    if not eligible:
        raise ValueError(f"没有身份满足 {count} 张注册图、{genuine} 张留出本人图及 {impostor} 张非本人图。"
                         "请检查数据集，或在测试配置中降低查询抽样数。")
    rng = random.Random(workload["seed"])
    target = rng.choice(eligible)
    gallery = select_enrollment_rows(
        groups[target], count, enrollment.get("selection_strategy", "first"),
        seed=int(enrollment.get("random_seed", 42)),
    )
    registered = {row["image_path"] for row in gallery}
    queries = [
        {"query_kind": kind, "row": row}
        for kind, pool, size in (
            ("genuine", [r for r in groups[target] if r["image_path"] not in registered], genuine),
            ("impostor", [r for r in rows if r["identity_id"] != target], impostor),
        )
        for row in rng.sample(sorted(pool, key=lambda r: r["image_path"]), size)
    ]
    rng.shuffle(queries)
    for i, query in enumerate(queries):
        query["query_id"] = f"q{i + 1:03d}"
    return {"target_identity": target, "gallery": gallery, "queries": queries}


def new_model(config: dict):
    from match_new.runtime import HardNetDescriptor

    model = HardNetDescriptor(config)
    requested = str(config.get("model", {}).get("device", "auto")).strip().lower()
    if requested not in {"auto", str(model.device), model.device.type}:
        raise RuntimeError(f"请求推理设备 {requested}，实际设备 {model.device}；不将回退计为该配置的结果")
    return model


def worker_prepare(job: dict) -> dict:
    import cv2
    import torch
    from match_new.frontend_data import attach_frontend_metadata
    from match_new.runtime import build_sift
    from match_new.template_builder import build_hardnet_template_from_image, save_hardnet_template_payload

    config, settings, manifest = job["config"], job["settings"], job["manifest"]
    cv2.setNumThreads(settings["benchmark"]["opencv_num_threads"])
    hardnet, sift = new_model(config), build_sift(config)
    work_dir = Path(job["work_dir"])
    specs = attach_frontend_metadata(
        [*manifest["gallery"], *(q["row"] for q in manifest["queries"])], config,
    )
    n = len(manifest["gallery"])
    for i, row in enumerate(specs):
        if i >= n and "match_only" not in settings["benchmark"]["modes"]:
            break
        template, _ = build_hardnet_template_from_image(row, hardnet, sift, config)
        if i < n and not template["hardnet_descriptors"].shape[0]:
            raise ValueError(f"注册图没有有效描述子: {row['image_path']}")
        save_hardnet_template_payload(work_dir / f"template_{i}.npz", template)
    return {
        "backend": hardnet.inference_backend, "device": str(hardnet.device),
        "precision": hardnet.inference_precision, "weight_dtype": str(hardnet.model_dtype),
        "checkpoint_storage_dtype": hardnet.checkpoint_storage_dtype,
        "descriptor_kind": hardnet.descriptor_kind, "descriptor_dim": hardnet.descriptor_dim,
        "opencv_num_threads": cv2.getNumThreads(), "torch_num_threads": torch.get_num_threads(),
        "batch_size": hardnet.batch_size, "fixed_inference_batch_size": hardnet.fixed_inference_batch_size,
    }


def worker_measure(job: dict, mode: str, pass_name: str) -> dict:
    config, settings, manifest = job["config"], job["settings"], job["manifest"]
    options = settings["benchmark"]
    n = len(manifest["gallery"])
    work_dir = Path(job["work_dir"])
    memory = pass_name == "memory"
    sampler = None
    stats: dict[str, Any] = {}
    if memory:
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("RSS 采样需要 psutil：python -m pip install psutil") from exc
        process = psutil.Process()
        sampler = RssSampler(options["sample_interval_ms"], lambda: process.memory_info().rss)

    records = []
    with sampler if sampler is not None else nullcontext():
        if sampler:
            stats["rss_before_load_bytes"] = sampler.read_rss()
        with sampler.window("startup") if sampler is not None else nullcontext() as startup:
            import cv2
            from match_new.frontend_data import attach_frontend_metadata
            from match_new.identity_matcher import (
                _identity_acceptance_threshold, load_template_cached, score_query_against_identity,
            )
            from match_new.runtime import build_sift, imread_grayscale
            from match_new.template_builder import build_hardnet_template_from_image

            cv2.setNumThreads(options["opencv_num_threads"])
            cv2.setRNGSeed(settings["workload"]["seed"] % (2**31))
            cache: dict = {}
            paths = [str(work_dir / f"template_{i}.npz") for i in range(n)]
            for path in paths:
                load_template_cached(path, cache, require="hardnet")
            identity = {"identity_id": manifest["target_identity"], "template_paths": paths}
            queries = manifest["queries"]
            if mode == "end_to_end":
                hardnet, sift = new_model(config), build_sift(config)
                query_rows = attach_frontend_metadata([q["row"] for q in queries], config)
                inputs = [imread_grayscale(row["image_path"]) for row in query_rows]
                for row, img in zip(query_rows, inputs):
                    if img is None:
                        raise ValueError(f"无法读取查询图: {row['image_path']}")
            else:
                inputs = [load_template_cached(work_dir / f"template_{i + n}.npz", cache, require="hardnet")
                          for i in range(len(queries))]
        if sampler:
            stats["startup_peak_rss_bytes"] = startup["peak_rss_bytes"]
            stats["rss_loaded_bytes"] = sampler.read_rss()

        def request(index: int, phase: str, request_id: int) -> dict:
            image_input = inputs[index]
            trace = sampler.mark if sampler is not None else None
            start_stage = "request_start" if mode == "end_to_end" else "matching"
            with sampler.window(start_stage) if sampler is not None else nullcontext() as rss:
                started = time.perf_counter()
                if mode == "end_to_end":
                    template, build = build_hardnet_template_from_image(
                        query_rows[index], hardnet, sift, config, image=image_input, on_stage=trace,
                    )
                    if trace:
                        trace("matching")
                else:
                    template, build = image_input, {}
                match_started = time.perf_counter()
                result = score_query_against_identity(
                    template, identity, config, cache,
                    allow_early_stop=not settings["workload"]["force_full_scan"],
                )
                threshold = _identity_acceptance_threshold(result, config)
                accepted = result["score"] >= threshold
                ended = time.perf_counter()
            query = queries[index]
            points = int(template["hardnet_descriptors"].shape[0])
            batches = []
            if mode == "end_to_end":
                fixed = hardnet.fixed_inference_batch_size
                size = fixed or hardnet.batch_size
                batches = [fixed or min(size, points - offset) for offset in range(0, points, size)]
            compared = result["num_templates_compared"]
            record = {
                "variant_id": job["variant_id"], "mode": mode, "pass": pass_name, "phase": phase,
                "request_id": request_id, "query_id": query["query_id"], "query_kind": query["query_kind"],
                "image_hw": list(template["overlap_image"].shape), "patches": points,
                "inference_batches": batches, "templates_compared": compared, "early_stopped": compared < n,
                "ransac_templates": result["templates_with_ransac_attempted"],
                "texture_templates": result["templates_with_texture_evaluated"],
                "accepted": accepted, "score": result["score"], "acceptance_threshold": threshold,
            }
            if rss is not None:
                record.update(rss)
                if phase == "measured":
                    record["delta_rss_bytes"] = rss["peak_rss_bytes"] - stats["warm_idle_rss_bytes"]
            elif phase == "measured":
                record["timing_ms"] = {
                    **{k: float(build[k]) for k in TIMING_FIELDS if k in build},
                    **{k: float(result[k]) for k in TIMING_FIELDS if k in result},
                    "request_ms": (ended - started) * 1000,
                    "matching_ms": (ended - match_started) * 1000,
                }
                if mode == "end_to_end":
                    record["timing_ms"]["query_build_ms"] = (match_started - started) * 1000
            return record

        warm_count = len(queries) * options["warmup_repeats"]
        for j in range(warm_count):
            record = request(j % len(queries), "first_request" if j == 0 else "warmup", j + 1)
            records.append(record)
        if sampler:
            stats["warm_idle_rss_bytes"] = sampler.read_rss()
            stats["startup_max_sample_gap_ms"] = startup["max_sample_gap_ms"]
            stats["startup_rss_sample_count"] = startup["rss_sample_count"]
        for j in range(len(queries) * options["repeats"]):
            records.append(request(j % len(queries), "measured", warm_count + j + 1))
    actual = {"opencv_num_threads": cv2.getNumThreads()}
    if mode == "end_to_end":
        import torch

        actual.update(
            inference_backend=hardnet.inference_backend,
            inference_device=str(hardnet.device),
            inference_precision=hardnet.inference_precision,
            inference_batch_limit=hardnet.fixed_inference_batch_size or hardnet.batch_size,
            backend_num_threads_config=(int(config["model"].get("backend_num_threads", 0))
                                        if hardnet.cpu_backend is not None else None),
            torch_num_threads=torch.get_num_threads(),
        )
    return {"stats": stats, "records": records, "actual": actual}


def launch(job_file: Path, run_dir: Path, label: str, action: str, *args: str) -> dict:
    log = run_dir / f"worker_{label}.log"
    result_file = job_file.parent / f"result_{label}.json"
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
             "--worker", action, str(job_file), str(result_file), *args],
            stdout=out, stderr=subprocess.STDOUT, check=False,
        )
    if proc.returncode != 0 or not result_file.is_file():
        raise RuntimeError(f"{label} 工作进程失败（退出码 {proc.returncode}）；见 {log.name}")
    return read_json(result_file)


def summarize_variant(mode: str, time_result: dict, memory_result: dict, n: int, settings: dict) -> tuple[dict, dict]:
    ts = [r for r in time_result["records"] if r["phase"] == "measured"]
    ms = [r for r in memory_result["records"] if r["phase"] == "measured"]
    stats = memory_result["stats"]
    first = memory_result["records"][0]["peak_rss_bytes"]
    warm_peak = max((r["peak_rss_bytes"] for r in memory_result["records"] if r["phase"] == "warmup"), default=None)
    worst = max(ms, key=lambda row: row["peak_rss_bytes"])
    full_scan = sum(r["templates_compared"] == n for r in ts)
    actual_batches = [b for r in ts for b in r["inference_batches"]]
    stage_times = {
        k: summarize_ms([r["timing_ms"][k] for r in ts if k in r["timing_ms"]])
        for k in TIMING_FIELDS if any(k in r["timing_ms"] for r in ts)
    }
    if time_result["actual"] != memory_result["actual"]:
        raise RuntimeError("时间轮和内存轮实际运行参数不一致")
    summary = {
        **time_result["actual"],
        "status": "ok", "time_requests": len(ts), "memory_requests": len(ms),
        "full_scan_requests": full_scan,
        "ransac_requests": sum(r["ransac_templates"] > 0 for r in ts),
        "texture_requests": sum(r["texture_templates"] > 0 for r in ts),
        "max_patches": max(r["patches"] for r in ts), "min_patches": min(r["patches"] for r in ts),
        "max_inference_batch": max(actual_batches, default=None),
        **{f"request_{k}_ms": round(v, 4) for k, v in stage_times["request_ms"].items()},
        **{k: v for k, v in stats.items() if k in SUMMARY_FIELDS},
        "first_request_peak_rss_bytes": first,
        "first_request_delta_rss_bytes": first - stats["rss_loaded_bytes"],
        "warmup_peak_rss_bytes": warm_peak,
        "max_request_peak_rss_bytes": worst["peak_rss_bytes"],
        "max_delta_rss_bytes": worst["delta_rss_bytes"],
        "max_observed_rss_bytes": max(stats["startup_peak_rss_bytes"], first, warm_peak or 0,
                                      stats["warm_idle_rss_bytes"], worst["peak_rss_bytes"], stats["rss_loaded_bytes"]),
        "worst_request_id": worst["request_id"], "worst_peak_stage": worst["peak_rss_stage"],
        "max_sample_gap_ms": max(stats["startup_max_sample_gap_ms"], *(r["max_sample_gap_ms"] for r in memory_result["records"])),
    }
    if mode == "end_to_end" and settings["workload"]["force_full_scan"]:
        if full_scan != len(ts) or any(r["templates_compared"] != n for r in ms):
            raise RuntimeError("强制全量扫描的请求未比较全部注册模板")
        opts = settings["benchmark"]
        summary["sample_mean_time_under_limit"] = stage_times["request_ms"]["mean"] < opts["max_mean_request_ms"]
        summary["sample_delta_rss_under_limit"] = worst["delta_rss_bytes"] < opts["max_delta_rss_bytes"]
    return summary, {
        "timing_ms": stage_times,
        "stage_peak_rss_bytes": {
            stage: max(r["stage_peak_rss_bytes"].get(stage, 0) for r in ms)
            for stage in STAGES if any(stage in r["stage_peak_rss_bytes"] for r in ms)
        },
        "startup_rss_sample_count": stats["startup_rss_sample_count"],
    }


def report(run_dir: Path, rows: list[dict], details: dict, run: dict) -> None:
    with (run_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    write_json(run_dir / "run.json", {**run, "details": details, "字段说明": {
        "summary.csv": SUMMARY_FIELDS, "requests.jsonl": REQUEST_FIELDS, "耗时": TIMING_FIELDS, "RSS 阶段": STAGES,
    }})
    lines = [
        "# 随机 1:1 运行时间与内存测试", "",
        "- 同一批抽样在独立进程中分别测耗时和内存；不做全库评估。",
        "- 内存单位为 bytes；1 MiB = 1,048,576 bytes。RSS 是 CPU 进程驻留内存，不含 GPU 显存。",
        "- 内存数据是采样观测值，可能漏掉瞬时峰值。预热后被保留的工作区计入基线，阶段峰值不可相加。",
        "- 耗时使用单调墙钟；p50/p95 使用线性插值。未触发的匹配子阶段按 0 计入统计；区间有包含关系，不相加。",
        "- 查询灰度图提前解码并保留在内存；质量表元数据提前关联；启用时每次查询的掩码读取计入请求。",
        "- 冷请求是新工作进程在加载完成后的首个请求，不含离线建模或 ONNX 首次导出，也不代表清空操作系统文件缓存。",
        "- 门槛字段只反映本轮抽样，不能作为全库、目标端或最坏情况通过证明。", "",
        "## 结果概览", "",
        "| 配置 | 模式 | 状态 | 平均 ms | p95 ms | 预热空闲 MiB | 稳态最大 MiB | 稳态 Δ MiB | 冷启动/预热/正式最高 MiB |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        def mib(key: str) -> str:
            return f"{row[key] / 2**20:.2f}" if key in row else "—"
        lines.append(f"| {row['variant_id']} | {row['mode']} | {row['status']} | {row.get('request_mean_ms', '—')} | "
                     f"{row.get('request_p95_ms', '—')} | {mib('warm_idle_rss_bytes')} | {mib('max_request_peak_rss_bytes')} | "
                     f"{mib('max_delta_rss_bytes')} | {mib('max_observed_rss_bytes')} |")
    for row in rows:
        variant, mode = row["variant_id"], row["mode"]
        if row["status"] == "error":
            lines.extend(["", f"- {variant} / {mode}：{row['error']}"])
            continue
        detail = details[variant][mode]
        lines.extend(["", f"## {variant} / {mode}", "", "| 耗时项 | 平均 ms | p50 ms | p95 ms | 最大 ms |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for key, values in detail["timing_ms"].items():
            lines.append(f"| {TIMING_FIELDS[key]} | " + " | ".join(f"{values[k]:.4f}" for k in ("mean", "p50", "p95", "max")) + " |")
        lines.extend(["", "| 正式请求 RSS 阶段 | 最大绝对 RSS（MiB） |", "| --- | ---: |"])
        lines.extend(f"| {STAGES[key]} | {value / 2**20:.2f} |" for key, value in detail["stage_peak_rss_bytes"].items())
    for title, definitions in (("汇总表字段", SUMMARY_FIELDS), ("逐请求字段", REQUEST_FIELDS),
                               ("耗时明细字段", TIMING_FIELDS), ("内存采样阶段", STAGES)):
        lines.extend(["", f"## {title}", ""])
        lines.extend(f"- `{key}`：{label}" for key, label in definitions.items())
    (run_dir / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--worker":
        _, action, job_file, result_file, *worker_args = args
        job = read_json(Path(job_file))
        payload = worker_prepare(job) if action == "prepare" else worker_measure(job, *worker_args)
        write_json(Path(result_file), payload)
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="识别配置，默认加载 config_match_new.yaml")
    parser.add_argument("--benchmark-config", type=Path, help="可选 YAML：抽样规则和多组参数覆盖")
    parser.add_argument("--image-root", type=Path, help="覆盖数据集根目录")
    parser.add_argument("--output-dir", type=Path, help="覆盖报告根目录；默认继承识别配置")
    opts = parser.parse_args(args)
    settings_path = opts.benchmark_config.resolve() if opts.benchmark_config is not None else None
    settings = read_settings(settings_path)
    root = settings_path.parent if settings_path else HERE
    source = opts.config
    if source is None:
        configured_source = settings.get("base_config")
        source = root / configured_source if configured_source else HERE / "config_match_new.yaml"
    config = load_config(source)
    if opts.image_root is not None:
        config.setdefault("data", {})["image_root"] = str(opts.image_root.resolve())
    benchmark = settings["benchmark"]
    output = opts.output_dir or (root / benchmark["output_dir"] if benchmark.get("output_dir") else None)
    if output is None:
        source_output = config.get("output", {}).get("output_dir")
        if not source_output:
            raise ValueError("源配置没有 output.output_dir，请指定 --output-dir")
        output = resolve_path(config, source_output)

    from match_new.input_loader import scan_image_metadata

    data = config.get("data", {})
    if not data.get("image_root"):
        raise ValueError("请配置 data.image_root 或传入 --image-root")
    image_root = resolve_path(config, data["image_root"])
    # 只索引文件名，不扫描全库像素；解码和建模板仅对抽中的文件执行。
    rows = scan_image_metadata(image_root, image_extensions=data.get("image_extensions"), validate_readable=False)
    manifest = sample_workload(rows, config.get("enrollment", {}), settings["workload"])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"memory_benchmark_{datetime.now():%Y%m%d_%H%M%S}_", dir=output))
    versions = {}
    for package in ("torch", "opencv-python", "opencv-python-headless", "numpy", "onnxruntime", "openvino", "psutil", "PyYAML"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    run = {"benchmark_config": str(settings_path) if settings_path else None,
           "image_root": str(image_root), "python": sys.version, "platform": platform.platform(),
           "processor": platform.processor(), "versions": versions, "settings": settings, "manifest": manifest,
           "rss_method": "psutil.Process.memory_info().rss，后台线程定期采样 + 阶段边界同步采样",
           "variants": {}}
    summaries: list[dict] = []
    details: dict[str, Any] = {}
    n = len(manifest["gallery"])
    print(f"报告目录：{run_dir}", flush=True)
    with (run_dir / "requests.jsonl").open("w", encoding="utf-8") as requests:
        for index, variant in enumerate(settings["variants"], 1):
            name = variant["id"]
            print(f"[{index}/{len(settings['variants'])}] {name}", flush=True)
            variant_config = _merge_config(config, variant.get("overrides", {}))
            # 推理出错必须标成失败，不允许半途换设备后仍归入原配置。
            variant_config = _merge_config(variant_config, {"model": {"fallback_to_cpu": False}})
            entry = {"config": variant_config}
            run["variants"][name] = entry
            details[name] = {}
            with tempfile.TemporaryDirectory(prefix="hardnet_bench_") as tmp:
                job_file = Path(tmp) / "job.json"
                prepare_error = ""
                try:
                    checkpoint = resolve_path(config, variant_config.get("model", {})["checkpoint"])
                    entry.update(checkpoint_path=str(checkpoint), checkpoint_sha256=sha256(checkpoint))
                    # 不改写匹配配置指向的既有 ONNX 文件；显式缓存改用本组临时路径。
                    if variant_config["model"].get("onnx_path"):
                        variant_config = _merge_config(variant_config, {"model": {"onnx_path": str(Path(tmp) / "model.onnx")}})
                        entry["config"] = variant_config
                    write_json(job_file, {"config": variant_config, "settings": settings,
                                          "manifest": manifest, "variant_id": name, "work_dir": tmp})
                    entry["prepared_runtime"] = launch(job_file, run_dir, f"{index}_prepare", "prepare")
                except (RuntimeError, OSError, KeyError, ValueError) as exc:
                    prepare_error = str(exc)
                for mode in benchmark["modes"]:
                    row = {"variant_id": name, "mode": mode, "unique_queries": len(manifest["queries"]), "gallery_templates": n}
                    try:
                        if prepare_error:
                            raise RuntimeError(prepare_error)
                        results = {}
                        for pass_name in ("time", "memory"):
                            result = launch(job_file, run_dir, f"{index}_{mode}_{pass_name}", "measure", mode, pass_name)
                            for record in result["records"]:
                                requests.write(json.dumps(record, ensure_ascii=False) + "\n")
                            requests.flush()
                            results[pass_name] = result
                        summary, detail = summarize_variant(mode, results["time"], results["memory"], n, settings)
                        row.update(summary)
                        details[name][mode] = detail
                    except (RuntimeError, OSError, ValueError) as exc:
                        row.update(status="error", error=str(exc))
                        print(f"  {mode}: {exc}", file=sys.stderr)
                    summaries.append(row)
    report(run_dir, summaries, details, run)
    return int(any(row["status"] == "error" for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())

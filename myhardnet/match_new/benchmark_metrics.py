"""随机 1:1 性能基准：阶段化 RSS 采样、计时统计及中文指标说明。"""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any


STAGES = {
    "startup": "导入匹配运行库、加载模型（纯匹配模式不加载模型）、注册模板和查询输入",
    "request_start": "完整识别请求的入口边界",
    "sift": "前端掩码读取（如启用）、图像预处理、SIFT 检测及关键点筛选",
    "patch": "局部 patch 裁剪、旋转采样和标准化",
    "hardnet": "HardNet 输入准备、推理及描述子二值化/打包",
    "assembly": "组装查询模板",
    "matching": "对指定身份匹配，包含候选、几何、纹理、融合及最终判定",
}

TIMING_FIELDS = {
    "request_ms": "请求墙钟总耗时，包含最终判定；不含原图解码、模型加载、注册建模和报告写入",
    "query_build_ms": "内存灰度图到查询模板完成的墙钟耗时，含启用的掩码读取；纯匹配时不适用",
    "frontend_mask_load_ms": "启用时读取前端掩码的时间，含少量前端元数据检查开销",
    "sift_keypoint_detection_ms": "图像预处理与 SIFT 关键点检测",
    "keypoint_filter_ms": "过滤及按响应值截断关键点",
    "patch_extract_ms": "patch 裁剪、旋转采样及标准化",
    "hardnet_inference_ms": "HardNet 调用总耗时，已包含下列推理子项和二值化",
    "hardnet_input_prepare_ms": "推理输入准备",
    "hardnet_batch_prepare_ms": "分批、按配置补齐及搬运输入",
    "hardnet_layout_conversion_ms": "输入布局或后端格式转换",
    "hardnet_cnn_ms": "CNN / 导出推理图前向；后端若融合了二值头，该头可包含在此项",
    "hardnet_hash_head_ms": "独立执行的模型哈希头前向",
    "hardnet_output_transfer_ms": "模型输出搬运和数组转换",
    "hardnet_binarization_ms": "启用的描述子二值化及位打包",
    "hardnet_inference_overhead_ms": "未拆入上述推理子项的开销",
    "template_assembly_ms": "组装查询模板",
    "matching_ms": "身份匹配和最终阈值判定的墙钟总耗时，已包含下列匹配子项",
    "registered_template_load_ms": "已常驻的注册模板缓存查找；不含离线建模或首次读盘",
    "descriptor_prepare_ms": "比对前准备描述子及检查契约",
    "candidate_generation_ms": "近邻搜索并生成候选（Hamming 或 L2）",
    "candidate_filter_ms": "匹配候选筛选、截断等处理",
    "ransac_ms": "RANSAC 仿射估计",
    "inlier_refinement_ms": "几何内点细化",
    "unique_inlier_dedup_ms": "内点一对一去重",
    "texture_similarity_ms": "仿射后重叠区域的纹理验证",
    "score_fusion_ms": "单模板几何及纹理评分相关开销，不含单列的纹理计算",
    "postprocess_ms": "单模板匹配诊断后处理",
    "identity_fusion_ms": "合并该身份的所有已比较模板分数",
    "identity_match_overhead_ms": "身份匹配内部未归类的额外开销",
}


class RssSampler:
    """按窗口记录进程 RSS。阶段边界也取样，仍可能错过瞬时峰值。"""

    def __init__(self, interval_ms: float, read_rss: Callable[[], int]) -> None:
        self.interval = interval_ms / 1000
        self.read_rss = read_rss
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample_loop, daemon=True)
        self.active = False
        self.error: Exception | None = None

    def __enter__(self) -> RssSampler:
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop.set()
        self.thread.join()

    def _sample_loop(self) -> None:
        try:
            while not self.stop.wait(self.interval):
                with self.lock:
                    if self.active:
                        self._sample_locked()
        except Exception as exc:
            self.error = exc

    def _sample_locked(self) -> None:
        if self.error is not None:
            raise RuntimeError("后台 RSS 采样失败") from self.error
        rss = self.read_rss()
        now = time.perf_counter()
        if self.last_sample is not None:
            self.max_gap_ms = max(self.max_gap_ms, (now - self.last_sample) * 1000)
        self.last_sample = now
        self.count += 1
        self.peaks[self.stage] = max(self.peaks.get(self.stage, 0), rss)
        if rss > self.peak:
            self.peak = rss
            self.peak_stage = self.stage

    @contextmanager
    def window(self, stage: str):
        result: dict[str, Any] = {}
        with self.lock:
            self.stage = self.peak_stage = stage
            self.peaks: dict[str, int] = {}
            self.peak = self.count = 0
            self.max_gap_ms = 0.0
            self.last_sample: float | None = None
            self._sample_locked()
            self.active = True
        try:
            yield result
        finally:
            with self.lock:
                self.active = False
                self._sample_locked()
                result.update(
                    peak_rss_bytes=self.peak,
                    peak_rss_stage=self.peak_stage,
                    stage_peak_rss_bytes=self.peaks,
                    rss_sample_count=self.count,
                    max_sample_gap_ms=self.max_gap_ms,
                )

    def mark(self, stage: str) -> None:
        with self.lock:
            # 边界仍归入刚结束的阶段，避免将上一阶段的尾部峰值错归到下一段。
            self._sample_locked()
            self.stage = stage


def summarize_ms(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {}

    def percentile(p: float) -> float:
        i = (len(ordered) - 1) * p
        lo, hi = math.floor(i), math.ceil(i)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)

    return {
        "mean": statistics.fmean(ordered),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "max": ordered[-1],
    }

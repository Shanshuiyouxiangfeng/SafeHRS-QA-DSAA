#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
utils/efficiency_monitor.py  ——  训练效率统计工具（低开销版）
=============================================================
用于论文实验记录，统计参数量、显存、训练速度和推理效率。

设计原则（避免拖慢训练）
─────────────────────────
* 参数量统计：仅在 Trainer 初始化完成时执行一次（on_init_end），不进入训练循环。
* 显存峰值：训练开始时 reset 一次（on_train_begin），训练结束时读取一次（on_train_end）。
* 训练速度：仅在 on_log（每 logging_steps）记录一次，不使用 on_step_begin，
            不在每个 step 调用 torch.cuda.synchronize()。
* CSV 写盘：先缓存在内存中，每 flush_every（默认 100）条 或 epoch/训练结束 时才写盘。
* 显存查询：on_log 内使用 torch.cuda.memory_allocated()（轻量系统调用），
            不调用 memory_summary()、nvidia-smi、subprocess、pynvml。
* 不在训练循环中调用 torch.cuda.empty_cache()。
* 只在 on_epoch_end 和 on_train_end 做一次 synchronize()（可选，每 epoch 一次开销可接受）。
* 推理效率：由 InferenceMonitor 独立控制，通过 --measure_inference_efficiency 开关。

公共接口
────────
    count_parameters(model)
    count_parameters_by_module(model)
    print_parameter_summary(summary)
    reset_peak_memory()
    get_gpu_memory_stats(device)
    save_memory_stats(path, note)
    EfficiencyTrainerCallback(output_dir, flush_every)
    InferenceMonitor(num_samples, max_new_tokens, output_path)
    save_json(data, path)
    append_csv(row, path)
"""

import os
import csv
import json
import time
import torch
from typing import Dict, List, Optional, Any

# ─────────────────────────────────────────────────────────────────────────────
# 0. 默认输出目录
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_OUTPUT_DIR = os.path.join('outputs', 'efficiency')


# ─────────────────────────────────────────────────────────────────────────────
# 1. 通用 IO 工具
# ─────────────────────────────────────────────────────────────────────────────

def save_json(data: dict, path: str) -> None:
    """将字典保存为 JSON 文件，自动创建父目录。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  💾 Saved → {path}")


def append_csv(row: dict, path: str) -> None:
    """
    向 CSV 文件追加一行数据。
    文件不存在则自动创建并写入表头。
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def _flush_rows_to_csv(rows: List[dict], path: str) -> None:
    """将多行批量追加到 CSV（比逐行调用 append_csv 更高效）。"""
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 2. 参数量统计（仅在训练开始前调用一次）
# ─────────────────────────────────────────────────────────────────────────────

def count_parameters(model: torch.nn.Module) -> Dict[str, Any]:
    """
    统计模型总参数量、可训练参数量、冻结参数量及可训练比例。
    单位：百万（M）。
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable
    return {
        "total_params_M":     round(total     / 1e6, 4),
        "trainable_params_M": round(trainable / 1e6, 4),
        "frozen_params_M":    round(frozen    / 1e6, 4),
        "trainable_ratio":    round(trainable / total, 6) if total > 0 else 0.0,
    }


def count_parameters_by_module(model: torch.nn.Module) -> Dict[str, Any]:
    """
    按直接子模块统计参数量，区分可训练（🔥）与冻结（🧊）。

    支持 ITFormer 项目的标准模块命名：
        llm_model / ts_encoder / qgte / ts_project / query_project /
        fusion_project / spa / domain_proto / proto_fusion / global_proto
    """
    summary = {}
    for name, module in model.named_children():
        n_total     = sum(p.numel() for p in module.parameters())
        n_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        n_frozen    = n_total - n_trainable
        if n_total == 0:
            continue
        summary[name] = {
            "total_M":     round(n_total     / 1e6, 4),
            "trainable_M": round(n_trainable / 1e6, 4),
            "frozen_M":    round(n_frozen    / 1e6, 4),
            "status": (
                "frozen"    if n_trainable == 0 else
                "trainable" if n_frozen    == 0 else
                "partial"
            ),
        }
    summary["_total"] = count_parameters(model)
    return summary


def print_parameter_summary(summary: Dict[str, Any]) -> None:
    """以对齐表格形式打印参数量统计，便于复制到论文。"""
    _ICON = {"frozen": "🧊", "trainable": "🔥", "partial": "⚡"}
    lines = [
        "",
        "=" * 72,
        "  📊  MODEL PARAMETER SUMMARY  (for paper efficiency table)",
        "=" * 72,
        f"  {'Module':<28}  {'Total(M)':>9}  {'Train(M)':>9}  {'Frozen(M)':>9}  Status",
        "-" * 72,
    ]
    for name, info in summary.items():
        if name == "_total":
            continue
        icon = _ICON.get(info["status"], "")
        lines.append(
            f"  {name:<28}  {info['total_M']:>9.4f}  "
            f"{info['trainable_M']:>9.4f}  "
            f"{info['frozen_M']:>9.4f}  "
            f"{icon} {info['status']}"
        )
    lines.append("-" * 72)
    t = summary.get("_total", {})
    lines.append(
        f"  {'TOTAL':<28}  {t.get('total_params_M', 0):>9.4f}  "
        f"{t.get('trainable_params_M', 0):>9.4f}  "
        f"{t.get('frozen_params_M', 0):>9.4f}"
    )
    lines.append(f"  Trainable Ratio : {t.get('trainable_ratio', 0) * 100:.2f}%")
    lines.append("=" * 72)
    lines.append("")
    print("\n".join(lines))


# ─────────────────────────────────────────────────────────────────────────────
# 3. GPU 显存统计（轻量系统调用，无副作用）
# ─────────────────────────────────────────────────────────────────────────────

def reset_peak_memory() -> None:
    """
    重置 CUDA 峰值显存统计。在训练开始前调用一次即可。
    无 CUDA 时安全跳过；不调用 empty_cache()（避免引入延迟）。
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_gpu_memory_stats(device=None) -> Dict[str, float]:
    """
    获取当前 GPU 显存统计，单位 GB。
    使用 torch.cuda.memory_allocated() 等内置轻量接口，
    不调用 memory_summary() / nvidia-smi / subprocess / pynvml。
    无 CUDA 时安全返回全零字典。
    """
    if not torch.cuda.is_available():
        return {
            "current_allocated_GB": 0.0,
            "current_reserved_GB":  0.0,
            "peak_allocated_GB":    0.0,
            "peak_reserved_GB":     0.0,
        }
    if device is None:
        device = torch.cuda.current_device()
    _gb = 1024 ** 3
    return {
        "current_allocated_GB": round(torch.cuda.memory_allocated(device)    / _gb, 4),
        "current_reserved_GB":  round(torch.cuda.memory_reserved(device)     / _gb, 4),
        "peak_allocated_GB":    round(torch.cuda.max_memory_allocated(device) / _gb, 4),
        "peak_reserved_GB":     round(torch.cuda.max_memory_reserved(device)  / _gb, 4),
    }


def save_memory_stats(path: Optional[str] = None, note: str = "") -> Dict[str, float]:
    """获取当前显存统计并保存为 JSON。"""
    if path is None:
        path = os.path.join(DEFAULT_OUTPUT_DIR, 'train_memory.json')
    stats = get_gpu_memory_stats()
    if note:
        stats["note"] = note
    save_json(stats, path)
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# 4. 训练速度统计 —— 低开销 HuggingFace TrainerCallback
# ─────────────────────────────────────────────────────────────────────────────

try:
    from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
    from transformers.training_args import TrainingArguments as _TrainingArguments

    class EfficiencyTrainerCallback(TrainerCallback):
        """
        低开销训练效率 Callback。

        设计要点（避免拖慢训练）
        ────────────────────────
        ✅ 参数量统计   → on_init_end  仅执行一次
        ✅ 显存峰值重置 → on_train_begin 仅重置一次
        ✅ 训练速度记录 → on_log（每 logging_steps），不使用 on_step_begin
        ✅ synchronize  → 仅在 on_epoch_end / on_train_end 各一次（每 epoch 一次）
        ✅ CSV 写盘     → 内存缓冲，每 flush_every 条或 epoch/训练结束时批量写盘
        ✅ 显存查询     → memory_allocated()，轻量系统调用
        ❌ 不在每 step 调用 synchronize()
        ❌ 不在每 step 写盘
        ❌ 不调用 empty_cache() / memory_summary()
        """

        def __init__(
            self,
            output_dir: str = DEFAULT_OUTPUT_DIR,
            flush_every: int = 100,
        ):
            self.output_dir   = output_dir
            self.speed_csv    = os.path.join(output_dir, 'train_speed.csv')
            self.memory_json  = os.path.join(output_dir, 'train_memory.json')
            self.param_json   = os.path.join(output_dir, 'param_stats.json')
            self.flush_every  = flush_every   # 每隔多少条 log 事件写一次盘

            self._last_log_time = None   # 上一次 on_log 的时间戳
            self._epoch_start   = None   # 当前 epoch 开始时间
            self._batch_size    = 1      # per_device_bs × grad_acc
            self._csv_buffer: List[dict] = []  # 内存中缓冲的 CSV 行
            self._log_count   = 0        # on_log 触发计数

        # ── 进程 rank 判断（仅 rank-0 执行统计，避免多进程重复开销）─────────
        @staticmethod
        def _is_main_process() -> bool:
            """True on rank 0 or when not running under torch.distributed."""
            try:
                import torch.distributed as _dist
                if _dist.is_available() and _dist.is_initialized():
                    return _dist.get_rank() == 0
            except Exception:
                pass
            return True

        # ── on_init_end：参数量统计（仅一次，仅 rank-0）─────────────────────
        def on_init_end(self, args: _TrainingArguments, state: TrainerState,
                        control: TrainerControl, model=None, **kwargs):
            if not self._is_main_process() or model is None:
                return
            self.save_parameter_stats(model)

        def save_parameter_stats(self, model: torch.nn.Module) -> None:
            """Save parameter statistics immediately; useful when callback is added after init."""
            if not self._is_main_process() or model is None:
                return
            try:
                summary = count_parameters_by_module(model)
                os.makedirs(self.output_dir, exist_ok=True)
                print_parameter_summary(summary)
                save_json(summary, self.param_json)
            except Exception as exc:
                print(f"⚠️  [EfficiencyMonitor] param stats error: {exc}")

        # ── on_train_begin：所有进程各自重置本 GPU 峰值显存，rank-0 启动计时 ──
        def on_train_begin(self, args: _TrainingArguments, state: TrainerState,
                           control: TrainerControl, **kwargs):
            # 每个 GPU 各自重置自己的 peak memory stats（无副作用，所有进程都执行）
            reset_peak_memory()
            if not self._is_main_process():
                return
            now = time.perf_counter()
            self._epoch_start   = now
            self._last_log_time = now
            self._batch_size    = (
                args.per_device_train_batch_size *
                max(args.gradient_accumulation_steps, 1)
            )
            print("⏱️  [EfficiencyMonitor] Peak memory reset. Training timer started.")

        # ── on_step_begin：已移除（不在每 step 调用 synchronize / 记录时间） ──

        # ── on_log：每 logging_steps 记录一次（主要统计入口，仅 rank-0）─────
        def on_log(self, args: _TrainingArguments, state: TrainerState,
                   control: TrainerControl, logs: dict = None, **kwargs):
            """
            每 logging_steps 触发一次，不调用 synchronize()，仅在 rank-0 执行。
            用当前时间与上次 on_log 时间的差值估算速度（wall-clock 间隔）。
            显存查询使用轻量接口 memory_allocated()，无阻塞副作用。
            """
            if not self._is_main_process() or logs is None:
                return

            now      = time.perf_counter()
            interval = now - (self._last_log_time or now)
            self._last_log_time = now

            logging_steps   = max(args.logging_steps or 1, 1)
            n_samples       = self._batch_size * logging_steps
            samples_per_sec = n_samples / interval if interval > 1e-6 else 0.0

            # 轻量显存查询（不调用 memory_summary / synchronize）
            mem = get_gpu_memory_stats()

            row = {
                "global_step":      state.global_step,
                "epoch":            round(state.epoch or 0.0, 4),
                "loss":             logs.get("loss", ""),
                "learning_rate":    logs.get("learning_rate", ""),
                "grad_norm":        logs.get("grad_norm", ""),
                "interval_s":       round(interval, 4),
                "samples_per_sec":  round(samples_per_sec, 2),
                "peak_alloc_GB":    mem["peak_allocated_GB"],
                "cur_alloc_GB":     mem["current_allocated_GB"],
            }
            self._csv_buffer.append(row)
            self._log_count += 1

            # 每 flush_every 条批量写盘（减少磁盘 I/O 次数）
            if self._log_count % self.flush_every == 0:
                self._flush_csv()

        # ── on_epoch_end：epoch 结束统计（仅 rank-0，每 epoch 一次）─────────
        def on_epoch_end(self, args: _TrainingArguments, state: TrainerState,
                         control: TrainerControl, **kwargs):
            if not self._is_main_process():
                return
            now        = time.perf_counter()
            epoch_time = now - (self._epoch_start or now)
            self._epoch_start = now

            # rank-0 在 epoch 结束做一次 synchronize（每 epoch 一次，可接受）
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            mem = get_gpu_memory_stats()

            print(
                f"⏱️  [EfficiencyMonitor] "
                f"Epoch {int(state.epoch or 0)} done | "
                f"time = {epoch_time:.1f}s | "
                f"peak_alloc = {mem['peak_allocated_GB']:.3f} GB | "
                f"peak_reserved = {mem['peak_reserved_GB']:.3f} GB"
            )
            # epoch 结束时刷新缓冲
            self._flush_csv()

        # ── on_train_end：训练结束，保存最终显存统计（仅 rank-0）────────────
        def on_train_end(self, args: _TrainingArguments, state: TrainerState,
                         control: TrainerControl, **kwargs):
            if not self._is_main_process():
                return
            # 最终刷新剩余 CSV 行
            self._flush_csv()

            # 训练结束时一次 synchronize
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            mem = get_gpu_memory_stats()
            mem["note"] = "recorded at on_train_end"
            os.makedirs(self.output_dir, exist_ok=True)
            save_json(mem, self.memory_json)
            print(
                f"\n📊 [EfficiencyMonitor] Final GPU Memory:\n"
                f"   peak_allocated  = {mem['peak_allocated_GB']:.4f} GB\n"
                f"   peak_reserved   = {mem['peak_reserved_GB']:.4f} GB\n"
                f"   current_alloc   = {mem['current_allocated_GB']:.4f} GB\n"
                f"   💾 {self.memory_json}\n"
                f"   💾 {self.speed_csv}"
            )

        # ── 内部：批量写 CSV ─────────────────────────────────────────────────
        def _flush_csv(self) -> None:
            """将缓冲行批量写入 CSV，清空缓冲。"""
            if not self._csv_buffer:
                return
            try:
                _flush_rows_to_csv(self._csv_buffer, self.speed_csv)
                self._csv_buffer.clear()
            except Exception as exc:
                print(f"⚠️  [EfficiencyMonitor] CSV flush error: {exc}")

except ImportError:
    # transformers 不可用时提供空实现，避免导入报错
    class EfficiencyTrainerCallback:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            pass


# ─────────────────────────────────────────────────────────────────────────────
# 5. 推理效率统计 —— 上下文管理器（独立，默认不启用）
# ─────────────────────────────────────────────────────────────────────────────

class InferenceMonitor:
    """
    推理效率监控上下文管理器。

    通过 inference.py 的 --measure_inference_efficiency 参数控制是否启用，
    默认关闭，不影响正常评估流程和原有评价指标。

    用法示例
    ────────
        monitor = InferenceMonitor(num_samples=N, max_new_tokens=128)
        with monitor:
            for batch in dataloader:
                model.generate(...)
        monitor.save()

    统计指标
    ────────
        num_samples               总样本数
        max_new_tokens            生成长度配置
        total_inference_time_s    总推理耗时（秒）
        avg_latency_per_sample_s  平均每样本延迟（秒）
        throughput_samples_per_s  吞吐量（samples/s）
        peak_allocated_GB         推理阶段峰值显存（已分配）
        peak_reserved_GB          推理阶段峰值显存（已预留）
    """

    def __init__(
        self,
        num_samples: int = 0,
        max_new_tokens: int = 0,
        output_path: Optional[str] = None,
    ):
        self.num_samples    = num_samples
        self.max_new_tokens = max_new_tokens
        self.output_path    = output_path or os.path.join(
            DEFAULT_OUTPUT_DIR, 'inference_stats.json'
        )
        self._start_time = None
        self._end_time   = None

    def __enter__(self):
        # 推理前重置峰值显存，同步 CUDA，记录起始时间
        reset_peak_memory()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 推理完成后同步 CUDA，记录结束时间
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._end_time = time.perf_counter()
        return False  # 不吞异常

    def get_stats(self) -> Dict[str, Any]:
        t_start = self._start_time or 0.0
        t_end   = self._end_time   or time.perf_counter()
        elapsed = max(t_end - t_start, 1e-9)
        n       = max(self.num_samples, 1)
        mem     = get_gpu_memory_stats()
        return {
            "num_samples":                self.num_samples,
            "max_new_tokens":             self.max_new_tokens,
            "total_inference_time_s":     round(elapsed, 4),
            "avg_latency_per_sample_s":   round(elapsed / n, 6),
            "throughput_samples_per_s":   round(n / elapsed, 4),
            "peak_allocated_GB":          mem["peak_allocated_GB"],
            "peak_reserved_GB":           mem["peak_reserved_GB"],
        }

    def save(self, path: Optional[str] = None) -> Dict[str, Any]:
        path  = path or self.output_path
        stats = self.get_stats()
        print("\n" + "=" * 56)
        print("  📊  INFERENCE EFFICIENCY STATS")
        print("=" * 56)
        for k, v in stats.items():
            print(f"  {k:<36} {v}")
        print("=" * 56)
        save_json(stats, path)
        return stats

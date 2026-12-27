#!/usr/bin/env python3
"""
merge_all.py — 合并四个月问答对数据集，并切分 train/test
=====================================================================
功能：
  1. 统计每个月的窗口数量（从窗口 CSV 目录），计算全局 H5 索引偏移量
  2. 合并四个月的 JSONL 文件，将 source_window_id 重写为全局 H5 下标
  3. 按 source_window_id 窗口级别切分 train / val / test，避免同一时序窗口泄露

用法（在服务器的 dataset/hydrogendatasets/ 目录下执行）：
  cd dataset/hydrogendatasets
  python merge_all.py

输出：
  llm_dataset/merged_qa_dataset_train.jsonl
  llm_dataset/merged_qa_dataset_val.jsonl
  llm_dataset/merged_qa_dataset_test.jsonl
"""

import os
import glob
import json
import random

# =============================================
# 👇 用户配置区（仅此处需要修改）
# =============================================

BASE_DIR = "dataset/hydrogendatasets"

# 月份列表（必须与 merge_windows_to_h5.py 里 WINDOW_DIRS 的顺序完全一致！）
MONTHS = ["200001", "200002", "200003", "200004"]

# 每个月对应的窗口 CSV 目录（用来统计实际窗口数量，确保偏移量准确）
WINDOW_DIRS = {
    "200001": f"{BASE_DIR}/processed_data200001/windows_csv_integrated_200001",
    "200002": f"{BASE_DIR}/processed_data200002/windows_csv_integrated_200002",
    "200003": f"{BASE_DIR}/processed_data200003/windows_csv_integrated_200003",
    "200004": f"{BASE_DIR}/processed_data200004/windows_csv_integrated_200004",
}

# 每个月对应的 JSONL 文件（evolved 质量提升版，如无则用 llm_qa 原始版）
JSONL_FILES = {
    "200001": f"{BASE_DIR}/llm_dataset/evolved_safehrs_dataset_200001.jsonl",
    "200002": f"{BASE_DIR}/llm_dataset/evolved_safehrs_dataset_200002.jsonl",
    "200003": f"{BASE_DIR}/llm_dataset/evolved_safehrs_dataset_200003.jsonl",
    "200004": f"{BASE_DIR}/llm_dataset/evolved_safehrs_dataset_200004.jsonl",
}

# 输出文件
OUTPUT_DIR = f"{BASE_DIR}/llm_dataset"
OUTPUT_TRAIN = f"{OUTPUT_DIR}/merged_qa_dataset_train.jsonl"
OUTPUT_VAL   = f"{OUTPUT_DIR}/merged_qa_dataset_val.jsonl"
OUTPUT_TEST  = f"{OUTPUT_DIR}/merged_qa_dataset_test.jsonl"
OUTPUT_ALL   = f"{OUTPUT_DIR}/merged_qa_dataset_all.jsonl"  # 可选：完整合并版

# Split ratios for paper experiments.
# Common choices are 80/10/10 for medium/small datasets, or 70/15/15 when
# validation stability is more important. Keep test untouched until final eval.
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# 随机种子（保证可复现）
RANDOM_SEED = 42

# =============================================
# 内部逻辑（无需修改）
# =============================================

def count_windows(window_dir: str) -> int:
    """统计某月窗口 CSV 文件数量，作为该月的窗口总数"""
    if not os.path.exists(window_dir):
        print(f"  ⚠️  目录不存在: {window_dir}")
        return 0
    csv_files = glob.glob(os.path.join(window_dir, "*.csv"))
    return len(csv_files)


def load_jsonl(path: str) -> list:
    """读取 JSONL 文件，返回记录列表"""
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    random.seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  🔗 ITFormer 问答对数据集合并工具")
    print("=" * 60)

    # ── Step 1：统计每个月的窗口数量，计算全局偏移量 ──────────────
    print("\n📊 Step 1：统计各月窗口数量...")
    window_counts = {}
    for month in MONTHS:
        n = count_windows(WINDOW_DIRS[month])
        window_counts[month] = n
        print(f"  {month}: {n} 个窗口")

    # 计算各月的全局偏移量
    # 月份 M 的偏移量 = 前面所有月份的窗口数之和
    # 全局 source_window_id = 原始 source_window_id + offset
    offsets = {}
    cumulative = 0
    for month in MONTHS:
        offsets[month] = cumulative
        cumulative += window_counts[month]
    total_windows = cumulative

    print(f"\n  全局窗口总数: {total_windows}")
    print(f"\n  各月全局偏移量:")
    for month in MONTHS:
        print(f"  {month}: offset={offsets[month]}  "
              f"（窗口 H5 下标 {offsets[month]+1} ~ {offsets[month]+window_counts[month]}）")

    # ── Step 2：读取并合并 JSONL，重写 source_window_id ──────────
    print("\n📂 Step 2：合并 JSONL 文件...")
    all_records = []
    global_id = 1  # 全局 QA 记录 ID（从1开始递增）

    for month in MONTHS:
        jsonl_path = JSONL_FILES[month]
        if not os.path.exists(jsonl_path):
            print(f"  ⚠️  文件不存在，跳过: {jsonl_path}")
            continue

        records = load_jsonl(jsonl_path)
        offset = offsets[month]
        count = 0

        for rec in records:
            # 原始 source_window_id（月内编号，字符串形式）
            orig_wid = rec.get("source_window_id", rec.get("id", "1"))
            try:
                orig_wid_int = int(orig_wid)
            except (ValueError, TypeError):
                # 已经是 "200001_5" 格式，跳过重复处理
                orig_wid_int = int(str(orig_wid).split("_")[-1])

            # 全局 H5 下标 = 月内编号 + 该月偏移量
            global_wid = orig_wid_int + offset

            new_rec = {
                "id":               str(global_id),          # 全局 QA 序号
                "source_window_id": str(global_wid),          # 全局 H5 下标（直接用于 h5['seq_data'][id-1]）
                "name":             f"{month}_{orig_wid_int}.csv",  # 保留来源月份信息（仅可读）
                "conversations":    rec["conversations"],     # 完全不变
            }
            all_records.append(new_rec)
            global_id += 1
            count += 1

        print(f"  {month}: 读取 {count} 条 QA 记录，偏移量 {offset}")

    print(f"\n  合并后总 QA 记录数: {len(all_records)}")

    # ── Step 3：按窗口级别切分 train/val/test（防止数据泄露）──────────
    # Rule:
    #   1) Group records by source_window_id first.
    #   2) Split window IDs, not individual QA records.
    #   3) Use chronological order by global window id: earlier windows for
    #      train, middle windows for val, latest windows for test.
    # This keeps all QA records from the same time-series window in one split.
    print(
        f"\n✂️  Step 3：按窗口级别 "
        f"{TRAIN_RATIO:.0%}/{VAL_RATIO:.0%}/{TEST_RATIO:.0%} "
        f"切分 train/val/test（防数据泄露）..."
    )

    ratio_sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError(
            f"TRAIN_RATIO + VAL_RATIO + TEST_RATIO must be 1.0, got {ratio_sum}"
        )

    from collections import defaultdict
    window_groups = defaultdict(list)
    for rec in all_records:
        window_groups[rec["source_window_id"]].append(rec)

    all_window_ids = sorted(window_groups.keys(), key=lambda x: int(x))
    total_window_count = len(all_window_ids)
    train_end = int(total_window_count * TRAIN_RATIO)
    val_end = int(total_window_count * (TRAIN_RATIO + VAL_RATIO))

    train_window_ids = all_window_ids[:train_end]
    val_window_ids = all_window_ids[train_end:val_end]
    test_window_ids = all_window_ids[val_end:]

    def collect_records(window_ids):
        return [rec for wid in window_ids for rec in window_groups[wid]]

    train_records = collect_records(train_window_ids)
    val_records = collect_records(val_window_ids)
    test_records = collect_records(test_window_ids)

    # Shuffle records inside each split only. Split membership stays fixed.
    random.shuffle(train_records)
    random.shuffle(val_records)
    random.shuffle(test_records)

    total_count = len(all_records)
    train_count = len(train_records)
    val_count = len(val_records)
    test_count = len(test_records)

    print(
        f"\n拆分比例: {TRAIN_RATIO:.1%} (train) / "
        f"{VAL_RATIO:.1%} (val) / {TEST_RATIO:.1%} (test)"
    )
    print(f"训练集窗口数: {len(train_window_ids)}  QA 条数: {train_count} ({train_count/total_count*100:.1f}%)")
    print(f"验证集窗口数: {len(val_window_ids)}  QA 条数: {val_count} ({val_count/total_count*100:.1f}%)")
    print(f"测试集窗口数: {len(test_window_ids)}  QA 条数: {test_count} ({test_count/total_count*100:.1f}%)")
    print("  ✅ 同一 source_window_id 的所有记录只会出现在一个集合中")

    # ── Step 4：写出文件 ──────────────────────────────────────────
    print(f"\n💾 Step 4：写出文件...")

    with open(OUTPUT_TRAIN, 'w', encoding='utf-8') as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  ✅ 训练集 → {OUTPUT_TRAIN}")

    with open(OUTPUT_VAL, 'w', encoding='utf-8') as f:
        for rec in val_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  ✅ 验证集 → {OUTPUT_VAL}")

    with open(OUTPUT_TEST, 'w', encoding='utf-8') as f:
        for rec in test_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  ✅ 测试集 → {OUTPUT_TEST}")

    with open(OUTPUT_ALL, 'w', encoding='utf-8') as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  ✅ 完整集 → {OUTPUT_ALL}")

    # ── 汇总 ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  📊 合并完成汇总")
    print("=" * 60)
    print(f"  全局窗口总数: {total_windows}")
    print(f"  全局 QA 总数: {len(all_records)}")
    print(f"  训练集:       {train_count} 条  → {OUTPUT_TRAIN}")
    print(f"  验证集:       {val_count} 条  → {OUTPUT_VAL}")
    print(f"  测试集:       {test_count} 条  → {OUTPUT_TEST}")
    print()
    print("  📌 请在 train_sft.py 中使用以下路径:")
    print(f'  ts_past_train = "dataset/hydrogendatasets/hydrogen_ts.h5"')
    print(f'  qa_past_train = "dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_train.jsonl"')
    print(f'  qa_path_val   = "dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_val.jsonl"')
    print(f'  ts_path_test  = "dataset/hydrogendatasets/hydrogen_ts.h5"')
    print(f'  qa_path_test  = "dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_test.jsonl"')
    print("=" * 60)


if __name__ == "__main__":
    main()

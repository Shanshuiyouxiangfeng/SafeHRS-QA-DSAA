#!/usr/bin/env python3
"""
run_pipeline.py — 氢能站问答对数据集生成总控脚本
=====================================================
用法示例：
  # 运行指定月份（完整四步）
  python run_pipeline.py --months 200002 200003 200004

  # 只运行某几步（例如跳过步骤1、2，只跑3、4）
  python run_pipeline.py --months 200002 --steps 3 4

  # 使用配置文件中的默认月份列表
  python run_pipeline.py --all

  # 跳过已存在输出文件的步骤（断点续跑）
  python run_pipeline.py --all --skip-exists
"""

import os
import sys
import subprocess
import argparse
import time
from datetime import datetime

# =============================================
# 👇 用户配置区（仅此处需要修改）
# =============================================

# 要处理的月份列表（--all 时使用此列表）
DEFAULT_MONTHS = ["200002", "200003", "200004"]

# 项目基础路径（服务器上的实际路径）
BASE_DIR = "dataset/hydrogendatasets"

# Python 解释器路径（conda 环境）
PYTHON = "python"

# 各脚本相对路径（相对 BASE_DIR）
SCRIPT_WINDOW_CUT      = f"{BASE_DIR}/windowCut.py"
SCRIPT_CORR_MATRIX     = f"{BASE_DIR}/correlation_matrix.py"
SCRIPT_LLM_QA          = f"{BASE_DIR}/align/llm_qa.py"
SCRIPT_EVOLVE          = f"{BASE_DIR}/align/evolve_safehrs.py"

# 是否在步骤失败时继续处理下一个月份（False = 遇错即停）
CONTINUE_ON_ERROR = True

# =============================================
# 内部逻辑（无需修改）
# =============================================

STEP_NAMES = {
    1: "Step 1 · 窗口切割 & 特征提取  (windowCut.py)",
    2: "Step 2 · 相关系数矩阵         (correlation_matrix.py)",
    3: "Step 3 · LLM 问答对生成       (llm_qa.py)",
    4: "Step 4 · 数据集质量提升       (evolve_safehrs.py)",
}


def get_output_file(step: int, month: str) -> str:
    """返回每个步骤的预期输出文件路径，用于 --skip-exists 判断"""
    if step == 1:
        return f"{BASE_DIR}/processed_data{month}/master_index_physics_verified.csv"
    elif step == 2:
        return f"{BASE_DIR}/processed_data{month}/corr_dict.pkl"
    elif step == 3:
        return f"{BASE_DIR}/llm_dataset/hydrogen_qa_dataset_{month}.jsonl"
    elif step == 4:
        return f"{BASE_DIR}/llm_dataset/evolved_safehrs_dataset_{month}.jsonl"
    return ""


def run_step(step: int, month: str, skip_exists: bool) -> bool:
    """
    运行单个步骤。
    返回 True 表示成功（或跳过），False 表示失败。
    """
    output_file = get_output_file(step, month)

    # 断点续跑：输出已存在则跳过
    if skip_exists and output_file and os.path.exists(output_file):
        print(f"  ⏭️  [跳过] 输出文件已存在: {output_file}")
        return True

    # 构造命令
    if step == 1:
        cmd = [PYTHON, SCRIPT_WINDOW_CUT, "--month", month]
    elif step == 2:
        cmd = [PYTHON, SCRIPT_CORR_MATRIX, "--month", month]
    elif step == 3:
        cmd = [PYTHON, SCRIPT_LLM_QA, "--month", month]
    elif step == 4:
        cmd = [PYTHON, SCRIPT_EVOLVE, "--month", month]
    else:
        print(f"  ❌ 未知步骤编号: {step}")
        return False

    print(f"  ▶  命令: {' '.join(cmd)}")
    t0 = time.time()

    try:
        result = subprocess.run(
            cmd,
            check=True,          # 非零退出码抛出异常
            text=True,
            stdout=sys.stdout,   # 实时输出到控制台
            stderr=sys.stderr,
        )
        elapsed = time.time() - t0
        print(f"  ✅ 完成，耗时 {elapsed:.1f}s")
        return True

    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"  ❌ 失败（退出码 {e.returncode}），耗时 {elapsed:.1f}s")
        return False

    except FileNotFoundError:
        print(f"  ❌ 脚本未找到，请检查路径: {cmd[1]}")
        return False


def run_pipeline(months: list, steps: list, skip_exists: bool):
    """主流程：按月份顺序依次执行各步骤"""
    total_start = time.time()
    summary = []  # [(month, step, status)]

    print("\n" + "=" * 60)
    print(f"  🚀 ITFormer 数据集生成 Pipeline 启动")
    print(f"  📅 月份: {', '.join(months)}")
    print(f"  📋 步骤: {steps}")
    print(f"  ⏭️  跳过已有输出: {skip_exists}")
    print(f"  🕐 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60 + "\n")

    for month in months:
        print(f"\n{'─' * 50}")
        print(f"📅 处理月份: {month}")
        print(f"{'─' * 50}")

        month_ok = True
        for step in steps:
            print(f"\n{STEP_NAMES[step]}")
            success = run_step(step, month, skip_exists)
            summary.append((month, step, "✅ 成功" if success else "❌ 失败"))

            if not success:
                month_ok = False
                if not CONTINUE_ON_ERROR:
                    print(f"\n⛔ 月份 {month} 步骤 {step} 失败，已停止（CONTINUE_ON_ERROR=False）")
                    break
                else:
                    print(f"\n⚠️  月份 {month} 步骤 {step} 失败，继续下一步骤...")

        if not month_ok and not CONTINUE_ON_ERROR:
            print("\n⛔ Pipeline 中止")
            break

    # 汇总报告
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print("  📊 Pipeline 执行汇总")
    print("=" * 60)
    print(f"  {'月份':<10} {'步骤':<6} {'状态'}")
    print(f"  {'-'*10} {'-'*6} {'-'*10}")
    for month, step, status in summary:
        print(f"  {month:<10} Step {step:<3} {status}")
    print(f"\n  ⏱️  总耗时: {total_elapsed/60:.1f} 分钟")
    print(f"  🕐 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="ITFormer 氢能站问答对数据集生成 Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run_pipeline.py --all
  python run_pipeline.py --months 200002 200003
  python run_pipeline.py --months 200002 --steps 3 4
  python run_pipeline.py --all --skip-exists
        """,
    )
    parser.add_argument(
        "--months", nargs="+", metavar="YYYYMM",
        help="指定月份，如 200002 200003 200004"
    )
    parser.add_argument(
        "--all", action="store_true",
        help=f"处理配置中的所有月份: {DEFAULT_MONTHS}"
    )
    parser.add_argument(
        "--steps", nargs="+", type=int, choices=[1, 2, 3, 4],
        default=[1, 2, 3, 4], metavar="N",
        help="指定执行的步骤，如 --steps 3 4（默认全部）"
    )
    parser.add_argument(
        "--skip-exists", action="store_true",
        help="若输出文件已存在则跳过该步骤（断点续跑）"
    )

    args = parser.parse_args()

    # 确定月份列表
    if args.all:
        months = DEFAULT_MONTHS
    elif args.months:
        months = args.months
    else:
        parser.print_help()
        print("\n❌ 请指定 --months 或 --all")
        sys.exit(1)

    # 验证步骤
    steps = sorted(set(args.steps))

    run_pipeline(months=months, steps=steps, skip_exists=args.skip_exists)


if __name__ == "__main__":
    main()

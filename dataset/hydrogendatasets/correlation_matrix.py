import pandas as pd
import numpy as np
import os
import glob
from tqdm import tqdm
import pickle

# ==========================================
# 1. 配置
# ==========================================
DATA_DIR = "dataset/hydrogendatasets/processed_data200001/windows_csv_integrated_200001"  # 存放 1.csv, 2.csv, ... 的目录
OUTPUT_DICT = "dataset/hydrogendatasets/processed_data200001/corr_dict.pkl"
OUTPUT_PARQUET = "dataset/hydrogendatasets/processed_data200001/corr_matrix_flat.parquet"

# 中英文映射（22个有效传感器，排除 run_hours）
COLUMN_MAP = {
    'vib': '压缩缸振动',
    'gas': '可燃气体浓度',
    'flame': '火焰探测',
    'p_air_inst': '仪表风压力',
    'p_oil_inj': '注油压力',
    'p_in': '进气压力',
    'p1': '一级排气压力',
    'p2': '二级排气压力',
    't_in_pre': '进气冷前温度',
    't_in_post': '进气冷后温度',
    't1_in': '一级排气冷前温度',
    't1_out': '一级排气冷后温度',
    't2_in': '二级排气冷前温度',
    't2_out': '二级排气冷后温度',
    't_water_in': '冷却水进水温度',
    't_oil': '液压油温度',
    't_heater': '电加热器温度',
    'p_N2': '氮气系统压力',
    'p_air_sys': '仪表风系统压力',
    'tank_high': '高压压力',
    'tank_mid': '中压压力',
    'tank_low': '低压压力'
}

# 有效传感器英文名列表（顺序固定，用于矩阵索引）
SENSORS = list(COLUMN_MAP.keys())  # 共22个

# ==========================================
# 2. 批量处理
# ==========================================
def compute_all_correlations():
    # 获取所有窗口文件（按文件名数字排序）
    file_pattern = os.path.join(DATA_DIR, "*.csv")
    all_files = glob.glob(file_pattern)
    # 提取数字ID并排序
    file_dict = {}
    for f in all_files:
        base = os.path.basename(f)
        try:
            wid = int(base.split('.')[0])
            file_dict[wid] = f
        except:
            continue
    sorted_ids = sorted(file_dict.keys())
    print(f"找到 {len(sorted_ids)} 个窗口文件 (ID 范围: {min(sorted_ids)} - {max(sorted_ids)})")

    corr_dict_by_window = {}   # {window_id: {(s1,s2): corr}}
    flat_rows = []             # 用于 parquet

    for wid in tqdm(sorted_ids, desc="计算相关系数"):
        file_path = file_dict[wid]
        try:
            # 读取原始窗口数据（128行 × 多列）
            df_raw = pd.read_csv(file_path)

            # 重命名列：中文 -> 英文
            # 建立反向映射：中文列名 -> 英文名
            reverse_map = {v: k for k, v in COLUMN_MAP.items()}
            # 只保留存在于映射中的列
            available_cols = [c for c in df_raw.columns if c in reverse_map]
            if len(available_cols) != len(SENSORS):
                missing = set(COLUMN_MAP.values()) - set(available_cols)
                print(f"警告: 窗口 {wid} 缺少传感器列: {missing}，跳过")
                continue

            # 重命名并选择22个传感器
            df_selected = df_raw[available_cols].rename(columns=reverse_map)
            # 确保列顺序与 SENSORS 一致
            df_selected = df_selected[SENSORS]

            # 计算相关系数矩阵（Pearson）
            corr_mat = df_selected.corr()

            # 构建字典（只存上三角）
            win_dict = {}
            for i, s1 in enumerate(SENSORS):
                for j in range(i+1, len(SENSORS)):
                    s2 = SENSORS[j]
                    r = corr_mat.loc[s1, s2]
                    if not pd.isna(r):
                        r = round(r, 4)
                    win_dict[(s1, s2)] = r

            corr_dict_by_window[wid] = win_dict

            # 构建扁平化行
            flat_row = {"window_id": wid}
            for i, s1 in enumerate(SENSORS):
                for j in range(i+1, len(SENSORS)):
                    s2 = SENSORS[j]
                    flat_row[f"corr_{s1}_{s2}"] = win_dict.get((s1, s2), np.nan)
            flat_rows.append(flat_row)

        except Exception as e:
            print(f"处理窗口 {wid} 时出错: {e}")
            continue

    # 保存结果
    if corr_dict_by_window:
        with open(OUTPUT_DICT, 'wb') as f:
            pickle.dump(corr_dict_by_window, f)
        print(f"保存字典至: {OUTPUT_DICT} (共 {len(corr_dict_by_window)} 个窗口)")

    if flat_rows:
        df_flat = pd.DataFrame(flat_rows)
        df_flat.to_parquet(OUTPUT_PARQUET, compression='snappy', index=False)
        print(f"保存扁平化矩阵至: {OUTPUT_PARQUET} (形状 {df_flat.shape})")
    else:
        print("未生成任何相关系数数据。")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='计算各窗口传感器相关系数矩阵')
    parser.add_argument('--month', type=str, default='200001',
                        help='处理月份，如 200001、200002，默认 200001')
    args = parser.parse_args()

    BASE = "dataset/hydrogendatasets"
    DATA_DIR      = f"{BASE}/processed_data{args.month}/windows_csv_integrated_{args.month}"
    OUTPUT_DICT   = f"{BASE}/processed_data{args.month}/corr_dict.pkl"
    OUTPUT_PARQUET = f"{BASE}/processed_data{args.month}/corr_matrix_flat.parquet"

    compute_all_correlations()

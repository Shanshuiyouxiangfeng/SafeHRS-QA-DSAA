import pandas as pd
import numpy as np
import os
import json
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import shutil

class HydrogenDataManager:
    def __init__(self, file_path, seq_len=128, stride=64, output_dir='dataset/hydrogendatasets/processed_data200004'):
        self.file_path = file_path
        self.seq_len = seq_len
        self.stride = stride
        self.output_dir = output_dir
        # 自动从 output_dir 中提取月份，使 windows_dir 与月份保持一致
        import re as _re
        _month_match = _re.search(r'processed_data(\d+)', output_dir)
        _month_sfx = _month_match.group(1) if _month_match else '200004'
        self.windows_dir = os.path.join(output_dir, f"windows_csv_integrated_{_month_sfx}")

        # 定义关键列名映射 (Short Name -> Raw Column Name)
        with open("private/station.json", encoding="utf-8") as stream:
            site = json.load(stream)
        self.col_map = site["column_map"]
        self.safety_limits = site["safety_limits"]
        self.margins = site["margins"]

    def load_and_preprocess(self):
        print(f"正在读取文件: {self.file_path} ...")

        # 1. 获取文件后缀名 (转为小写)
        ext = os.path.splitext(self.file_path)[-1].lower()

        try:
            # === 分情况读取 ===

            # 情况 A: 标准 Excel 2007+ 文件 (.xlsx)
            if ext == '.xlsx':
                print("📄 检测到 .xlsx 格式，使用 openpyxl 引擎读取...")
                self.data_df = pd.read_excel(self.file_path, engine='openpyxl')

            # 情况 B: 标准 CSV 文件 (.csv)
            elif ext == '.csv':
                print("📄 检测到 .csv 格式，尝试文本读取...")
                try:
                    # 优先尝试 UTF-8-SIG (兼容带BOM的格式)
                    self.data_df = pd.read_csv(self.file_path, encoding='utf-8-sig')
                except UnicodeDecodeError:
                    print("⚠️ utf-8-sig 读取失败，尝试 GBK 编码...")
                    # 很多工业软件导出的 CSV 是 GBK 编码
                    self.data_df = pd.read_csv(self.file_path, encoding='gbk')

            # 情况 C: 老式 Excel 或 “伪装”的文本 (.xls)
            elif ext == '.xls':
                print("📄 检测到 .xls 格式，尝试智能识别...")
                try:
                    # 先尝试当做真正的二进制 xls 读取
                    self.data_df = pd.read_excel(self.file_path, engine='xlrd')
                except Exception:
                    print("⚠️ 标准 xls 读取失败，尝试作为制表符分隔的文本读取...")
                    # 失败了说明可能是“挂羊头卖狗肉”的文本文件
                    try:
                        self.data_df = pd.read_csv(self.file_path, sep='\t', encoding='gbk')
                    except:
                        # 最后的尝试
                        self.data_df = pd.read_csv(self.file_path, sep=None, engine='python')

            else:
                raise ValueError(f"不支持的文件格式: {ext}")

            # === 数据清洗与筛选 (保持不变) ===

            # 1. 修复缺失值 (ffill)
            self.data_df = self.data_df.ffill().fillna(0)

            # 2. 筛选存在的列
            available_cols = [c for c in self.feature_cols if c in self.data_df.columns]

            if not available_cols:
                print("⚠️ 警告：预定义的列名均未匹配，将使用文件中的所有数值列...")
                self.data_df = self.data_df.select_dtypes(include=[np.number])
            else:
                self.data_df = self.data_df[available_cols]
                if len(available_cols) < len(self.feature_cols):
                    print(f"ℹ️ 提示: 本次加载使用了 {len(available_cols)} 个特征列")

            print(f"✅ 数据加载成功！形状: {self.data_df.shape}")

        except Exception as e:
            print(f"❌ 严重错误: 无法读取文件。原因: {e}")
            raise e

    def _calc_linearity(self, series):
        """辅助函数：计算序列的线性度 (R^2) - 用于回答问题2：持续性验证"""
        y = series.values.reshape(-1, 1)
        X = np.arange(len(y)).reshape(-1, 1)
        reg = LinearRegression().fit(X, y)
        return reg.score(X, y) # 返回 R^2, 越接近1说明上升越持续/线性



    def slice_windows(self):
        """精简版：切割窗口并提取 7 类全局特征及特定物理耦合特征"""
        # 1. 环境清理：只清理并创建一次
        if os.path.exists(self.windows_dir):
            shutil.rmtree(self.windows_dir)
        os.makedirs(self.windows_dir)

        total_len = len(self.data_df)
        self.metadata = []
        window_id = 0

        # 确定储氢瓶压力主列名
        col_tank = self.col_map['tank_high'] if self.col_map['tank_high'] in self.data_df.columns else self.col_map.get('tank_mid')

        # 预准备回归用的 X (假设 seq_len 固定，提升计算效率)
        X_reg = np.arange(self.seq_len).reshape(-1, 1)

        print("开始切分窗口并提取专家级物理特征...")

        for i in range(0, total_len - self.seq_len + 1, self.stride):
            # 截取窗口
            window_df = self.data_df.iloc[i : i + self.seq_len].copy()

            file_id = window_id + 1
            save_path = os.path.join(self.windows_dir, f"{file_id}.csv")
            window_df.to_csv(save_path, index=False)

            stats = {
                'window_id': file_id,
                'path': save_path,
                'start_idx': i
            }

            # --- A. 自动全变量扫描 (7类核心特征) ---
            for key, col_name in self.col_map.items():
                if col_name in window_df.columns:
                    col_data = window_df[col_name].values
                    n = len(col_data)

                    # 基础统计: max, min, mean
                    v_max = col_data.max()
                    v_mean = col_data.mean()
                    v_std = col_data.std()

                    stats[f"{key}_max"] = v_max
                    stats[f"{key}_min"] = col_data.min()
                    stats[f"{key}_mean"] = v_mean

                    # 1. 趋势: 线性回归斜率 (比首尾差更鲁棒)
                    lr = LinearRegression().fit(X_reg, col_data.reshape(-1, 1))
                    stats[f"{key}_slope"] = float(lr.coef_[0][0])

                    # 2. Change: step_magnitude (前后半段均值差)
                    split = n // 2
                    stats[f"{key}_step_magnitude"] = col_data[split:].mean() - col_data[:split].mean()

                    # 3. Change: spike_index (Z-score 最大值)
                    stats[f"{key}_spike_index"] = float((v_max - v_mean) / v_std) if v_std > 1e-6 else 0.0

                    # 4. Change: zero_crossing_rate (过均值率/震荡频率)
                    centered = col_data - v_mean
                    sign_changes = np.sum(np.abs(np.diff(np.sign(centered))) > 0)
                    stats[f"{key}_zero_crossing_rate"] = float(sign_changes / (n - 1))

            # --- B. 计算特定物理耦合特征 (保留并优化) ---
            # 直接从当前 window_df 中提取，避免 pre-fetching 的内存压力
            def get_val(key): return window_df[self.col_map[key]] if self.col_map.get(key) in window_df.columns else None

            w_p1 = get_val('p1')
            w_p2 = get_val('p2')
            w_t1_in = get_val('t1_in')
            w_t1_out = get_val('t1_out')
            w_tank = window_df[col_tank] if col_tank else None

            if w_tank is not None:
                stats['tank_mean'] = w_tank.mean()
                # 这里的 tank_high_slope 已经由 A 部分的回归斜率提供，如需保留首尾差名，可重命名
                tank_delta = w_tank.iloc[-1] - w_tank.iloc[0]
                stats['tank_delta'] = tank_delta

                # 线性度：对充气工况校验至关重要
                stats['tank_linearity'] = self._calc_linearity(w_tank) if tank_delta > self.margins["tank_delta"] else 0.0

            # 物理耦合差值（用于逻辑审计）
            if w_t1_in is not None and w_t1_out is not None:
                stats['temp_diff_mean'] = (w_t1_in - w_t1_out).mean()

            if w_p2 is not None and w_tank is not None:
                stats['source_sink_diff'] = (w_p2 - w_tank).mean()

            self.metadata.append(stats)
            window_id += 1

        print(f"切割与特征提取完成，共生成 {len(self.metadata)} 个窗口。")
        self.meta_df = pd.DataFrame(self.metadata)


    def analyze_and_select_integrated(
        self,
        n_clusters=6,
        frozen_preprocessing_dir=None,
        allow_full_data_fit=False,
    ):
        frozen = None
        if frozen_preprocessing_dir:
            proxy_dir = os.path.abspath(frozen_preprocessing_dir)
            required = {
                "running": "running_proxy.json",
                "filling": "filling_proxy.json",
                "normal_mode": "normal_mode_proxy.json",
            }
            frozen = {}
            for key, filename in required.items():
                path = os.path.join(proxy_dir, filename)
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"Missing frozen preprocessing artifact: {path}"
                    )
                with open(path, "r", encoding="utf-8") as handle:
                    frozen[key] = json.load(handle)
                if frozen[key].get("fit_split") != "train":
                    raise ValueError(f"{path} was not fitted on the training split")
        elif not allow_full_data_fit:
            raise ValueError(
                "Formal processing requires frozen train-only preprocessing. "
                "Full-data fitting is allowed only for legacy reproduction."
            )
        print("正在进行基于【强物理约束】的智能筛选...")

        # 初始化标签为空字符串，而不是 'Normal'
        # 这样方便后续做 += 操作，最后再把空字符串填回 'Normal'
        self.meta_df['tag'] = ''

        # --- 辅助函数：标签拼接 ---
        def append_tag(mask, new_tag):
            """
            将新标签拼接到满足条件的样本上。
            格式：TagA|TagB
            """
            if not mask.any(): return

            # 找到需要更新的行索引
            indices = self.meta_df.index[mask]

            # 对这些行进行逐行更新 (虽然慢一点，但逻辑最安全)
            # 或者使用向量化操作：
            current_tags = self.meta_df.loc[mask, 'tag']

            # 如果当前为空，直接赋值；如果不为空，加分隔符 '|'
            updated_tags = current_tags.apply(lambda x: new_tag if x == '' else x + '|' + new_tag)

            self.meta_df.loc[mask, 'tag'] = updated_tags

        # ==========================================
        # Step 1: 自适应阈值计算 (保持不变)
        # ==========================================
        # 判定压缩机是否在运行..利用振动平均值 vib_mean 用 K-means 聚类（K=2）将所有窗口分为两类：设备关闭 vs 设备运行.
        vib_data = self.meta_df['vib_mean'].values.reshape(-1, 1)
        if frozen:
            estimated_vib_threshold = float(
                frozen["running"]["decision_midpoint"]
            )
            self.meta_df['is_running_nominal'] = (
                self.meta_df['vib_mean'] > estimated_vib_threshold
            )
        else:
            kmeans_vib = KMeans(
                n_clusters=2, random_state=42, n_init=10
            ).fit(vib_data)
            running_label = np.argmax(kmeans_vib.cluster_centers_)
            vib_labels = kmeans_vib.predict(vib_data)
            self.meta_df['is_running_nominal'] = (vib_labels == running_label)
            center_off = kmeans_vib.cluster_centers_[1-running_label][0]
            center_on = kmeans_vib.cluster_centers_[running_label][0]
            estimated_vib_threshold = (center_on + center_off) / 2
        print(f"   [自适应振动] 自动阈值 ≈ {estimated_vib_threshold:.4f}")
        # 以此为基础，计算每个窗口的 tank_high_slope 的分位数，设定一个自适应的斜率阈值。这个方法可以根据数据的实际分布自动调整，避免了固定阈值可能带来的误判。
        if frozen:
            final_slope_threshold = float(
                frozen["filling"]["decision_threshold"]
            )
        else:
            slope_quantile = self.meta_df['tank_high_slope'].quantile(0.7)
            final_slope_threshold = max(slope_quantile, self.margins["slope_floor"])
        self.meta_df['is_filling_nominal'] = self.meta_df['tank_high_slope'] > final_slope_threshold
        print(f"   [自适应斜率] 最终阈值: {final_slope_threshold:.4f}")

        # ==========================================
        # Step 2: 物理规则修正 (保持不变)
        # ==========================================
        print(">>> 执行物理约束校验与状态修正...")
        mask_fake_filling_noise = (self.meta_df['is_filling_nominal']) & (self.meta_df['tank_linearity'] < 0.6)
        mask_fake_filling_physics = (self.meta_df['is_filling_nominal']) & (self.meta_df['source_sink_diff'] < self.margins['source_sink_min'])

        self.meta_df['is_filling_verified'] = (
            # self.meta_df['is_running_nominal'] &#在某些站控逻辑中，充气初期可能是靠压差充气（压缩机未启动）。
            self.meta_df['is_filling_nominal'] &
            (~mask_fake_filling_noise) &
            (~mask_fake_filling_physics)
        )

        n_nominal = self.meta_df['is_filling_nominal'].sum()
        n_verified = self.meta_df['is_filling_verified'].sum()
        print(f"   充气样本修正: 名义 {n_nominal} -> 物理核实后 {n_verified}")

        # ==========================================
        # Step 3: 全变量安全扫描 (修改为拼接模式)
        # ==========================================
        print(">>> 执行 Layer 1: 全变量阈值扫描...")

        # # 1. 特殊高危
        # if 'gas_max' in self.meta_df.columns:
        #     gas_limit = self.safety_limits['gas']['max']
        #     flame_limit = self.safety_limits['flame']['max']
        #     mask_fire_gas = (self.meta_df['gas_max'] > gas_limit) | (self.meta_df['flame_max'] > flame_limit)
        #     # 使用 append_tag
        #     append_tag(mask_fire_gas, 'Critical_FireGas')

        # 2. 通用阈值
        for col_key, limits in self.safety_limits.items():
            # --- A. 上限报警判定 (HH > H) ---
            col_max_name = f"{col_key}_max"
            if col_max_name in self.meta_df.columns:
                hh_val = limits.get('high_high_alarm')
                h_val = limits.get('high_alarm')

                # 1. 判定高高报 (HH) - 最严重
                if hh_val is not None:
                    mask_hh = self.meta_df[col_max_name] > hh_val
                    if mask_hh.any():
                        tag_hh = f"Critical_{col_key}_HighHighAlarm"
                        append_tag(mask_hh, tag_hh)
                        print(f"   🚨 [高高报警] {col_key} > {hh_val}: {mask_hh.sum()} 个样本")

                # 2. 判定高报 (H) - 需排除掉已经触发了高高报的样本
                if h_val is not None:
                    # 逻辑： > H 且 (如果没有 HH 阈值 或者 <= HH 阈值)
                    if hh_val is not None:
                        mask_h = (self.meta_df[col_max_name] > h_val) & (self.meta_df[col_max_name] <= hh_val)
                    else:
                        mask_h = (self.meta_df[col_max_name] > h_val)

                    if mask_h.any():
                        tag_h = f"Critical_{col_key}_HighAlarm"
                        append_tag(mask_h, tag_h)
                        print(f"   ⚠️ [高报] {col_key} > {h_val}: {mask_h.sum()} 个样本")

            # --- B. 下限报警判定 (LL < L) ---
            col_min_name = f"{col_key}_min"
            if col_min_name in self.meta_df.columns:
                ll_val = limits.get('low_low_alarm')
                l_val = limits.get('low_alarm')

                # 下限通常在运行状态下才有意义（例如：防止空转或吸空）
                is_running = self.meta_df['is_running_nominal'] if 'is_running_nominal' in self.meta_df.columns else pd.Series(True, index=self.meta_df.index)

                # 1. 判定低低报 (LL)
                if ll_val is not None:
                    mask_ll = (self.meta_df[col_min_name] < ll_val) & is_running
                    if mask_ll.any():
                        tag_ll = f"Critical_{col_key}_LowLowAlarm"
                        append_tag(mask_ll, tag_ll)
                        print(f"   🚨 [低低报] {col_key} < {ll_val}: {mask_ll.sum()} 个样本")

                # 2. 判定低报 (L) - 需排除掉已经触发了低低报的样本
                if l_val is not None:
                    if ll_val is not None:
                        mask_l = (self.meta_df[col_min_name] < l_val) & (self.meta_df[col_min_name] >= ll_val) & is_running
                    else:
                        mask_l = (self.meta_df[col_min_name] < l_val) & is_running

                    if mask_l.any():
                        tag_l = f"Critical_{col_key}_LowAlarm"
                        append_tag(mask_l, tag_l)
                        print(f"   ⚠️ [低报] {col_key} < {l_val}: {mask_l.sum()} 个样本")
        # ==========================================
        # Step 4: 效率与故障诊断 (修改为拼接模式)
        # ==========================================
        # Layer 2: 效率异常
        mask_idle = self.meta_df['is_running_nominal'] & (~self.meta_df['is_filling_nominal'])
        append_tag(mask_idle, 'Fault_Inefficiency_Idle')

        mask_sensor_drift = self.meta_df['is_running_nominal'] & mask_fake_filling_physics
        append_tag(mask_sensor_drift, 'Fault_Sensor_Drift')

        mask_cooling = self.meta_df['is_running_nominal'] & (self.meta_df['temp_diff_mean'] < self.margins['cooling_min']) & (self.meta_df['temp_diff_mean'] > self.margins['cooling_floor'])
        append_tag(mask_cooling, 'Fault_Cooling')

        # ==========================================
        # Step 5: 正常工况聚类 & 最终整理
        # ==========================================
        print(">>> 执行正常工况聚类...")

        # 1. 找出所有目前标签还是空的样本 (这就是真正的 Normal)
        mask_pure_normal = (self.meta_df['tag'] == '')

        # 为了保证聚类数量，如果纯 Normal 太少，可以放宽条件，允许带 Idle 的也参与聚类(但标签保持叠加)
        # 这里为了简单，我们只对纯 Normal 进行 Mode 划分
        normal_df = self.meta_df[mask_pure_normal].copy()

        if not normal_df.empty:
            # 只有当样本数 > n_clusters 时才聚类，否则会报错
            if len(normal_df) >= n_clusters:
                X = normal_df[['p2_mean', 'tank_mean', 'tank_high_slope', 'tank_linearity']].values
                X = np.nan_to_num(X)
                if frozen:
                    mode = frozen["normal_mode"]
                    expected_features = [
                        'p2_mean',
                        'tank_mean',
                        'tank_high_slope',
                        'tank_linearity',
                    ]
                    if mode["features"] != expected_features:
                        raise ValueError("Frozen normal-mode feature order mismatch")
                    if int(mode["n_clusters"]) != n_clusters:
                        raise ValueError("Frozen normal-mode cluster count mismatch")
                    mean = np.asarray(mode["scaler_mean"], dtype=np.float64)
                    scale = np.asarray(mode["scaler_scale"], dtype=np.float64)
                    centers = np.asarray(
                        mode["cluster_centers"], dtype=np.float64
                    )
                    X_scaled = (X - mean) / scale
                    distances = (
                        (X_scaled[:, None, :] - centers[None, :, :]) ** 2
                    ).sum(axis=2)
                    clusters = distances.argmin(axis=1)
                else:
                    X_scaled = StandardScaler().fit_transform(X)
                    kmeans = KMeans(
                        n_clusters=n_clusters, random_state=42, n_init=10
                    )
                    clusters = kmeans.fit_predict(X_scaled)
                self.meta_df.loc[normal_df.index, 'tag'] = [f'Mode_{c}' for c in clusters]
            else:
                self.meta_df.loc[normal_df.index, 'tag'] = 'Mode_General' # 样本太少不聚类

        # 最后，把那些非空，但也没变成 Mode_X 的，也就是所有有故障的行
        # 它们现在的 tag 可能是 "Critical_OverLimit_t_water|Fault_Inefficiency_Idle"
        # 这种格式就完美保留了所有信息

        index_path = os.path.join(self.output_dir, "master_index_physics_verified.csv")
        self.meta_df.to_csv(index_path, index=False)
        print(f"\n✅ 处理完成！索引已保存至: {index_path}")
        print("-" * 30)
        print("标签分布概览 (Top 20):")
        print(self.meta_df['tag'].value_counts().head(20))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='窗口切割与特征提取')
    parser.add_argument('--month', type=str, default='200004',
                        help='处理月份，如 200001、200002，默认 200004')
    parser.add_argument('--n_clusters', type=int, default=6,
                        help='正常工况聚类数，默认 6')
    parser.add_argument(
        '--frozen_preprocessing_dir',
        type=str,
        default='artifacts/safehrs_v2/preprocessing',
    )
    parser.add_argument('--allow_full_data_fit', action='store_true')
    args = parser.parse_args()

    BASE = "dataset/hydrogendatasets"
    file_path  = f"{BASE}/integratedData/integrated{args.month}.xlsx"
    output_dir = f"{BASE}/processed_data{args.month}"

    processor = HydrogenDataManager(file_path=file_path, output_dir=output_dir)
    processor.load_and_preprocess()
    processor.slice_windows()
    processor.analyze_and_select_integrated(
        n_clusters=args.n_clusters,
        frozen_preprocessing_dir=(
            None if args.allow_full_data_fit else args.frozen_preprocessing_dir
        ),
        allow_full_data_fit=args.allow_full_data_fit,
    )

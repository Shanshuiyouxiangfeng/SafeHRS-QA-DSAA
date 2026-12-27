import os
import sys
import pandas as pd
import numpy as np
import random
import json
import pickle
from tqdm import tqdm
from typing import Tuple, List, Dict, Optional
import re
# ==========================================
# 1. Global Configurations
# ==========================================
# PROJECT_ROOT = "dataset/hydrogendatasets/ChatTS"
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)
# os.environ["OMP_NUM_THREADS"] = "4"
corr_dict_path = "dataset/hydrogendatasets/processed_data200002/corr_dict.pkl"
FEATURE_CSV_PATH = "dataset/hydrogendatasets/processed_data200002/master_index_physics_verified.csv"
OUTPUT_JSONL_PATH = "dataset/hydrogendatasets/llm_dataset/hydrogen_qa_dataset_200002.jsonl"
HRS_METRIC_JSON_PATH = "private/hrs_metric_set.json" # Assume the JSON file is in the current directory
LOCAL_LLM_PATH = "LLM/Qwen2.5-7B-Instruct"
DRYRUN = False  # Set to True for quick testing without actual LLM calls
question_num=3

# Sensor Name Mapping Dictionary
SENSOR_NAMES = {
    'vib': 'Compression Cylinder Vibration',
    'gas': 'Combustible Gas Concentration',
    'flame': 'Flame Detection',

    # --- Pressure System ---
    'p_air_inst': 'Instrument Air Pressure',
    'p_oil_inj': 'Oil Injection Pressure',
    'p_in': 'Intake Pressure',
    'p1': 'Stage 1 Discharge Pressure',
    'p2': 'Stage 2 Discharge Pressure',

    # --- Temperature System ---
    't_in_pre': 'Intake Pre-Cooling Temperature',
    't_in_post': 'Intake Post-Cooling Temperature',
    't1_in': 'Stage 1 Discharge Pre-Cooling Temperature',
    't1_out': 'Stage 1 Discharge Post-Cooling Temperature',
    't2_in': 'Stage 2 Discharge Pre-Cooling Temperature',
    't2_out': 'Stage 2 Discharge Post-Cooling Temperature',
    't_water_in': 'Cooling Water Inlet Temperature',
    't_oil': 'Hydraulic Oil Temperature',
    't_heater': 'Electric Heater Temperature',

    # --- Hydrogen Tank / Hydrogen Refueling Side ---
    'p_N2': 'Nitrogen System Pressure',
    'p_air_sys': 'Instrument Air System Pressure',
    'tank_high': 'High Pressure Tank',
    'tank_mid': 'Medium Pressure Tank',
    'tank_low': 'Low Pressure Tank'
}

# Load HRS Metadata for rules and limits
with open(HRS_METRIC_JSON_PATH, encoding="utf-8") as stream:
    hrs_metadata = json.load(stream)[0]
with open("private/station.json", encoding="utf-8") as stream:
    margins = json.load(stream)["margins"]

def build_sensor_metadata_and_ranges():
    """从 hrs_metric_set.json 构建 sensor_metadata 和 sensor_ranges"""
    sensor_metadata = {}
    sensor_ranges = {}

    # 构建 cluster 映射（传感器 -> 所属部件）
    cluster_map = hrs_metadata.get("cluster", {})
    sensor_to_component = {}
    for component, sensors in cluster_map.items():
        for sensor in sensors:
            sensor_to_component[sensor] = component

    # 定义系统隔离规则：部件 -> 系统
    component_to_system = {
        "Compressor": "Compressor_System",
        "Hydrogen Storage": "Hydrogen_Storage_System"
    }

    # 为每个传感器构建元数据
    for sensor_name in SENSOR_NAMES.keys():
        sensor_config = hrs_metadata.get(sensor_name, {})

        # 获取该传感器所属的部件和系统
        component = sensor_to_component.get(sensor_name, "Unknown")
        system = component_to_system.get(component, "Unknown")

        # 提取 normal_range
        normal_range = sensor_config.get("physical_limits", {}).get("normal_range", {})
        vmin = normal_range.get("min", 0.0)
        vmax = normal_range.get("max", 1.0)

        if vmax <= vmin:
            vmax = vmin + 1.0 if vmin != 0 else 1.0

        sensor_ranges[sensor_name] = (vmin, vmax)

        # 构建 sensor_metadata
        sensor_metadata[sensor_name] = {
            "system": system,
            "component": component,
            "unit": sensor_config.get("unit", ""),
            "description": sensor_config.get("description", "")
        }

    return sensor_metadata, sensor_ranges


sensor_metadata, sensor_ranges = build_sensor_metadata_and_ranges()

# ==========================================
# 2.2 加载相关系数矩阵
# ==========================================
def load_correlation_matrix(path=None):
    """Load correlation matrix from corr_dict.pkl and remove self-correlations"""
    _path = path if path is not None else corr_dict_path
    try:
        with open(_path, "rb") as f:
            corr_by_window = pickle.load(f)

        # Remove self-correlations (diagonal elements where s1 == s2)
        for window_id in corr_by_window:
            window_corr = corr_by_window[window_id]
            keys_to_remove = [key for key in window_corr.keys() if key[0] == key[1]]
            for key in keys_to_remove:
                del window_corr[key]

        print(f"Successfully loaded correlation matrix from {_path}")
        return corr_by_window
    except Exception as e:
        print(f"Warning: Could not load correlation matrix from {_path}. Using empty dict. Error: {e}")
        return {}

corr_by_window = load_correlation_matrix()

# ==========================================
# 2. Core Sampling & Physics Logic
# ==========================================

def get_alarm_status(sensor, s_max, s_min):
    """Evaluate 4-level safety limits based on hrs_metric_set.json"""
    meta = hrs_metadata.get(sensor, {})
    limits = meta.get("physical_limits", {}).get("safety_limit", {})

    alarms = []
    if limits.get("high_high_alarm") and s_max >= limits["high_high_alarm"]: alarms.append("High-High Alarm")
    elif limits.get("high_alarm") and s_max >= limits["high_alarm"]: alarms.append("High Alarm")

    if limits.get("low_low_alarm") and s_min <= limits["low_low_alarm"]: alarms.append("Low-Low Alarm")
    elif limits.get("low_alarm") and s_min <= limits["low_alarm"]: alarms.append("Low Alarm")

    return ", ".join(alarms) if alarms else "Normal"

def get_safety_limits_str(sensor: str) -> str:
    """
    从 hrs_metadata 中提取传感器的具体安全阈值，返回可读字符串供 LLM 引用。
    例如: "high_alarm=<LIMIT>, high_high_alarm=<LIMIT>"
    若无阈值配置，返回空字符串。
    """
    meta = hrs_metadata.get(sensor, {})
    unit = meta.get("unit", "")
    limits = meta.get("physical_limits", {}).get("safety_limit", {})

    parts = []
    if limits.get("low_low_alarm") is not None:
        parts.append(f"low_low_alarm={limits['low_low_alarm']} {unit}".strip())
    if limits.get("low_alarm") is not None:
        parts.append(f"low_alarm={limits['low_alarm']} {unit}".strip())
    if limits.get("high_alarm") is not None:
        parts.append(f"high_alarm={limits['high_alarm']} {unit}".strip())
    if limits.get("high_high_alarm") is not None:
        parts.append(f"high_high_alarm={limits['high_high_alarm']} {unit}".strip())

    return ", ".join(parts) if parts else "no explicit safety limits defined"

def get_dynamic_attributes(row: pd.Series, sensor: str, meta: dict):
    """
    根据 CSV 表格的特征动态分析并匹配到 JSON 文件中的相应状态标签
    """
    # 提取特征，使用 0.0 作为默认值
    slope = row.get(f'{sensor}_slope', 0.0) or 0.0
    zcr = row.get(f'{sensor}_zero_crossing_rate', 0.0) or 0.0
    spike = row.get(f'{sensor}_spike_index', 0.0) or 0.0
    step = row.get(f'{sensor}_step_magnitude', 0.0) or 0.0

    # 安全转换为float
    try:
        slope, zcr, spike, step = float(slope), float(zcr), float(spike), float(step)
    except (ValueError, TypeError):
        slope, zcr, spike, step = 0.0, 0.0, 0.0, 0.0

    # 1. 匹配 Trend (基于 slope)
    trend_opts = meta.get("trend", {}).get("attributes", [])
    trend_attr = "unknown"
    if slope > 0.01:
        trend_attr = next((t for t in trend_opts if "increas" in t.lower()), "increasing")
    elif slope < -0.01:
        trend_attr = next((t for t in trend_opts if "decreas" in t.lower()), "decreasing")
    else:
        trend_attr = next((t for t in trend_opts if "stabl" in t.lower() or "stead" in t.lower()), "stable")

    # 2. 匹配 Noise (基于 zero_crossing_rate)
    noise_opts = meta.get("noise", {}).get("attributes", [])
    noise_attr = "unknown"
    if zcr > 0.05:  # 过零率大于一定阈值认为有噪音
        noise_attr = next((n for n in noise_opts if "noisy" in n.lower()), "noisy")
    else:
        noise_attr = next((n for n in noise_opts if "no noise" in n.lower()), "almost no noise")

    # 3. 匹配 Change (基于 spike_index 和 step_magnitude)
    change_opts = meta.get("change", {}).get("attributes", [])
    change_attr = "none" # 默认无显著变化

    # 构建可能发生的异常变化候选列表（按优先级）
    candidates = []
    if spike > 2.0: candidates.append("spike_up")
    elif spike < -2.0: candidates.append("spike_down")
    if step > 1.0: candidates.append("step_increase")
    elif step < -1.0: candidates.append("step_decrease")
    if zcr > 0.1 and not candidates: candidates.append("oscillation")

    # 在 JSON 配置的有效属性里寻找匹配项
    for cand in candidates:
        if cand in change_opts:
            change_attr = cand
            break

    return trend_attr, noise_attr, change_attr

def get_perception_sample(row: pd.Series, all_sensors: list):
    """
    Stage 1: Dynamic 50/50 Perception Sampling
    Positive: spike_index > 2.0 (剧烈波动)
    Negative: spike_index <= 2.0 (Stable)
    """
    pos_sensors = [s for s in all_sensors if abs(row.get(f'{s}_spike_index', 0)) > 2.0]
    neg_sensors = list(set(all_sensors) - set(pos_sensors))

    is_positive = False
    if pos_sensors and (not neg_sensors or random.random() > 0.5):
        target_s = random.choice(pos_sensors)
        s_type = "Anomalous/Fluctuating"
        is_positive = True
    else:
        target_s = random.choice(neg_sensors) if neg_sensors else random.choice(all_sensors)
        s_type = "Stable/Normal"

    s_max = row.get(f'{target_s}_max', 0)
    s_min = row.get(f'{target_s}_min', 0)
    alarm_status = get_alarm_status(target_s, s_max, s_min)

    # === 使用新的动态属性提取逻辑 ===
    meta = hrs_metadata.get(target_s, {})
    trend, noise, change = get_dynamic_attributes(row, target_s, meta)

    return target_s, s_type, alarm_status, trend, noise, change

def get_phys_val(row: pd.Series, sensor: str, suffix: str = 'mean') -> Optional[float]:
    """安全获取数值，识别 NaN 并排除"""
    val = row.get(f'{sensor}_{suffix}')
    return None if pd.isna(val) else float(val)

def is_sensor_active(row: pd.Series, sensor: str, sensor_ranges: Dict) -> bool:
    """基于量纲元数据的活性检查：均值需超过正常量程的 5% 或最小物理阈值"""
    val = get_phys_val(row, sensor, 'mean')
    if val is None: return False

    # 获取量程，如果没有则使用更具通用性的默认值
    vmin, vmax = sensor_ranges.get(sensor, (0, 100))
    if vmax <= vmin: vmax = vmin + 1  # 防止量程为 0 的情况
    # 阈值取量程 5% 与 最小绝对值（如0.1）的较大者
    threshold = max(0.05 * (vmax - vmin), 0.1)
    return abs(val) >= threshold

def get_normalized_trend(row: pd.Series, sensor: str, window_len: int = 10) -> float:
    """计算归一化斜率：(slope * window_len) / std，消除量纲影响"""
    slope = row.get(f'{sensor}_slope', 0.0)
    std = row.get(f'{sensor}_std', 1e-6)
    if std < 1e-8: return 0.0
    return (slope * window_len) / std

# ---------- 2. 核心策略函数 V5（使用 is_running_nominal 标签）----------

def get_corr_value(corr_matrix: Dict, window_id, s1: str, s2: str) -> float:
    """Bidirectional correlation matrix lookup helper - handles key order variations and excludes self-correlation"""
    if not window_id or window_id not in corr_matrix:
        return 0.0
    # Exclude self-correlation (s1 == s2)
    if s1 == s2:
        return 0.0
    window_corr = corr_matrix[window_id]
    # Try both key orderings to handle (s1, s2) or (s2, s1)
    r_val = window_corr.get((s1, s2), None)
    if r_val is None:
        r_val = window_corr.get((s2, s1), 0.0)
    return r_val if r_val is not None else 0.0

def check_pt_coupling_explain(r):
    # ===== 取值 =====
    p1_slope = get_phys_val(r, 'p1', 'slope')
    t1_in_slope = get_phys_val(r, 't1_in', 'slope')
    t1_out_slope = get_phys_val(r, 't1_out', 'slope')

    p2_slope = get_phys_val(r, 'p2', 'slope')
    t2_in_slope = get_phys_val(r, 't2_in', 'slope')
    t2_out_slope = get_phys_val(r, 't2_out', 'slope')

    t1_in = get_phys_val(r, 't1_in', 'value')
    t1_out = get_phys_val(r, 't1_out', 'value')

    t2_in = get_phys_val(r, 't2_in', 'value')
    t2_out = get_phys_val(r, 't2_out', 'value')

    explanations = []

    # ===== Stage 1 判断 =====
    if p1_slope is not None and t1_in_slope is not None:
        if p1_slope > margins["pressure_slope"] and t1_in_slope > margins["temperature_slope"]:
            explanations.append(
                " The rise in Stage 1 discharge pressure is accompanied by an increase in Stage 1 Discharge pre-cooling temperature, "
                "consistent with compression heating."
            )

    # ===== Stage 2 判断 =====
    if p2_slope is not None and t2_in_slope is not None:
        if p2_slope > margins["pressure_slope"] and t2_in_slope > margins["temperature_slope"]:
            explanations.append(
                "The rise in Stage 2 discharge pressure is accompanied by an increase in Stage 2 Discharge pre-cooling temperature, "
                "indicating expected thermodynamic behavior."
            )

    # ===== 冷却行为（Stage 1）=====
    if t1_in is not None and t1_out is not None:
        delta_t1 = t1_in - t1_out
        if delta_t1 > margins["cooling_min"]:  # 阈值可调
            explanations.append(
                "Stage 1: A clear temperature drop across the cooler indicates effective heat removal."
            )

    # ===== 冷却行为（Stage 2）=====
    if t2_in is not None and t2_out is not None:
        delta_t2 = t2_in - t2_out
        if delta_t2 > margins["cooling_min"]:
            explanations.append(
                "Stage 2: The temperature difference between pre- and post-cooling suggests active cooling."
            )

    # ===== Intake 对照（增强物理一致性）=====
    t_in_pre_slope = get_phys_val(r, 't_in_pre', 'slope')
    t_in_post_slope = get_phys_val(r, 't_in_post', 'slope')

    if t_in_pre_slope is not None and t_in_post_slope is not None:
        if abs(t_in_pre_slope - t_in_post_slope) < margins["intake_slope_gap"]:
            explanations.append(
                "Intake temperatures remain stable, indicating that observed heating occurs mainly during compression."
            )

    # ===== 输出 =====
    if explanations:
        return {
            "status": "consistent",
            "explanation": " ".join(explanations)
        }

    return None

def select_physics_strategy(
    row: pd.Series,
    all_sensors: List[str],
    sensor_metadata: Dict = None,
    sensor_ranges: Dict = None,
    corr_matrix: Dict = None,
    window_id = None,
    window_len: int = 10
) -> Tuple[str, str, dict, str]:
    """
    Returns: (cause_sensor, effect_sensor, fact_metadata, label)
    Priority: device_state > physical_contradiction > physical_coupling > logical_irrelevance > neutral_observation

    Uses is_running_nominal label for first-layer device state admission
    """

    # Use global sensor_metadata and sensor_ranges if not provided
    if sensor_metadata is None:
        sensor_metadata = globals().get('sensor_metadata', {})
    if sensor_ranges is None:
        sensor_ranges = globals().get('sensor_ranges', {})
    if corr_matrix is None:
        corr_matrix = {}

    # ========== Layer 1: Device Running State Admission ==========
    is_running = row.get('is_running_nominal', 0)
    if is_running == 0:
        # 设备待机状态：无法进行物理因果推理，但仍需返回两个不同的传感器以避免 s_a==s_b 导致跳过
        # 从所有传感器中随机选择两个不同的传感器，构成"Neutral"对
        if len(all_sensors) >= 2:
            sa, sb = random.sample(all_sensors, 2)
        else:
            sa = all_sensors[0] if all_sensors else 'unknown'
            sb = sa
        return sa, sb, {
            "desc": "Device is currently in standby state",
            "reason": "Both sensors show near-zero activity consistent with standby mode; physical causality could not be analyzed."
        }, "Neutral"

    # ========== Layer 2: Filter Active Sensors ==========
    active_list = [s for s in all_sensors if is_sensor_active(row, s, sensor_ranges)]

    if len(active_list) < 2:
        s = all_sensors[0] if all_sensors else 'unknown'
        return s, s, {"desc": "System is in low-activity state, The sensor values ​​are low."}, "Neutral"

    # ========== Layer 3: Physics Rule Library ==========
    # Define explicit physical coupling rules
    physics_rules = [
        #规则 0: 进气源头逻辑 (Inlet Integrity)
        # 逻辑：进气压力与一级排气压力的因果链
        {
            "id": "R00_Inlet_Root",
            "cause": "p_in", "effect": "p1",
            "desc": "Inlet logic: Without sufficient inlet pressure, compression stages cannot build pressure.",
            "check": lambda r: (
                (get_phys_val(r, 'p_in', 'mean') or 0) > margins["inlet_min"] and
                (get_phys_val(r, 'p1', 'mean') or 0) > (get_phys_val(r, 'p_in', 'mean') or 0)
            )
        },
        # 1. P-T Coupling: pressure rise -> temperature rise
        {
            "id": "R01_PT_Coupling",
            "cause": "p1", "effect": "t1_in", # Default, will be dynamically adjusted in check if needed
            "desc": "Thermal-Pressure Coupling: In accordance with the laws of thermodynamics, the rapid compression of hydrogen gas leads to an increase in internal energy. Therefore, a rising trend in discharge pressure (p1/p2) is physically coupled with a synchronous increase in pre-cooling temperature (t1_in/t2_in).",
            "check": lambda r: (
                # 情况1：一级压升 -> 一级温升
                ('p1' in active_list and 't1_in' in active_list and (get_phys_val(r, 'p1', 'slope') or 0) > margins["pressure_slope"] and (get_phys_val(r, 't1_in', 'slope') or 0) > margins["temperature_slope"])
                or
                # 情况2：二级压升 -> 二级温升
                ('p2' in active_list and 't2_in' in active_list and (get_phys_val(r, 'p2', 'slope') or 0) > margins["pressure_slope"] and (get_phys_val(r, 't2_in', 'slope') or 0) > margins["temperature_slope"])
            ),
            "dynamic_selection": lambda r: (
                ("p1", "t1_in") if ((get_phys_val(r, 'p1', 'slope') or 0) > margins["pressure_slope"]) else ("p2", "t2_in")
            )
        },
        # 规则 2: 级间压力递增 (Interstage Progression)p1 ≥ p_in;p2 ≥ p1
        {
            "id": "R02_Interstage_Sequence",
            "cause": "p1", "effect": "p2",
            "desc": "Pressure buildup sequence: downstream pressure should not be lower than upstream during operation.",
            "check": lambda r: (
                is_running != 0 and
                (get_phys_val(r, 'p1', 'mean') or 0) >= (get_phys_val(r, 'p_in', 'mean') or 0) and
                (get_phys_val(r, 'p2', 'mean') or 0) >= (get_phys_val(r, 'p1', 'mean') or 0)
            )
        },
        # 3. 压差流向：二级排气 -> 储氢罐  p2 ≈ tank_high
        {
            "id": "R03_Pressure_Flow",
            "cause": "p2", "effect": "tank_high",
            "desc": "Flow direction: discharge pressure should be comparable to or exceed tank pressure during filling.",
            "check": lambda r: (
                is_running != 0 and
                (get_phys_val(r, 'p2', 'mean') or 0) >= (get_phys_val(r, 'tank_high', 'mean') or 0) * margins["pressure_ratio"]
            )
        },
        # 4. 冷却效率：冷前 -> 冷后
        {
            "id": "R04_Cooling_Efficiency",
            "cause": "t1_in", "effect": "t1_out",
            "desc": "Cooling behavior: post-cooling temperature should be lower than pre-cooling temperature during operation.",
            "check": lambda r: (
                is_running != 0 and
                (get_phys_val(r, 't1_in', 'mean') or 0) > (get_phys_val(r, 't1_out', 'mean') or 0) + margins["cooling_delta"]
            )
        },
        # 5. 冷却效率：二级冷却
        {
            "id": "R05_Cooling_Eff_S2",
            "cause": "t2_in", "effect": "t2_out",
            "desc": "Cooling and temperature reduction: The temperature after the second stage of cooling must be significantly lower than the temperature before cooling.",
            "check": lambda r: (
                't2_in' in active_list and 't2_out' in active_list and
                (get_phys_val(r, 't2_in', 'mean') or 0) - (get_phys_val(r, 't2_out', 'mean') or 0) > margins["cooling_min"]
            )
        }
    ]

    # ========== 第四层：物理矛盾检测 ==========
    # 检测明显的物理矛盾（冷却系统故障）
    if 't1_in' in active_list and 't1_out' in active_list:
        t_in = get_phys_val(row, 't1_in', 'mean') or 0
        t_out = get_phys_val(row, 't1_out', 'mean') or 0
        if t_out >= t_in - margins["cooling_delta"]:  # cooling efficiency severely degraded
            return 't1_in', 't1_out', {
                "desc": "Physical contradiction: cooling system failure",
                "reason": f"Post-cooling temperature ({t_out:.1f}°C) is not lower than pre-cooling temperature ({t_in:.1f}°C); cooling system may be failing."
            }, "Contradictory"

    if 'p2' in active_list and 'tank_high' in active_list:
        p2 = get_phys_val(row, 'p2', 'mean') or 0
        tank = get_phys_val(row, 'tank_high', 'mean') or 0
        if p2 < tank - margins["pressure_gap"]:  # reverse pressure differential
            return 'p2', 'tank_high', {
                "desc": "Physical contradiction: reverse pressure differential",
                "reason": f"Stage-2 discharge ({p2:.1f} MPa) is lower than tank pressure ({tank:.1f} MPa); filling is physically infeasible."
            }, "Contradictory"

    # ========== 第五层：物理关联匹配 ==========
    matched_rules = []
    for rule in physics_rules:
        try:
            if rule["check"](row):
                matched_rules.append(rule)
        except Exception as e:
            # 记录异常但继续处理
            import sys
            print(f"Warning: Rule {rule.get('id', 'unknown')} check failed: {str(e)}", file=sys.stderr)
            pass

    if matched_rules:
        target = random.choice(matched_rules)

        # Handle dynamic selection for rules with multiple possible cause-effect pairs
        if "dynamic_selection" in target:
            cause, effect = target["dynamic_selection"](row)
        else:
            cause, effect = target["cause"], target["effect"]

        return cause, effect, {
            "desc": target["desc"],
            "reason": "Sensors exhibit synchronized coupling consistent with physical expectations."
        }, "Linked"

    # ========== Layer 6: Logical Irrelevance Detection ==========
    # Condition: Low correlation + Different subsystems + Exclude self-correlation
    potential_irrelevant = []
    for i, s1 in enumerate(active_list):
        for s2 in active_list[i+1:]:
            # Skip self-correlation
            if s1 == s2:
                continue

            # Get correlation coefficient using helper function (which excludes self-correlation)
            r_val = get_corr_value(corr_matrix, window_id, s1, s2)

            # Check system isolation
            sys1 = sensor_metadata.get(s1, {}).get('system', 'Unknown')
            sys2 = sensor_metadata.get(s2, {}).get('system', 'Unknown')

            if abs(r_val) < 0.2 and sys1 != sys2:
                potential_irrelevant.append((s1, s2, r_val))

    if potential_irrelevant:
        sa, sb, r_val = random.choice(potential_irrelevant)
        return sa, sb, {
            "desc": "Logical irrelevance",
            "reason": f"Statistically uncorrelated (r={r_val:.2f}) and belong to isolated devices; no direct causal link."
        }, "Irrelevant"

    # ========== Layer 7: Neutral Observation (Fallback) ==========
    sa, sb = random.sample(active_list, 2)
    r_val = 0.0
    if window_id and window_id in corr_matrix:
        window_corr = corr_matrix[window_id]
        r_val = window_corr.get((sa, sb), None)
        if r_val is None:
            r_val = window_corr.get((sb, sa), 0.0)

    return sa, sb, {
        "desc": "Neutral observation",
        "reason": f"Observed correlation (r={r_val:.2f}), but current knowledge base cannot determine causal direction"
    }, "Neutral"

def get_system_diagnosis(row: pd.Series):
    """
    Stage 3: System Reasoning mapping numeric flags to [a, b, c, d] categories
    """
    p2_spike = abs(row.get('p2_spike_index', 0))
    t1_alarm = get_alarm_status('t1_in', row.get('t1_in_max', 0), row.get('t1_in_min', 0))

    if p2_spike > 3.0 or "High-High" in t1_alarm:
        return "d", "Critical Fault. Emergency shutdown recommended. Inspect compressor stage valves."
    elif p2_spike > 2.0 or "High Alarm" in t1_alarm:
        return "c", "Severe Anomaly. Adjust workload and trigger maintenance inspection."
    elif p2_spike > 1.0 or "Low" in t1_alarm:
        return "b", "Minor Fault / Degradation. Monitor trend and perform routine check."
    else:
        return "a", "Normal Operation. No mitigation needed."

def get_component_health(row: pd.Series, component: str, sensor_metadata: Dict):
    """
    评估单个组件的健康度
    component: "Compressor" 或 "Hydrogen Storage"
    返回: (health_level, description)
    """
    cluster_map = hrs_metadata.get("cluster", {})
    component_sensors = cluster_map.get(component, [])

    if not component_sensors:
        return "unknown", "Component not found in cluster definition"

    # 收集该组件所有传感器的告警状态
    alarm_count = 0
    critical_alarms = 0
    active_sensors = []

    for sensor in component_sensors:
        s_max = row.get(f'{sensor}_max', 0)
        s_min = row.get(f'{sensor}_min', 0)
        alarm_status = get_alarm_status(sensor, s_max, s_min)

        if alarm_status != "Normal":
            alarm_count += 1
            if "High-High" in alarm_status or "Low-Low" in alarm_status:
                critical_alarms += 1

        # 检查传感器是否活跃
        if is_sensor_active(row, sensor, sensor_ranges):
            active_sensors.append(sensor)

    # 判断组件健康度
    if critical_alarms > 0:
        health_level = "Critical"
        description = f"Critical fault detected in {component}: {critical_alarms} critical alarm(s)"
    elif alarm_count >= 3:
        health_level = "Severe"
        description = f"Severe degradation in {component}: {alarm_count} alarm(s) triggered"
    elif alarm_count >= 1:
        health_level = "Minor"
        description = f"Minor fault in {component}: {alarm_count} alarm(s) detected"
    else:
        health_level = "Normal"
        description = f"{component} operating normally"

    return health_level, description

def select_component_for_diagnosis(row: pd.Series, sensor_metadata: Dict) -> Tuple[str, str, str]:
    """
    随机选择一个组件进行深度诊断
    返回: (component_name, health_level, description)
    """
    cluster_map = hrs_metadata.get("cluster", {})
    components = list(cluster_map.keys())

    if not components:
        return "System", "unknown", "No components defined"

    selected_component = random.choice(components)
    health_level, description = get_component_health(row, selected_component, sensor_metadata)

    return selected_component, health_level, description

def get_system_state_diagnosis(row: pd.Series) -> Tuple[str, str]:
    """
    系统级诊断：返回整体状态和故障信息
    返回: (state_label, fault_info)
    state_label: "Normal", "Minor", "Severe", "Critical"
    """
    p2_spike = abs(row.get('p2_spike_index', 0))
    t1_alarm = get_alarm_status('t1_in', row.get('t1_in_max', 0), row.get('t1_in_min', 0))

    # 收集所有告警
    all_alarms = []
    for sensor in SENSOR_NAMES.keys():
        s_max = row.get(f'{sensor}_max', 0)
        s_min = row.get(f'{sensor}_min', 0)
        alarm_status = get_alarm_status(sensor, s_max, s_min)
        if alarm_status != "Normal":
            all_alarms.append((sensor, alarm_status))

    # 判断系统状态
    if p2_spike > 3.0 or "High-High" in t1_alarm or any("High-High" in a[1] or "Low-Low" in a[1] for a in all_alarms):
        state = "Critical"
        fault_info = "Critical system fault detected. Emergency shutdown recommended."
    elif p2_spike > 2.0 or "High Alarm" in t1_alarm or len([a for a in all_alarms if "High" in a[1] or "Low" in a[1]]) >= 2:
        state = "Severe"
        fault_info = "Severe system anomaly detected. Immediate maintenance required."
    elif p2_spike > 1.0 or "Low" in t1_alarm or len(all_alarms) >= 1:
        state = "Minor"
        fault_info = "Minor system degradation detected. Routine maintenance recommended."
    else:
        state = "Normal"
        fault_info = "System operating normally."

    return state, fault_info

def get_stage2_contradiction_info(row: pd.Series) -> Optional[Tuple[str, str, str]]:
    """
    检查 Stage 2 中是否识别出物理矛盾
    返回: (contradiction_type, sensor1, sensor2) 或 None
    """
    # 检查冷却系统矛盾
    if 't1_in' in SENSOR_NAMES.keys() and 't1_out' in SENSOR_NAMES.keys():
        t_in = get_phys_val(row, 't1_in', 'mean')
        t_out = get_phys_val(row, 't1_out', 'mean')
        if t_in is not None and t_out is not None and t_out >= t_in - margins["cooling_delta"]:
            return ("cooling_failure", "t1_in", "t1_out")

    # 检查压差反向矛盾
    if 'p2' in SENSOR_NAMES.keys() and 'tank_high' in SENSOR_NAMES.keys():
        p2 = get_phys_val(row, 'p2', 'mean')
        tank = get_phys_val(row, 'tank_high', 'mean')
        if p2 is not None and tank is not None and p2 < tank - margins["pressure_gap"]:
            return ("reverse_pressure", "p2", "tank_high")

    return None

def generate_sensor_comparison_diagnosis(row: pd.Series, contradiction_info: Optional[Tuple]) -> Tuple[str, str, str]:
    """
    生成简化的传感器对比诊断问题（侧重"数值判断"）
    返回: (question, answer_hint, attribute)
    答案格式：数值对比 + 一句话故障原因 + 一句话维护建议
    """
    if contradiction_info:
        contradiction_type, sensor1, sensor2 = contradiction_info

        if contradiction_type == "cooling_failure":
            # 冷却系统故障
            t_in = get_phys_val(row, 't1_in', 'mean') or 0
            t_out = get_phys_val(row, 't1_out', 'mean') or 0
            temp_diff = t_in - t_out

            question = f"Analyze the cooling efficiency of Stage-1: pre-cooling temperature is {t_in:.1f}°C and post-cooling temperature is {t_out:.1f}°C. What is your diagnosis?"
            answer_hint = f"Cooling temperature drop is {temp_diff:.1f}°C (should be above the configured minimum for normal operation). Fault diagnosis: cooling system degradation. Action: immediate inspection of cooler and pump."

        else:  # reverse_pressure
            # 压差反向
            p2 = get_phys_val(row, 'p2', 'mean') or 0
            tank = get_phys_val(row, 'tank_high', 'mean') or 0
            pressure_diff = p2 - tank

            question = f"Evaluate the filling pressure condition: Stage-2 discharge pressure is {p2:.1f} MPa and high-pressure tank is {tank:.1f} MPa. Assess system status."
            answer_hint = f"Pressure differential is {pressure_diff:.1f} MPa (should be above the configured minimum for normal filling). Fault diagnosis: reverse pressure condition. Action: check discharge valve and regulator immediately."
    else:
        # 无明显矛盾，进行通用传感器对比诊断
        active_sensors = [s for s in SENSOR_NAMES.keys() if is_sensor_active(row, s, sensor_ranges)]

        if len(active_sensors) >= 2:
            # 选择两个活跃传感器进行对比
            s1, s2 = random.sample(active_sensors, 2)
            s1_name = SENSOR_NAMES.get(s1, s1)
            s2_name = SENSOR_NAMES.get(s2, s2)
            v1 = get_phys_val(row, s1, 'mean') or 0
            v2 = get_phys_val(row, s2, 'mean') or 0

            question = f"Compare the readings: {s1_name} = {v1:.2f}, {s2_name} = {v2:.2f}. Provide health assessment."
            answer_hint = f"Both sensors within normal ranges. Fault diagnosis: normal operation. Action: routine monitoring sufficient."
        else:
            question = f"Assess current system status based on available sensor data."
            answer_hint = f"Insufficient active sensors. Fault diagnosis: system in standby or low-activity state. Action: verify data sources and sensor connectivity."

    return question, answer_hint, "open"

def generate_system_level_mcq(row: pd.Series) -> Tuple[str, str, str]:
    """
    生成系统级闭口题（侧重"决策"）
    采用多选题形式，考验模型的判定果断性
    返回: (question, answer_hint, attribute)
    """
    system_state, system_fault_info = get_system_state_diagnosis(row)

    # 收集所有告警信息，包含详细的阈值和实际值
    all_alarms_details = []
    for sensor in SENSOR_NAMES.keys():
        s_max = row.get(f'{sensor}_max', 0)
        s_min = row.get(f'{sensor}_min', 0)
        alarm_status = get_alarm_status(sensor, s_max, s_min)
        if alarm_status != "Normal":
            sensor_name = SENSOR_NAMES.get(sensor, sensor)
            # 获取该传感器的安全阈值
            meta = hrs_metadata.get(sensor, {})
            unit = meta.get("unit", "")
            limits = meta.get("physical_limits", {}).get("safety_limit", {})

            # 确定具体超过了哪个阈值
            alarm_detail = f"{sensor_name}: "
            if "High-High" in alarm_status and limits.get("high_high_alarm"):
                alarm_detail += f"max={s_max:.2f} {unit} exceeded high_high_alarm={limits['high_high_alarm']} {unit}"
            elif "High Alarm" in alarm_status and limits.get("high_alarm"):
                alarm_detail += f"max={s_max:.2f} {unit} exceeded high_alarm={limits['high_alarm']} {unit}"
            elif "Low-Low" in alarm_status and limits.get("low_low_alarm"):
                alarm_detail += f"min={s_min:.2f} {unit} below low_low_alarm={limits['low_low_alarm']} {unit}"
            elif "Low Alarm" in alarm_status and limits.get("low_alarm"):
                alarm_detail += f"min={s_min:.2f} {unit} below low_alarm={limits['low_alarm']} {unit}"
            else:
                alarm_detail += f"alarm triggered (max={s_max:.2f}, min={s_min:.2f} {unit})"

            all_alarms_details.append(alarm_detail.strip())

    alarm_summary = "; ".join(all_alarms_details) if all_alarms_details else "No alarms"

    question = f"""Based on the current sensor data, select the hydrogen refueling station's operational state:
    a) Normal Operation - All systems within safe limits, routine monitoring sufficient
    b) Minor Anomaly - One or two sensors showing minor deviations, routine maintenance recommended
    c) Severe Anomaly - Multiple sensors triggering alarms, immediate maintenance required
    d) Emergency Shutdown - Critical safety thresholds exceeded, emergency stop mandatory

    Provide your selection and justify it by identifying the most anomalous sensor(s) and their readings."""

    answer_hint = f"System State: {system_state}. Justify with 1-2 sentences citing which sensor(s) exceeded which threshold(s)."

    return question, answer_hint, "open"

def generate_counterfactual_reasoning(row: pd.Series) -> Tuple[str, str, str]:
    """
    生成反事实推理问题（侧重"物理边界"）
    在系统状态正常的数据上，人为加入假设
    返回: (question, answer_hint, attribute)
    """
    system_state, _ = get_system_state_diagnosis(row)

    # 选择一个物理关系进行反事实推理
    counterfactual_scenarios = [
        {
            "condition": "t2_out > t2_in",
            "question": "Suppose Stage-2 post-cooling temperature (T2_out) suddenly exceeds pre-cooling temperature (T2_in). What does this physically mean? How would system state change? What emergency actions should be triggered?",
            "hint": "This violates thermodynamic principles. Cooling system failure, sensor malfunction, or control system fault. Immediate shutdown and inspection required."
        },
        {
            "condition": "p2 < tank_high",
            "question": "Suppose Stage-2 discharge pressure (P2) drops below high-pressure tank pressure. What physical mechanisms could cause this? What are the safety implications for hydrogen filling operations?",
            "hint": "Check valve failure, compressor shutdown, or pressure regulator malfunction. Backflow risk—immediate corrective action required."
        },
        {
            "condition": "vib_spike > VIB_LIMIT",
            "question": "Suppose compressor vibration suddenly spikes to critical levels (above the configured limit). What mechanical failures could trigger this? How would you diagnose the root cause? What is the risk of catastrophic failure?",
            "hint": "Bearing wear, blade damage, imbalance, or loose mounting. Emergency shutdown and component inspection required."
        },
        {
            "condition": "p1_slope > RATE_LIMIT",
            "question": "Suppose Stage-1 discharge pressure shows a steep positive slope (above the configured minimum/min). What operational or mechanical issues could cause this rapid pressure rise? What are the implications?",
            "hint": "Compressor overload, valve malfunction, or cooling system failure. Reduce load and inspect system immediately."
        }
    ]

    scenario = random.choice(counterfactual_scenarios)

    # 如果系统正常，直接使用反事实；如果已有故障，则基于故障进行推理
    if system_state == "Normal":
        question = f"Current system state is Normal. However, {scenario['question']}"
    else:
        question = f"Current system state is {system_state}. {scenario['question']}"

    answer_hint = scenario['hint']

    return question, answer_hint, "open"

# ==========================================
# 3. ITFormer Dataset Generation Pipeline
# ==========================================

def build_dataset_skeleton():
    dataset_skeleton = []
    llm_prompts_to_generate = []
    global_qa_id = 0  # 全局递增ID计数器，确保每条问答对都有唯一ID

    # Handle NaNs during read with error handling
    try:
        df_features = pd.read_csv(FEATURE_CSV_PATH).fillna(0.0)
    except FileNotFoundError:
        print(f"ERROR: Feature CSV file not found at: {FEATURE_CSV_PATH}")
        return dataset_skeleton, llm_prompts_to_generate
    except Exception as e:
        print(f"ERROR: Failed to load feature CSV: {str(e)}")
        return dataset_skeleton, llm_prompts_to_generate

    # 严格的传感器白名单，确保只提取 CSV 中拥有完整特征 (mean, slope, max, min等) 的物理传感器
    valid_sensor_bases = list(SENSOR_NAMES.keys())

    for index, row in tqdm(df_features.iterrows(), total=len(df_features)):
        window_id = int(row.get('window_id', index))

        # 修复报错核心：只从白名单中提取存在于当前行中的传感器，避免提取出 temp_diff_mean 衍生的 'temp_diff'
        all_sensors = [s for s in valid_sensor_bases if f"{s}_mean" in row.index]

        if len(all_sensors) < 2:
            continue

        # 我们不再把所有对话塞入一个列表，而是分阶段暂存
        s1_convs = []
        s2_convs = []
        s3_convs = []

        # ==========================================
        # --- Stage 1: Perception Layer (question_num Questions) ---
        # ==========================================
        # 为每次迭代预定义不同的问题角度，确保问题多样性
        S1_QUESTION_ANGLES = [
            # 角度0：综合信号特征描述
            ("signal_characteristics",
             "Ask to describe the overall signal characteristics (trend, noise, change pattern) of {sensor}. DO NOT include numerical values."),
            # 角度1：告警状态判定
            ("alarm_status",
             "Ask about the current alarm status of {sensor}. DO NOT mention 'Normal' or specific alarm levels.DO NOT include numerical values."),
            # 角度2：趋势/变化模式
            ("trend_pattern",
             "Ask about the trend or change pattern observed in {sensor}. DO NOT include statistical values."),
        ]

        num_q_s1 = question_num
        avail_s1 = all_sensors.copy()
        s1_angle_idx = 0  # 依次切换角度

        for q_idx in range(num_q_s1):
            if not avail_s1: break # 防御性检查
            t_s, s_type, alarm_status, trend, noise, change = get_perception_sample(row, avail_s1)
            avail_s1.remove(t_s) # 确保同一次不问重复的传感器
            s_name = SENSOR_NAMES.get(t_s, t_s)

            # 获取该传感器的安全阈值字符串
            safety_limits_str = get_safety_limits_str(t_s)

            # ---- 选取本次迭代对应的角度（循环）----
            angle_key, angle_directive = S1_QUESTION_ANGLES[s1_angle_idx % len(S1_QUESTION_ANGLES)]
            s1_angle_idx += 1
            angle_directive_filled = angle_directive.format(sensor=s_name)

            # ---- 根据角度设定问答指引 ----
            if angle_key == "signal_characteristics":
                a_instruction_s1 = (
                    f"Provide a concise answer (2-3 sentences max) describing: (1) trend is {trend}, "
                    f"(2) noise level is {noise}, (3) change pattern shows {change}. "
                    f"Then explain the alarm status is '{alarm_status}' by EXPLICITLY comparing "
                    f"max ({row.get(t_s+'_max', 0.0):.2f}) and min ({row.get(t_s+'_min', 0.0):.2f}) "
                    f"against the specific safety thresholds ({safety_limits_str}). "
                    f"Use precise numerical comparison logic."
                )
                attr_s1 = "close"
            elif angle_key == "alarm_status":
                a_instruction_s1 = (
                    f"State the alarm status is '{alarm_status}'. MUST perform explicit numerical comparison: "
                    f"compare max ({row.get(t_s+'_max', 0.0):.2f}) and min ({row.get(t_s+'_min', 0.0):.2f}) "
                    f"against the defined safety thresholds ({safety_limits_str}). "
                    f"Show the comparison logic clearly. Keep answer to 1-2 sentences."
                )
                attr_s1 = "close"
            else:  # trend_pattern
                a_instruction_s1 = (
                    f"Concisely describe the {trend} trend (slope={row.get(t_s+'_slope', 0.0):.4f}) "
                    f"and {change} pattern. Keep answer to 1-2 sentences maximum."
                )
                attr_s1 = "close"

            # 区分正负样本的prompt
            sample_type = "POSITIVE (Anomalous)" if s_type == "Anomalous/Fluctuating" else "NEGATIVE (Stable)"

            # ---- 角色多样化（随 angle_idx 轮换）----
            role_s1_pool = [
                "[ROLE: Sensor Data Analyst]",
                "[ROLE: Signal Processing Expert]",
                "[ROLE: Instrumentation Specialist]",
            ]
            role_s1 = role_s1_pool[(s1_angle_idx - 1) % len(role_s1_pool)]

            prompt_s1 = f"""{role_s1}
                You are a precision instrument data reader. Your task is to generate Q&A pairs about time-series signals from a Hydrogen Refueling Station.

                [GROUND TRUTH DATA - FOR ANSWER ONLY]
                - Sensor: {s_name} ({t_s})
                - Sample Type: {sample_type}
                - Stats: Mean={row.get(t_s+'_mean', 0.0):.2f}, Slope={row.get(t_s+'_slope', 0.0):.4f}, Max={row.get(t_s+'_max', 0.0):.2f}, Min={row.get(t_s+'_min', 0.0):.2f}
                - Attributes: Trend=[{trend}], Noise=[{noise}], Change=[{change}], Alarm=[{alarm_status}]
                - Safety Thresholds: {safety_limits_str}

                [QUESTION ANGLE FOR THIS ITEM: {angle_key}]
                {angle_directive_filled}

                [CRITICAL CONSTRAINTS]
                1. QUESTION MUST NOT contain: specific numerical values, alarm status, or attribute labels (trend/noise/change values)
                2. QUESTION should only ask about the sensor in general terms
                3. QUESTION must reflect the specific angle described above
                4. ANSWER must be concise (1-3 sentences), data-driven, and directly address the question
                5. ANSWER should reference specific numerical values to justify conclusions
                6. When explaining alarm status, MUST perform explicit threshold comparison using the provided Safety Thresholds

                [TASK]
                1. Generate a question that specifically addresses the [{angle_key}] angle for {s_name}. End the question with <ts>
                2. {a_instruction_s1}

                [OUTPUT FORMAT]
                [QUESTION] Your generated question here.<ts>
                [ANSWER] Your generated answer here."""

            llm_prompts_to_generate.append(prompt_s1)
            s1_convs.append({
                "stage": "1",
                "attribute": attr_s1,
                "qa_placeholder": len(llm_prompts_to_generate)-1
            })

        # ==========================================
        # --- Stage 2: Causal Reasoning Layer (question_num Questions) ---
        # ==========================================
        # 为每次迭代预定义不同的问题角度，确保问题多样性
        S2_QUESTION_ANGLES = [

            # 角度0：物理/机械因果关系 (Causal mechanism)
            {
                "Linked":       ("causal_mechanism",
                                "Ask why a change in {sa} would lead to a corresponding change in {sb} during normal operation, "
                                "and what physical or mechanical process explains this behavior."),

                "Contradictory":("anomaly_cause",
                                "Ask what abnormal conditions or faults could explain why {sa} and {sb} behave inconsistently "
                                "with expected physical behavior during operation."),

                "Irrelevant":   ("independence_check",
                                "Ask whether {sa} and {sb} are expected to respond independently under normal operation, "
                                "and in what situations they might still appear correlated."),

                "Neutral":      ("trend_comparison",
                                "Ask how the trends of {sa} and {sb} evolve over time during this observation period, "
                                "and whether their behaviors are consistent with expected operation."),
            },

            # 角度1：预测/预警 (Predictive / early-warning)
            {
                "Linked":       ("early_warning",
                                "Ask what kind of change in {sa} should prompt closer monitoring of {sb}, "
                                "and what qualitative signs would indicate increasing operational risk."),

                "Contradictory":("failure_progression",
                                "Ask how an inconsistency between {sa} and {sb} might evolve into a fault condition, "
                                "and what early warning signs should be monitored."),

                "Irrelevant":   ("confounding_risk",
                                "Ask whether a fault in {sa} could be misinterpreted as an issue in {sb}, "
                                "and how an operator could distinguish between the two."),

                "Neutral":      ("deviation_impact",
                                "Ask what operational impact a sustained deviation in {sa} might have on overall system performance, "
                                "even if {sb} appears stable."),
            },

            # 角度2：维护/处置建议 (Maintenance / remediation)
            {
                "Linked":       ("maintenance_action",
                                "Ask what maintenance or inspection actions should be considered if {sa} continues to rise "
                                "while {sb} does not respond as expected."),

                "Contradictory":("corrective_action",
                                "Ask what immediate checks or corrective actions should be taken when {sa} and {sb} show "
                                "conflicting or inconsistent behavior."),

                "Irrelevant":   ("diagnostic_procedure",
                                "Ask how each of {sa} and {sb} should be diagnosed separately to confirm they are operating correctly."),

                "Neutral":      ("monitoring_strategy",
                                "Ask what monitoring approach would best track both {sa} and {sb} during normal standby "
                                "or idle operating conditions."),
            }

        ]

        num_q_s2 = question_num
        used_s2_pairs = set()
        s2_angle_idx = 0  # 依次切换角度

        for q_idx in range(num_q_s2):
            # 统一采样逻辑：通过 while 循环确保拿到【不重复】且【s_a != s_b】的合法对
            s_a, s_b = None, None
            retry = 0
            while retry < 10:
                s_a, s_b, logic_desc, pair_type = select_physics_strategy(
                    row, all_sensors,
                    sensor_metadata=sensor_metadata,
                    sensor_ranges=sensor_ranges,
                    corr_matrix=corr_by_window,
                    window_id=window_id
                )
                pair_key = tuple(sorted([s_a, s_b]))

                # 合法性检查：非自身关系 且 未在此窗口用过
                if s_a != s_b and pair_key not in used_s2_pairs:
                    used_s2_pairs.add(pair_key)
                    break
                retry += 1

            # 如果重试多次仍无法获取合法对（极端情况），则跳过该问题，但通常重试 10 次足够
            if s_a is None or s_a == s_b:
                continue


            s_a_name, s_b_name = SENSOR_NAMES.get(s_a, s_a), SENSOR_NAMES.get(s_b, s_b)

            # 安全提取 logic_desc 字段
            logic_desc_reason = logic_desc.get('reason', '') if isinstance(logic_desc, dict) else ''
            logic_desc_desc = logic_desc.get('desc', '') if isinstance(logic_desc, dict) else ''
            logic_desc_str = logic_desc_reason or logic_desc_desc or 'Unknown relationship'

            # ---- 选取本次迭代对应的角度（循环）----
            angle_slot = S2_QUESTION_ANGLES[s2_angle_idx % len(S2_QUESTION_ANGLES)]
            s2_angle_idx += 1

            # pair_type 可能为 Linked / Contradictory / Irrelevant / Neutral
            effective_type = pair_type if pair_type in angle_slot else "Neutral"
            angle_key, angle_directive = angle_slot[effective_type]

            # 填充传感器名称占位符
            angle_directive_filled = angle_directive.format(sa=s_a_name, sb=s_b_name)

            # ---- 根据 pair_type 设定回答指引 ----
            if pair_type == "Linked":
                a_instruction_s2 = (
                    f"Concisely explain (2-3 sentences max) the thermodynamic or mechanical coupling: {logic_desc_str}. "
                    f"Reference Mean/Slope values to support your explanation. Be direct and avoid redundancy."
                )
                attr_s2 = "open"
            elif pair_type == "Contradictory":
                a_instruction_s2 = (
                    f"Concisely state (2-3 sentences max) the contradiction: {logic_desc_str}. "
                    f"Explain why this violates physical laws. Be direct and avoid redundancy."
                )
                attr_s2 = "open"
            elif pair_type == "Irrelevant":
                a_instruction_s2 = (
                    f"Concisely explain (2-3 sentences max): {logic_desc_str}. "
                    f"Clearly state that these sensors belong to different sub-systems or isolated devices, hence no direct physical coupling is expected."
                    f"Be direct and avoid redundancy."
                )
                attr_s2 = "open"
            else:  # Neutral
                a_instruction_s2 = (
                    f"Concisely explain (2-3 sentences max): {logic_desc_str}. "
                    f"State that while a statistical observation is made, there is no strong physical evidence or pre-defined rule to confirm a causal coupling during this specific period."
                    f"Be direct and avoid redundancy."
                )
                attr_s2 = "open"

            # ---- 角色多样化（随 angle_idx 轮换，避免随机碰撞）----
            role_s2_pool = [
                "[ROLE: Thermodynamics & Fluid Dynamics Engineer]",
                "[ROLE: System Interlocks Expert]",
                "[ROLE: Industrial Root-Cause Analyzer]",
                "[ROLE: Predictive Maintenance Specialist]",
                "[ROLE: Process Safety Engineer]",
            ]
            role_s2 = role_s2_pool[(s2_angle_idx - 1) % len(role_s2_pool)]

            prompt_s2 = f"""{role_s2}
            You are generating a question-and-answer pair about the physical relationships between sensors at a hydrogen refueling station.

            [GROUND TRUTH DATA - FOR ANSWER ONLY]
            - {s_a_name}: Mean={row.get(s_a+'_mean', float('nan')):.2f}, Slope={row.get(s_a+'_slope', float('nan')):.4f}
            - {s_b_name}: Mean={row.get(s_b+'_mean', float('nan')):.2f}, Slope={row.get(s_b+'_slope', float('nan')):.4f}
            - Internal Analysis Result: {pair_type}
            - Physical Reasoning: {logic_desc_reason if logic_desc_reason else 'Unknown'}

            [QUESTION ANGLE FOR THIS ITEM: {angle_key}]
            {angle_directive_filled}

            [CRITICAL CONSTRAINTS]
            1. QUESTION MUST NOT contain: "relationship category", "provided data", "numerical data", "system analysis", or any meta-analysis terms
            2. QUESTION should be natural, as if asked by a field engineer or maintenance technician
            3. QUESTION must use the EXACT sensor names "{s_a_name}" and "{s_b_name}" — NEVER use generic labels like "Sensor A", "Sensor B", "sensorA", or "sensorB"
            4. QUESTION must reflect the specific angle described above — do NOT ask a generic "what is the relationship" question
            5. ANSWER must use the numerical data and physical reasoning to address the specific angle
            6. ANSWER must also use the EXACT sensor names "{s_a_name}" and "{s_b_name}" — NEVER use "Sensor A", "Sensor B", "sensorA", or "sensorB"
            7. ANSWER should be grounded in thermodynamics/fluid mechanics/maintenance principles

            [TASK]
            1. Generate a question that specifically addresses the [{angle_key}] angle for {s_a_name} and {s_b_name}. End the question with <ts>
            2. {a_instruction_s2}

            [OUTPUT FORMAT]
            [QUESTION] Your generated question here.<ts>
            [ANSWER] Your generated answer here."""

            llm_prompts_to_generate.append(prompt_s2)
            s2_convs.append({
                "stage": "2",
                "attribute": attr_s2,
                "qa_placeholder": len(llm_prompts_to_generate)-1,
                "sensor_a_name": s_a_name,
                "sensor_b_name": s_b_name,
            })

        # ==========================================
        # --- Stage 3: System Diagnosis Layer (question_num Questions, 3 distinct strategies) ---
        # ==========================================
        # 预定义 3 种策略，按顺序轮换，确保每个 question_num 内每种策略最多使用一次
        S3_STRATEGIES = ["component_diagnosis", "system_mcq", "counterfactual"]
        contradiction_info = get_stage2_contradiction_info(row)

        num_q_s3 = question_num
        for q_idx in range(num_q_s3):
            # 依次轮换策略，确保 3 个问题使用 3 种不同策略
            strategy = S3_STRATEGIES[q_idx % len(S3_STRATEGIES)]

            if strategy == "component_diagnosis":
                # ===== 策略A：简化的传感器对比诊断（侧重"数值判断"）=====
                q_s3, a_hint_s3, attr_s3 = generate_sensor_comparison_diagnosis(row, contradiction_info)
                role_s3 = random.choice([
                    "[ROLE: Sensor Data Diagnostic Expert]",
                    "[ROLE: Numerical Threshold Analyst]"
                ])
                prompt_s3 = f"""{role_s3}
            You are a sensor diagnostic expert specializing in numerical threshold analysis for Hydrogen Refueling Stations.

            [SENSOR COMPARISON DIAGNOSIS TASK]
            Analyze sensor readings and provide concise health assessment with sensor value comparisons.

            [QUESTION TO ANSWER]
            {q_s3}

            [INSTRUCTIONS]
            1. Generate a concise diagnostic question based on sensor readings.
            2. The [QUESTION] must end with exactly this placeholder: <ts>
            3. Provide an answer in this format: "Metric comparison (e.g., temp_drop=X°C). Fault: [brief diagnosis]. Action: [one-line maintenance]."
            4. Keep answer to 1-2 sentences, focusing on sensor value comparisons and immediate action items.
            5. Use only factual, numerical-based reasoning without speculative causes.

            [OUTPUT FORMAT]
            [QUESTION] Your generated question here.<ts>
            [ANSWER] Your generated answer here."""

            elif strategy == "system_mcq":
                # ===== 策略B：系统级闭口多选题（侧重"决策"）=====
                q_s3, a_hint_s3, attr_s3 = generate_system_level_mcq(row)
                role_s3 = random.choice([
                    "[ROLE: System Safety Officer]",
                    "[ROLE: Operations Decision Maker]"
                ])
                prompt_s3 = f"""{role_s3}
            You are a system-level diagnostic AI responsible for operational decision-making at Hydrogen Refueling Stations.

            [SYSTEM-LEVEL DECISION TASK]
            Based on current sensor data, you must make a decisive judgment about system operational state.

            [QUESTION TO ANSWER]
            {q_s3}

            [INSTRUCTIONS]
            1. Generate a multiple-choice diagnostic question based on the task above.
            2. The [QUESTION] must end with exactly this placeholder: <ts>
            3. Provide an answer that: {a_hint_s3}
            4. Be decisive and clear in your state selection, with strong justification.

            [OUTPUT FORMAT]
            [QUESTION] Your generated question here.<ts>
            [ANSWER] Your generated answer here."""

            else:  # counterfactual
                # ===== 策略C：反事实推理（侧重"物理边界"）=====
                q_s3, a_hint_s3, attr_s3 = generate_counterfactual_reasoning(row)
                role_s3 = random.choice([
                    "[ROLE: Physics-Based Reasoning Expert]",
                    "[ROLE: System Boundary Condition Analyst]"
                ])
                prompt_s3 = f"""{role_s3}
            You are an expert in counterfactual reasoning and physical system boundaries for industrial equipment.

            [COUNTERFACTUAL REASONING TASK]
            Your task is to explore hypothetical scenarios and their physical implications.

            [QUESTION TO ANSWER]
            {q_s3}

            [INSTRUCTIONS]
            1. Generate a thought-provoking counterfactual question based on the task above.
            2. The [QUESTION] must end with exactly this placeholder: <ts>
            3. Provide an answer that: {a_hint_s3}
            4. Demonstrate deep understanding of physical laws and system boundaries.

            [OUTPUT FORMAT]
            [QUESTION] Your generated question here.<ts>
            [ANSWER] Your generated answer here."""

            llm_prompts_to_generate.append(prompt_s3)
            s3_convs.append({
                "stage": "3",
                "attribute": attr_s3,
                "qa_placeholder": len(llm_prompts_to_generate) - 1
            })

        # ==========================================
        # --- 组装标准输出结构（严格一一对应，不取模复用）---
        # ==========================================
        # question_num=3 时，s1/s2/s3 各有 3 个（或更少），逐一配对输出
        # 取三者中实际生成的最小数量，保证每条记录都有完整 S1→S2→S3 链路
        trio_count = min(
            len(s1_convs) if s1_convs else question_num,
            len(s2_convs) if s2_convs else question_num,
            len(s3_convs) if s3_convs else question_num,
        )
        # 如果某个 stage 没有生成足够数量（如 S2 因设备待机全部跳过），退化为取模
        max_convs_count = max(len(s1_convs), len(s2_convs), len(s3_convs))

        for i in range(max_convs_count):
            seq_convs = []
            # 严格索引：只有当该 stage 实际拥有第 i 个时才使用第 i 个，否则复用最后一个
            if s1_convs:
                seq_convs.append(s1_convs[i] if i < len(s1_convs) else s1_convs[-1])
            if s2_convs:
                seq_convs.append(s2_convs[i] if i < len(s2_convs) else s2_convs[-1])
            if s3_convs:
                seq_convs.append(s3_convs[i] if i < len(s3_convs) else s3_convs[-1])

            dataset_skeleton.append({
                "id": str(window_id),
                "name": f"{window_id}.csv",
                "conversations": seq_convs
            })

    return dataset_skeleton, llm_prompts_to_generate


def contains_chinese(text):
    """Check if text contains Chinese characters"""
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            return True
    return False

def _parse_single_conv(raw_llm_out: str, item_id: str, stage: str, garbage_patterns: list):
    """
    解析单条 LLM 输出，提取 question 和 answer。
    返回 (q_part, a_part) 或 (None, None) 如果解析失败或内容不合法。
    """
    q_part = None
    a_part = None

    if "[QUESTION]" in raw_llm_out and "[ANSWER]" in raw_llm_out:
        try:
            q_part = raw_llm_out.split("[QUESTION]")[1].split("[ANSWER]")[0].strip()
            a_part = raw_llm_out.split("[ANSWER]")[1].strip()
        except IndexError:
            pass

    if not q_part or not a_part:
        print(f"WARNING: Skipping malformed response for {item_id}, stage {stage}")
        return None, None

    for pattern in garbage_patterns:
        q_part = q_part.replace(pattern, "").strip()
        a_part = a_part.replace(pattern, "").strip()

    if "<ts>" in a_part:
        a_part = a_part.split("<ts>")[0].strip()

    # 处理问题中的 <ts> 标记：移除所有 <ts>，然后在末尾添加单个 <ts>
    # 这确保每个问题后面只有一个 <ts>
    q_part = re.sub(r'\s*<ts>\s*', ' ', q_part).strip()
    q_part = q_part + " <ts>"


    if any(p in q_part for p in ["Your generated", "[QUESTION]", "[ANSWER]"]):
        print(f"WARNING: Question contains template residue for {item_id}, stage {stage}")
        return None, None
    if any(p in a_part for p in ["Your generated", "[QUESTION]", "[ANSWER]"]):
        print(f"WARNING: Answer contains template residue for {item_id}, stage {stage}")
        return None, None

    if contains_chinese(q_part):
        print(f"WARNING: Question contains Chinese characters for {item_id}, stage {stage}")
        return None, None
    if contains_chinese(a_part):
        print(f"WARNING: Answer contains Chinese characters for {item_id}, stage {stage}")
        return None, None

    if len(q_part) < 10 or len(a_part) < 10:
        print(f"WARNING: Question or answer too short for {item_id}, stage {stage}")
        return None, None

    return q_part, a_part


def parse_and_fill_qa(dataset_skeleton, generated_responses):
    """
    Replaces placeholders with actual LLM generated texts and enforces strict JSON schema.

    保证完整性：每条记录的 conversations 必须包含 stage1、stage2、stage3 各至少一个有效问答。
    如果某个 stage 的 LLM 输出解析失败，则丢弃整条记录（而非只保留部分 stage）。

    为每条问答对分配全局递增的唯一ID，便于数据回溯和去重。
    """
    final_dataset = []
    garbage_patterns = [
        "Your generated question here", "Your generated answer here",
        "[END]", "[END_OF_OUTPUT]", "<|im_end|>", "[ROLE:", "Instruction:", "Output EXACTLY"
    ]
    global_qa_id = 1  # 全局递增ID计数器

    for item in dataset_skeleton:
        # 先按 stage 分组解析
        stage_convs: Dict[str, list] = {"1": [], "2": [], "3": []}

        for conv in item["conversations"]:
            if "qa_placeholder" not in conv:
                continue
            raw_llm_out = generated_responses[conv["qa_placeholder"]]
            stage = str(conv["stage"])

            q_part, a_part = _parse_single_conv(
                raw_llm_out, item["id"], stage, garbage_patterns
            )
            if q_part is None:
                continue  # 该条 LLM 输出解析失败，跳过

            # ---- Stage 2 兜底清理：将 "Sensor A"/"Sensor B" 等通用标签替换为具体传感器名称 ----
            if stage == "2" and conv.get("sensor_a_name") and conv.get("sensor_b_name"):
                sa_name = conv["sensor_a_name"]
                sb_name = conv["sensor_b_name"]
                # 枚举所有可能的通用标签变体（大小写均覆盖）
                generic_replacements = [
                    ("Sensor A", sa_name),
                    ("Sensor B", sb_name),
                    ("sensor A", sa_name),
                    ("sensor B", sb_name),
                    ("sensorA", sa_name),
                    ("sensorB", sb_name),
                    ("SensorA", sa_name),
                    ("SensorB", sb_name),
                    ("sensor_A", sa_name),
                    ("sensor_B", sb_name),
                ]
                for generic, specific in generic_replacements:
                    q_part = q_part.replace(generic, specific)
                    a_part = a_part.replace(generic, specific)

            stage_convs[stage].append({
                "human": {
                    "from": "human",
                    "stage": stage,
                    "attribute": conv["attribute"],
                    "value": q_part,
                },
                "gpt": {
                    "from": "gpt",
                    "value": a_part,
                },
            })

        # 校验：三个 stage 均有至少一个有效解析结果，否则丢弃整条记录
        if not stage_convs["1"] or not stage_convs["2"] or not stage_convs["3"]:
            missing = [s for s in ["1", "2", "3"] if not stage_convs[s]]
            print(f"WARNING: Dropping record {item['id']} — missing valid QA for stage(s): {missing}")
            continue

        # 取每个 stage 的第一个有效结果，组成完整的 S1→S2→S3 链路
        filled_conversations = []
        for stage in ["1", "2", "3"]:
            entry = stage_convs[stage][0]
            filled_conversations.append(entry["human"])
            filled_conversations.append(entry["gpt"])

        # 为每条问答对分配全局递增的唯一ID
        final_dataset.append({
            "id": str(global_qa_id),  # 使用全局递增ID替代window_id
            "source_window_id": item["id"],  # 保留原始window_id用于追踪
            "name": item["name"],
            "conversations": filled_conversations,
        })
        global_qa_id += 1

    return final_dataset

def main():
    print("Building dataset skeleton...")
    skeleton, prompts = build_dataset_skeleton()
    print(f"Total prompts to process: {len(prompts)}")

    if DRYRUN:
        print("DRYRUN is ON. Simulating LLM responses...")
        fake_responses = [f"[QUESTION] Mock question \n<ts>\n[ANSWER] Mock answer for prompt: {p[:30]}..." for p in prompts]
        final_data = parse_and_fill_qa(skeleton, fake_responses)
    else:
        print("Calling Native vLLM for Batch Generation...")
        try:
            # 直接使用原生的 vLLM，抛弃经常报通信错误的 LLMClient 封装
            from vllm import LLM, SamplingParams

            # 初始化模型 (参数可以根据你的显存情况微调)
            llm = LLM(
                model=LOCAL_LLM_PATH,
                trust_remote_code=True,
                gpu_memory_utilization=0.90, # 稍微调低一点防止OOM
                max_model_len=4096 # 设置最大上下文
            )

            # 设置采样参数
            sampling_params = SamplingParams(
                temperature=0.7,
                top_p=0.9,
                max_tokens=512,
                stop=["<|im_end|>"] # 如果是 Qwen 模型，通常使用这个作为停止符
            )

            # 直接把所有 prompt 喂给 vLLM，它在底层会自动做极速 Batch 优化
            print("Starting batch inference...")
            outputs = llm.generate(prompts, sampling_params)

            # 提取生成的文本
            responses = [output.outputs[0].text for output in outputs]

        except ImportError:
            print("Error: vLLM library is not installed. Please pip install vllm.")
            sys.exit(1)
        except Exception as e:
            print(f"An error occurred during vLLM generation: {e}")
            sys.exit(1)

        final_data = parse_and_fill_qa(skeleton, responses)

    print(f"Writing dataset to {OUTPUT_JSONL_PATH}...")
    os.makedirs(os.path.dirname(OUTPUT_JSONL_PATH), exist_ok=True)
    with open(OUTPUT_JSONL_PATH, 'w', encoding='utf-8') as f:
        for entry in final_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print("Done!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='生成氢能站问答对数据集')
    parser.add_argument('--month', type=str, default=None,
                        help='处理月份，如 200002，不指定则使用文件内默认路径')
    args = parser.parse_args()

    if args.month:

        BASE = "dataset/hydrogendatasets"
        corr_dict_path    = f"{BASE}/processed_data{args.month}/corr_dict.pkl"
        FEATURE_CSV_PATH  = f"{BASE}/processed_data{args.month}/master_index_physics_verified.csv"
        OUTPUT_JSONL_PATH = f"{BASE}/llm_dataset/hydrogen_qa_dataset_{args.month}.jsonl"
        corr_by_window    = load_correlation_matrix(corr_dict_path)

    main()

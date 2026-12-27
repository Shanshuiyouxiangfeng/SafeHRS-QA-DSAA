import re
from typing import List, Dict, Optional

from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, f1_score
from difflib import SequenceMatcher

# ── Stage 3（系统推理决策）状态关键词词典 ──────────────────────────────
# 来源：加氢站操作状态语义（Normal / Minor / Severe / Emergency）
SYSTEM_STATE_KEYWORDS: Dict[str, List[str]] = {
    "normal": [
        "Normal Operation", "Normal", "normal operation",
        "all systems within safe limits", "routine monitoring",
        "no anomaly", "no alarm", "safe", "稳定", "正常",
    ],
    "minor": [
        "Minor Degradation", "Minor", "minor degradation",
        "minor deviations", "routine maintenance recommended",
        "one or two sensors", "轻微", "缓解",
    ],
    "severe": [
        "Severe Anomaly", "Severe", "severe anomaly",
        "multiple sensors triggering", "immediate maintenance",
        "严重异常", "严重",
    ],
    "emergency": [
        "Emergency Shutdown", "Emergency", "emergency shutdown",
        "critical safety thresholds exceeded", "emergency stop mandatory",
        "emergency stop", "critical", "紧急", "停机",
    ],
}

# 选项字母正则（匹配 "a)" / "b." / "a. " / "a、" 等格式）
_OPTION_PATTERN = re.compile(r'(?<!\w)([a-dA-D])[).、。]', re.UNICODE)

# ── Stage 1（理解感知）判断词类别词典 ──────────────────────────────────
# 词汇来源：dataset/hydrogendatasets/align/hrs_metric_set.json
# 覆盖：趋势方向 / 变化模式 / 噪声水平 / 告警激活 / 告警正常 六大类
JUDGMENT_KEYWORDS: Dict[str, List[str]] = {
    # 趋势方向-正向
    # hrs_metric_set 压力信号用 "increasing"，温度信号用 "increase"/"keep steady"
    "positive_trend": [
        "increasing", "increase", "rising", "upward", "growing", "rise",
        "ascend", "ascending", "higher", "elevated", "monotonic_increase",
        "spike_up", "step_increase",
        "上升", "增加", "升高", "增大",
    ],
    # 趋势方向-负向
    "negative_trend": [
        "decreasing", "decrease", "falling", "downward", "dropping", "fall",
        "descend", "descending", "lower", "declined",
        "spike_down", "step_decrease",
        "下降", "减少", "降低", "减小",
    ],
    # 趋势方向-稳定
    "stable_trend": [
        "stable", "keep steady", "constant", "flat", "unchanged", "consistent",
        "no significant change", "no change", "stabilized", "maintained",
        "稳定", "平稳", "无变化", "保持",
    ],
    # 变化模式（来自 hrs_metric_set change.attributes）
    "change_pattern": [
        "spike_up", "spike_down", "step_increase", "step_decrease", "oscillation",
        "spike", "step", "fluctuation", "abrupt", "sudden",
        "突变", "脉冲", "阶跃", "振荡",
    ],
    # 噪声-有噪声
    "noisy": [
        "noisy", "noise", "fluctuating", "irregular",
        "噪声", "波动",
    ],
    # 噪声-低噪声
    "quiet": [
        "almost no noise", "no_noise", "smooth", "clean",
        "无噪声", "平滑",
    ],
    # 告警激活（risk_level: high_alarm_risk / high_high_alarm_risk 等）
    "alarm_active": [
        "alarm", "warning", "critical", "abnormal", "fault", "alert",
        "triggered", "exceeded", "violation", "anomaly", "anomalous",
        "high_alarm_risk", "high_high_alarm_risk",
        "low_alarm_risk", "low_low_alarm_risk",
        "high_alarm", "high_high_alarm", "low_alarm", "low_low_alarm",
        "hazard", "overload", "emergency",
        "告警", "报警", "异常", "故障", "超限", "超标",
    ],
    # 告警清除（risk_level: no_risk 等）
    "alarm_clear": [
        "normal", "no alarm", "within threshold", "within limit",
        "no warning", "no fault", "safe", "nominal", "acceptable",
        "no_risk", "no risk", "operational", "normal_operation",
        "正常", "无告警", "在范围内", "未超限", "安全",
    ],
}

def compute_bleu_from_ids(predictions, references):
    """
    Compute BLEU score using str.
    Args:
        predictions (List[str]): Model predicted texts.
        references (List[str]): Reference texts.

    Returns:
        float: BLEU score.
    """
    # Ensure the reference format matches the requirements of corpus_bleu
    predictions = [pred.split() for pred in predictions]
    references = [[ref.split()] for ref in references]
    smooth = SmoothingFunction().method1
    bleu_score = corpus_bleu(references, predictions, smoothing_function=smooth)
    return bleu_score


def compute_rouge_from_ids(predictions, references):
    """
    Compute ROUGE scores using text.
    Args:
        predictions (List[str]): Model predicted texts.
        references (List[str]): Reference texts.

    Returns:
        Dict[str, float]: Contains ROUGE-1, ROUGE-2, and ROUGE-L scores.
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    rouge_scores = {"rouge1": 0, "rouge2": 0, "rougeL": 0}
    count = len(predictions)

    for pred, ref in zip(predictions, references):
        score = scorer.score(pred, ref)
        rouge_scores["rouge1"] += score["rouge1"].fmeasure
        rouge_scores["rouge2"] += score["rouge2"].fmeasure
        rouge_scores["rougeL"] += score["rougeL"].fmeasure

    # Average scores
    return {k: v / count for k, v in rouge_scores.items()}




def open_question_metrics(predictions, references, special_ids=[151643]):
    """
    Compute BLEU and ROUGE scores for open-ended questions.
    Args:
        predictions (List[str]): Model predicted texts.
        references (List[str]): Reference texts.
        special_ids (int): Indices used for padding.

    Returns:
        Dict[str, float]: Contains BLEU and ROUGE scores.
    """
    # Remove padding
    decoded_predictions = []
    decoded_labels = []

    for pred, label in zip(predictions, references):
        pred = [token for token in pred if token not in special_ids]
        label = [token for token in label if token not in special_ids]
        decoded_predictions.append(pred)
        decoded_labels.append(label)

    # Compute BLEU
    bleu_score = compute_bleu_from_ids(predictions, references)

    # Compute ROUGE
    rouge_scores = compute_rouge_from_ids(predictions, references)

    return {"BLEU": bleu_score, **rouge_scores}

def compute_rul(predictions, references):
    """
    Compute RUL (Remaining Useful Life) scores.

    Args:
        predictions (List[str]): Model predicted values.
        references (List[str]): Reference values.

    Returns:
        Dict[str, float]: Contains MAE and RMSE scores.
    """
    # Convert strings to numeric values
    predictions = [float(pred) if pred.replace('.', '', 1).isdigit() else 30 for pred in predictions]
    references = [float(ref) for ref in references]

    # Compute MAE (Mean Absolute Error)
    mae = sum(abs(p - r) for p, r in zip(predictions, references)) / len(predictions)

    # Compute RMSE (Root Mean Squared Error)
    mse = sum((p - r) ** 2 for p, r in zip(predictions, references)) / len(predictions)
    rmse = mse ** 0.5

    return {"MAE": mae, "RMSE": rmse, "MSE": mse}




def closed_question_metrics(predictions, references, special_id=[151643]):
    """
    Compute evaluation metrics for multiple-choice questions: precision, recall, F1 score, and exact match accuracy.

    Args:
        predictions (List[str]): Model predicted answers, single or multiple choices separated by spaces (e.g., 'a b e').
        references (List[str]): Correct answers, single or multiple choices separated by spaces (e.g., 'a b').

    Returns:
        dict: Contains precision, recall, F1, and exact match accuracy.
    """
    tp, fp, fn = 0, 0, 0
    exact_match_count = 0

    for pred, ref in zip(predictions, references):
        # Convert strings to sets
        pred_set = set(pred.split())
        ref_set = set(ref.split())

        # Convert characters in pred_set to lowercase
        pred_set = {token.lower() for token in pred_set}
        # Remove non-option characters from pred_set (only keep a-z)
        pred_set = {token for token in pred_set if token in [
            'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
            'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q',
            'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'
        ]}

        # Compute True Positives, False Positives, False Negatives
        tp += len(pred_set & ref_set)  # Correctly predicted options
        fp += len(pred_set - ref_set)  # Incorrectly predicted options
        fn += len(ref_set - pred_set)  # Missed correct options

        # Exact match check
        if pred_set == ref_set:
            exact_match_count += 1

    # Compute metrics
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    exact_match_accuracy = exact_match_count / len(references) if len(references) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match_accuracy": exact_match_accuracy,
    }

# # Example data
# predictions = ['a', 'a token', 'a', 'a', 'b', 'b', 'a b e', 'b', 'a', 'a', 'a', 'b']
# references = ['a', 'a', 'a', 'c', 'b', 'b', 'a b', 'b', 'a', 'a', 'a', 'b']

# # Call function
# metrics = closed_question_metrics(predictions, references)
# print(metrics)


# ════════════════════════════════════════════════════════════════
#  Stage 1（理解感知）专用指标
#  答案结构：[判断词] + [数值] + [解释]
#  例："keep steady" + "slope of 0.0004" + "no significant change"
# ════════════════════════════════════════════════════════════════

def keyword_accuracy(predictions: List[str], references: List[str]) -> float:
    """
    计算 Stage 1（理解感知）的关键词类别准确率。

    逻辑（以 JUDGMENT_KEYWORDS 中的 8 个类别为准）：
      1. 对每个 (pred, ref) 对，遍历所有类别。
      2. 若 reference 包含某类别的某个关键词，视为一个「待评估实例」。
      3. 若 prediction 也包含该类别的关键词，则计为正确。
      4. 返回：正确实例数 / 总实例数。

    注意：采用「多短语匹配」，多词关键词（如 "almost no noise"）
    优先于单词匹配，避免 "no" 误匹配到 "no alarm" 类别。

    Args:
        predictions: 模型预测文本列表
        references:  参考答案文本列表

    Returns:
        float: 0.0 ~ 1.0 的关键词类别准确率
    """
    correct = 0
    total = 0

    for pred, ref in zip(predictions, references):
        pred_lower = pred.lower()
        ref_lower  = ref.lower()

        for category, keywords in JUDGMENT_KEYWORDS.items():
            # 按关键词长度降序排序，优先匹配多词短语
            sorted_kws = sorted(keywords, key=len, reverse=True)

            ref_has  = any(kw in ref_lower  for kw in sorted_kws)
            if ref_has:
                total += 1
                pred_has = any(kw in pred_lower for kw in sorted_kws)
                if pred_has:
                    correct += 1

    return correct / total if total > 0 else 0.0


def stage1_question_metrics(
    predictions: List[str],
    references: List[str],
    special_ids: List[int] = None,
) -> Dict[str, float]:
    """
    Stage 1（理解感知）综合评价指标。

    = BLEU-4 + ROUGE-1 + ROUGE-2 + ROUGE-L + KeyWord Accuracy

    指标覆盖：
      - BLEU-4        : 短语精确匹配，衡量 "slope of 0.0004" 类数值表达
      - ROUGE-1/2/L   : 关键词覆盖 + 结构匹配，捕捉 "steady/normal" 等判断词
      - keyword_acc   : 判断方向是否正确（核心语义准确性）

    Args:
        predictions : 模型预测文本列表
        references  : 参考答案文本列表
        special_ids : 特殊 token ID（保留参数，与其他指标函数接口一致）

    Returns:
        Dict 包含 BLEU、rouge1、rouge2、rougeL、keyword_accuracy
    """
    bleu   = compute_bleu_from_ids(predictions, references)
    rouge  = compute_rouge_from_ids(predictions, references)
    kw_acc = keyword_accuracy(predictions, references)

    return {
        "BLEU":             bleu,
        "rouge1":           rouge["rouge1"],
        "rouge2":           rouge["rouge2"],
        "rougeL":           rouge["rougeL"],
        "keyword_accuracy": kw_acc,
    }


# ════════════════════════════════════════════════════════════════
#  Stage 3（系统推理决策）专用指标 —— 混合型统一汇报
#
#  两类答案结构：
#    结构A（有选项）："System State: Minor. Justification: ..."
#                    ├─ option_accuracy  : 选项字母是否正确（a/b/c/d）
#                    ├─ state_accuracy   : 状态词是否正确（Normal/Minor/Severe/Emergency）
#                    └─ rougeL           : Justification 部分质量
#    结构B（纯推理）："This scenario violates thermodynamic principles..."
#                    └─ BLEU + rouge1 + rougeL
#
#  统一汇报策略：
#    - option_accuracy / state_accuracy：分母 = 有选项格式的样本数（不被纯推理样本稀释）
#    - rougeL / BLEU / rouge1         ：分母 = 所有样本（覆盖两种结构）
# ════════════════════════════════════════════════════════════════

def _extract_option_letter(text: str) -> Optional[str]:
    """从文本中提取首个选项字母（a/b/c/d），返回小写字母或 None。"""
    m = _OPTION_PATTERN.search(text)
    return m.group(1).lower() if m else None


def _extract_system_state(text: str) -> Optional[str]:
    """
    从文本中匹配 SYSTEM_STATE_KEYWORDS 中的状态类别。
    返回匹配的类别名（normal/minor/severe/emergency），或 None。
    长词优先，避免误匹配。
    """
    text_lower = text.lower()
    for state, keywords in SYSTEM_STATE_KEYWORDS.items():
        sorted_kws = sorted(keywords, key=len, reverse=True)
        if any(kw.lower() in text_lower for kw in sorted_kws):
            return state
    return None


def extract_option_letter(text: str) -> Optional[str]:
    """Public, stable wrapper for structured prediction export."""
    return _extract_option_letter(text)


def extract_system_state(text: str) -> Optional[str]:
    """Public, stable wrapper for structured prediction export."""
    return _extract_system_state(text)




def stage3_question_metrics(
    predictions: List[str],
    references: List[str],
    special_ids: List[int] = None,
) -> Dict[str, float]:
    """
    Stage 3（系统推理决策）综合评价指标 —— 统一汇报。

    指标说明：
      option_accuracy  (有选项样本均值) : 选项字母是否选对
      state_accuracy   (有选项样本均值) : 系统状态词是否正确（Normal/Minor/Severe/Emergency）
      rougeL           (全部样本均值)   : 推理内容 / Justification 质量
      BLEU             (全部样本均值)   : 精确短语匹配
      rouge1           (全部样本均值)   : 关键词覆盖

    统一汇报优势：
      - 固定键名方便跨模型比较
      - option_accuracy 分母只算有选项样本，不被纯推理样本的0值稀释

    Args:
        predictions : 模型预测文本列表
        references  : 参考答案文本列表
        special_ids : 保留参数，接口兼容

    Returns:
        Dict 包含 option_accuracy、state_accuracy、rougeL、BLEU、rouge1
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=False)

    # 累计统计
    option_correct, option_total = 0, 0
    state_correct,  state_total  = 0, 0
    rouge1_sum, rougeL_sum = 0.0, 0.0
    n = len(predictions)

    for pred, ref in zip(predictions, references):
        # ── ROUGE（所有样本）────────────────────────────────────
        sc = scorer.score(ref, pred)
        rouge1_sum += sc["rouge1"].fmeasure
        rougeL_sum += sc["rougeL"].fmeasure

        # ── 判断是否有选项格式 ───────────────────────────────────
        ref_option = _extract_option_letter(ref)
        if ref_option is not None:
            # 有选项 → 计算 option_accuracy & state_accuracy
            option_total += 1
            pred_option = _extract_option_letter(pred)
            if pred_option == ref_option:
                option_correct += 1

            # 状态词匹配
            ref_state  = _extract_system_state(ref)
            pred_state = _extract_system_state(pred)
            if ref_state is not None:
                state_total += 1
                if pred_state == ref_state:
                    state_correct += 1

    # ── BLEU（所有样本）─────────────────────────────────────────
    bleu = compute_bleu_from_ids(predictions, references)

    return {
        "option_accuracy": option_correct / option_total if option_total > 0 else 0.0,
        "state_accuracy":  state_correct  / state_total  if state_total  > 0 else 0.0,
        "rougeL":          rougeL_sum / n if n > 0 else 0.0,
        "rouge1":          rouge1_sum / n if n > 0 else 0.0,
        "BLEU":            bleu,
    }

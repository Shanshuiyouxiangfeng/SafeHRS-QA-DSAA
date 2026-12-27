import json
import random
import requests
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from tqdm import tqdm
from json_repair import repair_json

# # ================= 配置区域 =================
CSV_INPUT = 'dataset/hydrogendatasets/processed_data200001/master_index_physics_verified.csv'
JSONL_INPUT = f'dataset/hydrogendatasets/llm_dataset/hydrogen_qa_dataset.jsonl'
OUTPUT_FILE = "dataset/hydrogendatasets/llm_dataset/evolved_safehrs_dataset.jsonl"


# vLLM 服务端点 (对应你的两块 4090)
ENDPOINTS = ["http://localhost:8000/v1", "http://localhost:8001/v1"]
MODEL_NAME = "LLM/Qwen2.5-7B-Instruct" # 或者是你加载的具体模型名





# 物理规则硬约束
PHYSICAL_RULES = """
[PHYSICAL LAWS]
1. Pressure Gradient: Intake Pressure (p_in) < Stage 1 (p1) < Stage 2 (p2).
2. Thermodynamics: Pressure rise must lead to temperature rise.
3. Cooling: Pre-cooling temp > Post-cooling temp (e.g., t_in_pre > t_in_post).
4. Source-Sink: p2 must be > Tank Pressure for active filling.
"""

# ================= 核心逻辑类 =================

class SafeHRSEvolEngine:
    @staticmethod
    def get_sensor_context(window_id, df_features):
        """从 CSV 提取当前窗口的所有传感器特征"""
        if window_id not in df_features.index:
            return "No sensor data."
        row = df_features.loc[window_id]
        context_parts = []
        for col in df_features.columns:
            if any(suffix in col for suffix in ['_mean', '_slope', '_min', '_max']):
                val = row[col]
                # 对斜率等微小数值使用科学计数法，其余保留两位小数
                fmt_val = f"{val:.4e}" if abs(val) < 0.01 and val != 0 else f"{val:.2f}"
                context_parts.append(f"{col}: {fmt_val}")

        status = f"System Status: {'Running' if row.get('is_running_nominal', False) else 'Standby'}"
        return f"{status} | " + " | ".join(context_parts)

    @staticmethod
    def build_prompt(stage, original_qa, context, is_running):
        """根据不同阶段构建增强型 Prompt"""

        # Stage 1: 感知层禁忌
        if stage == "1":
            instruction = (
                "TASK: Refine Stage 1 (Perception). \n"
                "- QUESTION: Describe the visual trend/pattern. DO NOT mention statistics like 'mean', 'slope', 'max', or numeric values.\n"
                "- ANSWER: Use context values to justify. Include 'Safety Margin' calculation."
            )
            json_format = '{"question": "...", "answer": "..."}'

        # Stage 2: 因果层虚拟推理
        elif stage == "2":
            mode = "Running" if is_running else "Standby"
            instruction = (
                f"TASK: Refine Stage 2 (Causality). Current Mode: {mode}.\n"
                "- STANDBY RULE: DO NOT say 'causality cannot be analyzed'. \n"
                "- Perform 'Hypothetical Reasoning': If a sensor fluctuated, how would others change based on Physical Laws?\n"
                "- Ensure answer aligns with P_in < P1 < P2."
            )
            json_format = '{"question": "...", "answer": "..."}'

        # Stage 3: 决策层三段式 + MCQ 强制字段
        else:
            instruction = (
                "TASK: Refine Stage 3 (Decision). \n"
                "- MCQ RULE: If the original question has options (a, b, c, d), you MUST fill the 'selected_option' field.\n"
                "- STRUCTURE: Split the answer into 'judgment', 'risk', and 'action' fields."
            )
            json_format = (
                '{"question": "...", "selected_option": "Option X) Content", '
                '"judgment": "...", "risk": "...", "action": "..."}'
            )

        return f"""
        {PHYSICAL_RULES}
        [SYSTEM CONTEXT]
        {context}

        [ORIGINAL Q&A]
        {original_qa}

        [DIRECTIVE]
        {instruction}
        - Keep original intent and sensor focus.
        - Correct physical errors. Expert-like tone.
        - Question must end with ' <ts>'.

        Respond ONLY in JSON format: {json_format}
        """

 # ================= 校验与拼接逻辑 =================

def extract_system_state(answer_text):
    """从答案中提取System State值"""
    import re
    match = re.search(r'System State:\s*([a-d]\)|[A-Za-z\s]+)', answer_text, re.IGNORECASE)
    if match:
        state_text = match.group(1).strip()
        return state_text
    return None

def map_state_to_option(state_text):
    """将System State映射到选项"""
    if not state_text:
        return None

    state_lower = state_text.lower()

    # 映射关系
    if 'normal' in state_lower and 'operation' in state_lower:
        return "a) Normal Operation - All systems within safe limits, routine monitoring sufficient"
    elif 'minor' in state_lower:
        return "b) Minor Anomaly - One or two sensors showing minor deviations, routine maintenance recommended"
    elif 'severe' in state_lower:
        return "c) Severe Anomaly - Multiple sensors triggering alarms, immediate maintenance required"
    elif 'emergency' in state_lower or 'shutdown' in state_lower:
        return "d) Emergency Shutdown - Critical safety thresholds exceeded, emergency stop mandatory"

    return None

def hard_validator(stage, question, answer):
     """硬性拦截拦截不合格的生成结果"""
     if stage == "1":
         forbidden = ['mean', 'slope', 'max', 'min', 'value', '0.', '1.']
         if any(w in question.lower() for w in forbidden):
             return False

     if stage == "2":
         useless = ['cannot be analyzed', 'no strong physical evidence', 'no pre-defined rule']
         if any(p in answer.lower() for p in useless):
             return False

     if stage == "3":
         # Stage 3的校验宽松一些，只需要有答案内容即可
         if not answer or len(answer.strip()) < 10:
             return False

     return True

def call_vllm_balanced(prompt):
    """负载均衡调用"""
    endpoint = random.choice(ENDPOINTS)
    try:
        response = requests.post(
            f"{endpoint}/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "response_format": {"type": "json_object"}
            },
            timeout=45
        )
        content = response.json()['choices'][0]['message']['content']
        return json.loads(repair_json(content))
    except:
        return None

# ================= 核心处理函数 =================

def process_item(item, df_features):
    window_id = int(item['source_window_id'])
    row = df_features.loc[window_id]
    context = SafeHRSEvolEngine.get_sensor_context(window_id, df_features)
    is_running = row.get('is_running_nominal', False)

    new_conversations = []
    for i in range(0, len(item['conversations']), 2):
        h_turn = item['conversations'][i]
        g_turn = item['conversations'][i+1]
        stage = str(h_turn.get('stage', '1'))

        # 构造 Prompt 并重试生成
        final_h, final_g = h_turn, g_turn
        prompt = SafeHRSEvolEngine.build_prompt(stage, f"Q: {h_turn['value']} A: {g_turn['value']}", context, is_running)

        for _ in range(3): # 最大尝试 3 次
            res = call_vllm_balanced(prompt)
            if not res: continue

            # 对 Stage 3 进行字段拼接
            if stage == "3":
                # 检查问题是否是选择题（包含 a) b) c) d) 等选项）
                question_text = res.get('question', '').lower()
                is_multiple_choice = any(f"{opt_letter})" in question_text for opt_letter in ['a', 'b', 'c', 'd', 'e', 'f'])

                # 检查是否有完整的Stage 3格式字段
                has_stage3_format = all(key in res for key in ['selected_option', 'judgment', 'risk', 'action'])

                if has_stage3_format:
                    # 如果有完整的Stage 3格式，按照新格式拼接
                    opt = res.get("selected_option", "").strip()
                    ans_str = ""
                    print("2")
                    # 如果是选择题，先给出所选选项
                    if is_multiple_choice and opt and opt.lower() != "none":
                        ans_str += f"Selected Option: {opt}\n\n"

                    # 然后给出分析说明
                    ans_str += f"[Numerical Judgment]: {res.get('judgment', '')}\n"
                    ans_str += f"[Risk Assessment]: {res.get('risk', '')}\n"
                    ans_str += f"[Action]: {res.get('action', '')}"
                    res['answer'] = ans_str
                else:
                    # 如果没有完整的Stage 3格式，尝试从答案中提取System State并映射到选项
                    original_answer = res.get('answer', '')
                    if is_multiple_choice:
                        print("1. Detected multiple-choice question but missing structured fields. Attempting to extract System State for mapping...")
                        # 提取System State
                        system_state = extract_system_state(original_answer)
                        # 映射到选项
                        mapped_option = map_state_to_option(system_state)

                        if mapped_option:
                            # 在答案前添加映射的选项
                            res['answer'] = f"{mapped_option}\n\n{original_answer}"
                        else:
                            res['answer'] = original_answer
                    else:
                        res['answer'] = original_answer

            # 质量校验
            if hard_validator(stage, res.get('question', ''), res.get('answer', '')):
                final_h = {
                    "from": "human", "stage": stage,
                    "attribute": h_turn.get('attribute', 'open'),
                    "value": res['question']
                }
                final_g = {"from": "gpt", "value": res['answer']}
                break

        new_conversations.extend([final_h, final_g])

    return {
        "id": item['id'],
        "source_window_id": str(window_id),
        "name": item['name'],
        "conversations": new_conversations
    }

# ================= 主程序 =================

def main():
    print("Loading data...")
    df_features = pd.read_csv(CSV_INPUT).set_index('window_id')
    with open(JSONL_INPUT, 'r', encoding='utf-8') as f:
        seeds = [json.loads(line) for line in f]

    print(f"Starting refinement on 2 GPUs. Total items: {len(seeds)}")

    # 根据 4090 的显存和核心，建议 8-12 进程
    with ProcessPoolExecutor(max_workers=10) as executor:
        # 使用列表封装 df_features 以满足 map 传参要求
        results = list(tqdm(
            executor.map(process_item, seeds, [df_features]*len(seeds)),
            total=len(seeds)
        ))

    print(f"Saving to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Evolution Complete!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='提升问答对数据集质量')
    parser.add_argument('--month', type=str, default=None,
                        help='处理月份，如 200002，不指定则使用文件内默认路径')
    args = parser.parse_args()

    if args.month:
        BASE = "dataset/hydrogendatasets"
        CSV_INPUT   = f"{BASE}/processed_data{args.month}/master_index_physics_verified.csv"
        JSONL_INPUT = f"{BASE}/llm_dataset/hydrogen_qa_dataset_{args.month}.jsonl"
        OUTPUT_FILE = f"{BASE}/llm_dataset/evolved_safehrs_dataset_{args.month}.jsonl"

    main()

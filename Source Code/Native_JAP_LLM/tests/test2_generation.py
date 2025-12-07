import os
import json
from typing import Dict, Any, List
from core.api_client import call_chat_model, get_api_key_from_env
from core.utils import read_jsonl, write_jsonl
from core.judge import build_judge_messages_for_test2, call_judge


def build_messages_for_test2(sample_spec: Dict[str, Any]) -> List[Dict[str, str]]:
    instr = sample_spec.get("instruction_ja", "")
    constraints = sample_spec.get("constraints", {})

    system_prompt = (
        "あなたは日本語教師です。指定された条件に従って、日本語学習者向けの問題と模範解答を作成してください。"
    )

    user_content = f"""
指示：
{instr}

制約：
{constraints}

出力フォーマットは必ず次のJSONのみとしてください：
{{
  "question": "<問題文>",
  "choices": ["<選択肢1>", "<選択肢2>", ...],
  "correct_choice_index": <0からn-1の整数>,
  "explanation": "<正解の理由を簡潔に説明>"
}}
"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def calc_weighted_score(scores: Dict[str, Any], dim_weights: Dict[str, float]) -> float:
    total = 0.0
    for k, w in dim_weights.items():
        v = scores.get(k, 0)
        if isinstance(v, (int, float)):
            total += w * v
    return total


def run_test2(models_cfg: Dict[str, Any],
              eval_cfg: Dict[str, Any],
              data_path: str,
              output_dir: str) -> Dict[str, Any]:

    os.makedirs(output_dir, exist_ok=True)

    judge_cfg = models_cfg["judge_model"]
    default_dim_weights = eval_cfg["tests"]["test2_generation"]["default_dimension_weights"]

    summary = {}

    for model in models_cfg["models_under_test"]:
        model_id = model["id"]
        api_key = get_api_key_from_env(model["api_key_env"])

        out_path_gen = os.path.join(output_dir, f"{model_id}_test2_gen_raw.jsonl")
        out_path_scored = os.path.join(output_dir, f"{model_id}_test2_scored.jsonl")

        gen_items = []
        scored_items = []

        for sample in read_jsonl(data_path):
            sid = sample["id"]
            messages = build_messages_for_test2(sample)

            answer_text, in_tok, out_tok, latency = call_chat_model(
                base_url=model["base_url"],
                api_key=api_key,
                model_name=model["name"],
                messages=messages,
                temperature=0.5,
                max_tokens=512,
            )

            # 解析模型生成的题目JSON
            try:
                gen_json = json.loads(answer_text)
            except json.JSONDecodeError:
                gen_json = {"parse_error": True, "raw": answer_text}

            gen_items.append({
                "id": sid,
                "spec": sample,
                "model_id": model_id,
                "generated": gen_json,
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "latency": latency,
                }
            })

            # 调用评委模型打分
            judge_messages = build_judge_messages_for_test2(sample, gen_json)
            judge_scores = call_judge(judge_cfg, judge_messages, temperature=0.0, max_tokens=512)

            # 维度权重：优先用样本里的 evaluation_weights，否则用默认
            dim_weights = sample.get("evaluation_weights", default_dim_weights)
            overall_score = calc_weighted_score(judge_scores, dim_weights)

            scored_items.append({
                "id": sid,
                "model_id": model_id,
                "scores": judge_scores,
                "dimension_weights": dim_weights,
                "overall_score": overall_score,
            })

        write_jsonl(out_path_gen, gen_items)
        write_jsonl(out_path_scored, scored_items)

        # 汇总平均分
        valid_scores = [i["overall_score"] for i in scored_items if not i["scores"].get("parse_error")]
        avg_score = sum(valid_scores) / max(1, len(valid_scores))

        summary[model_id] = {
            "num_samples": len(scored_items),
            "avg_overall_score": avg_score,
        }

    return summary

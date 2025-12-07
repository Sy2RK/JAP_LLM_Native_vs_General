import os
import json
from typing import Dict, Any, List
from core.api_client import call_chat_model, get_api_key_from_env
from core.utils import read_jsonl, write_jsonl
from core.judge import build_judge_messages_for_test3, call_judge


def build_messages_for_test3(sample: Dict[str, Any]) -> List[Dict[str, str]]:
    system_prompt = (
        "あなたは日本語試験の問題をチェックする校正者です。"
        "問題文と模範解答に含まれる誤りを指摘し、修正版を提案してください。"
    )

    user_content = f"""
次の問題文と解答には、0個以上の誤りが含まれています。
誤りがあれば、その箇所と理由を説明し、修正案を提示してください。
誤りがなければ、その旨を明示してください。

元の問題文：
{sample.get("question_with_error_ja", "")}

元の解答：
{sample.get("answer_with_error_ja", "")}

出力フォーマットは必ず次のJSONのみとしてください：
{{
  "has_error": true/false,
  "error_points": [
    {{
      "location": "question/answer",
      "original_text": "<誤っている部分>",
      "reason": "<なぜ誤りかを日本語で説明>",
      "suggested_fix": "<修正案>"
    }}
  ],
  "corrected_question": "<修正後の問題文（元と同じであればそのまま)>",
  "corrected_answer": "<修正後の模範解答（元と同じであればそのまま)>"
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


def run_test3(models_cfg: Dict[str, Any],
              eval_cfg: Dict[str, Any],
              data_path: str,
              output_dir: str) -> Dict[str, Any]:

    os.makedirs(output_dir, exist_ok=True)

    judge_cfg = models_cfg["judge_model"]
    default_dim_weights = eval_cfg["tests"]["test3_correction"]["default_dimension_weights"]

    summary = {}

    for model in models_cfg["models_under_test"]:
        model_id = model["id"]
        api_key = get_api_key_from_env(model["api_key_env"])

        out_path_corr = os.path.join(output_dir, f"{model_id}_test3_corr_raw.jsonl")
        out_path_scored = os.path.join(output_dir, f"{model_id}_test3_scored.jsonl")

        corr_items = []
        scored_items = []

        for sample in read_jsonl(data_path):
            sid = sample["id"]
            messages = build_messages_for_test3(sample)

            answer_text, in_tok, out_tok, latency = call_chat_model(
                base_url=model["base_url"],
                api_key=api_key,
                model_name=model["name"],
                messages=messages,
                temperature=0.2,
                max_tokens=512,
            )

            try:
                corr_json = json.loads(answer_text)
            except json.JSONDecodeError:
                corr_json = {"parse_error": True, "raw": answer_text}

            corr_items.append({
                "id": sid,
                "sample": sample,
                "model_id": model_id,
                "correction": corr_json,
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "latency": latency,
                }
            })

            judge_messages = build_judge_messages_for_test3(sample, corr_json)
            judge_scores = call_judge(judge_cfg, judge_messages, temperature=0.0, max_tokens=512)

            dim_weights = default_dim_weights  # 简化：可以也从sample里读
            overall_score = calc_weighted_score(judge_scores, dim_weights)

            scored_items.append({
                "id": sid,
                "model_id": model_id,
                "scores": judge_scores,
                "dimension_weights": dim_weights,
                "overall_score": overall_score,
            })

        write_jsonl(out_path_corr, corr_items)
        write_jsonl(out_path_scored, scored_items)

        valid_scores = [i["overall_score"] for i in scored_items if not i["scores"].get("parse_error")]
        avg_score = sum(valid_scores) / max(1, len(valid_scores))

        summary[model_id] = {
            "num_samples": len(scored_items),
            "avg_overall_score": avg_score,
        }

    return summary

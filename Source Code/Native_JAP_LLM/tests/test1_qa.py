import os
from typing import Dict, Any, List
from core.api_client import call_chat_model, get_api_key_from_env
from core.utils import read_jsonl, write_jsonl

def build_messages_for_test1(question_ja: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "あなたは日本語教師です。指示に従って、日本語で簡潔に回答してください。",
        },
        {
            "role": "user",
            "content": f"問題：{question_ja}\n日本語で答えてください。",
        },
    ]


def run_test1(models_cfg: Dict[str, Any], data_path: str, output_dir: str) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)

    results_summary = {}

    for model in models_cfg["models_under_test"]:
        model_id = model["id"]
        api_key = get_api_key_from_env(model["api_key_env"])
        out_path = os.path.join(output_dir, f"{model_id}_test1_qa.jsonl")

        out_items = []
        for sample in read_jsonl(data_path):
            qid = sample["id"]
            question_ja = sample["question_ja"]

            messages = build_messages_for_test1(question_ja)
            answer, in_tok, out_tok, latency = call_chat_model(
                base_url=model["base_url"],
                api_key=api_key,
                model_name=model["name"],
                messages=messages,
                temperature=0.2,
                max_tokens=256,
            )

            out_items.append({
                "id": qid,
                "question_ja": question_ja,
                "reference_answer_ja": sample.get("reference_answer_ja", ""),
                "model_id": model_id,
                "model_answer_ja": answer,
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "latency": latency,
                }
            })

        write_jsonl(out_path, out_items)

        # 这里只先返回一些统计占位，后续你可以加自动打分
        results_summary[model_id] = {
            "num_samples": len(out_items),
            "avg_latency": sum(i["usage"]["latency"] for i in out_items) / max(1, len(out_items)),
        }

    return results_summary

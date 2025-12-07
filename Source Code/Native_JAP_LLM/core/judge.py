from typing import Dict, Any
from .api_client import call_chat_model, get_api_key_from_env


def build_judge_messages_for_test2(sample_spec: Dict[str, Any], model_output: Dict[str, Any]) -> list:
    """
    根据 测试项2 的样本 + 模型输出 构造评委的 messages
    这里只写一个简单版本，后续你可以按之前设计完善 rubric。
    """
    system_prompt = (
        "あなたは日本語教育の専門家であり、問題作成を評価する厳格な採点者です。\n"
        "与えられた「タスク指示」と「モデルが作成した問題と解答」を、\n"
        "correctness, coverage, difficulty_fit, language_quality の4つの観点から0〜10点で評価し、"
        "JSONのみで出力してください。"
    )

    user_content = f"""
タスクの指示：
{sample_spec.get("instruction_ja", "")}

制約：
{sample_spec.get("constraints", {})}

モデルが作成した問題と解答：
{model_output}
"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def build_judge_messages_for_test3(sample_spec: Dict[str, Any], model_output: Dict[str, Any]) -> list:
    """
    测试项3纠错用的评审消息构造。
    """
    system_prompt = (
        "あなたは日本語教育の専門家であり、試験問題の校正を評価する厳格な採点者です。\n"
        "元の問題・解答とモデルによる修正版を比較し、"
        "correction_accuracy, error_detection, language_quality の3つの観点から0〜10点で評価し、"
        "JSONのみで出力してください。"
    )

    user_content = f"""
元の問題文：
{sample_spec.get("question_with_error_ja", "")}

元の解答：
{sample_spec.get("answer_with_error_ja", "")}

モデルの修正版：
{model_output}

参考修正版（あれば）：
{{
  "gold_question": "{sample_spec.get("gold_corrected_question_ja", "")}",
  "gold_answer": "{sample_spec.get("gold_corrected_answer_ja", "")}"
}}
"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def call_judge(
        judge_cfg: Dict[str, Any],
        messages: list,
        temperature: float = 0.0,
        max_tokens: int = 512,
) -> Dict[str, Any]:
    """
    调用评估模型，返回解析后的评分 dict。
    你需要确保评估模型输出的是一个JSON字符串。
    """
    api_key = get_api_key_from_env(judge_cfg["api_key_env"])
    answer_text, in_tok, out_tok, latency = call_chat_model(
        base_url=judge_cfg["base_url"],
        api_key=api_key,
        model_name=judge_cfg["name"],
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # 期望answer_text是 JSON 字符串
    import json
    try:
        scores = json.loads(answer_text)
    except json.JSONDecodeError:
        # 可以做更稳健的错误处理，这里先简单返回一个标记
        scores = {"parse_error": True, "raw": answer_text}

    scores["_usage"] = {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency": latency,
    }
    return scores

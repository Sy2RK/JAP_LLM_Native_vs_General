import os
import time
import requests
from typing import List, Dict, Any, Tuple

class APIError(Exception):
    pass


def call_chat_model(
        base_url: str,
        api_key: str,
        model_name: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
        extra_params: Dict[str, Any] = None,
) -> Tuple[str, int, int, float]:
    """
    返回: (answer_text, input_tokens, output_tokens, latency_seconds)

    注意:
    - 这里没有严格计算token数，因为不同服务提供方式不同。
      你可以后续根据实际API响应结构来更新。
    """
    if extra_params is None:
        extra_params = {}

    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    payload.update(extra_params)

    t0 = time.time()
    resp = requests.post(url, json=payload, headers=headers, timeout=60)
    latency = time.time() - t0

    if resp.status_code != 200:
        raise APIError(f"API error {resp.status_code}: {resp.text}")

    data = resp.json()
    # OpenAI 风格
    answer = data["choices"][0]["message"]["content"]

    # 简单占位：真实 token 数可以从 data["usage"] 里拿（如果 provider 提供）
    input_tokens = data.get("usage", {}).get("prompt_tokens", -1)
    output_tokens = data.get("usage", {}).get("completion_tokens", -1)

    return answer, input_tokens, output_tokens, latency


def get_api_key_from_env(env_name: str) -> str:
    key = os.getenv(env_name)
    if not key:
        raise RuntimeError(f"Environment variable {env_name} not set")
    return key

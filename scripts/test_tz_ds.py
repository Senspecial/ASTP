"""One-shot connectivity smoke test for the self-hosted DeepSeek-V4-Flash service.

Usage:
    python scripts/test_tz_ds.py

Prints the full completion JSON on success. Delete this file after verification.
"""
from openai import OpenAI


def get_response():
    # 控制是否开启流式
    enable_stream = False
    client = OpenAI(
        api_key='empty',
        # base_url 中的 ip 端口替换为实际的 infer proxy 服务实例 ip 端口
        base_url="http://29.160.160.13:8000/openapi",
    )
    completion = client.chat.completions.create(
        model="tz-ds-v4",  # 此处为模型服务组名称
        stream=enable_stream,
        stream_options={"include_usage": True} if enable_stream else None,
        max_tokens=3000,
        messages=[
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': '你是谁？'},
        ],
        extra_body={"top_k": 50, "repetition_penalty": 1.05},
        extra_headers={"header_key_1": "header_value_1"},
    )

    if enable_stream:
        for chunk in completion:
            print(chunk.model_dump_json())
    else:
        print(completion.model_dump_json())


if __name__ == '__main__':
    get_response()

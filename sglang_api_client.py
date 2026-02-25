# sglang_api_client.py

import openai
import asyncio

# 配置客户端
client = openai.OpenAI(
    base_url="http://localhost:30000/v1",
    api_key="xxx"  # SGLang 不需要真实 API key
)

MODEL_NAME = "DeepSeek-R1-Distill-Qwen-1.5B"

def sync_chat_completion():
    """同步聊天完成"""
    print("=== 同步请求示例 ===")
    
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "你是一个乐于助人的 AI 助手。"},
            {"role": "user", "content": "请介绍 SGLang 框架的主要优势，特别是 RadixAttention 技术。"}
        ],
        max_tokens=1024,
        temperature=0.8,
        top_p=0.95
    )
    
    print(f"Response: {completion.choices[0].message.content}")
    print(f"Usage: {completion.usage}")


async def async_chat_completion():
    """异步聊天完成"""
    print("=== 异步请求示例 ===")
    
    async_client = openai.AsyncOpenAI(
        base_url="http://localhost:30000/v1",
        api_key="EMPTY"
    )
    
    completion = await async_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": "用 Python 实现一个简单的神经网络类。"}
        ],
        max_tokens=1024,
        temperature=0.6
    )
    
    print(f"Async Response: {completion.choices[0].message.content}")
    
    
if __name__ == "__main__":
    # 同步请求
    sync_chat_completion()
    
    # 异步请求
    asyncio.run(async_chat_completion())

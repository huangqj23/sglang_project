# sglang_offline_infer.py

import sglang as sgl

def main():
    # 初始化引擎
    engine = sgl.Engine(
        model_path="/root/deepseek/workspace/model/DeepSeek-R1-Distill-Qwen-1.5B",
        tp_size=1,
        mem_fraction_static=0.9,
        max_prefill_tokens=8192,
        trust_remote_code=True
    )

    # 生成文本
    prompts = [
        "请详细推导 x^2 - 5x + 6 = 0 的解。",
        "用 Python 实现快速排序算法。",
        "解释什么是 RadixAttention 技术。"
    ]

    # 批量生成
    results = engine.generate(
        prompts,
        sampling_params={
            "temperature": 0.8,
            "top_p": 0.95,
            "max_new_tokens": 256,
            "stop": ["<|im_end|>"]
        }
    )

    # 输出结果
    for i, result in enumerate(results):
        print(f"Prompt {i+1}: {prompts[i]}")
        print(f"Response: {result['text']}\n")
        print("-" * 50)

    # 关闭引擎
    engine.shutdown()

if __name__ == '__main__':
    main()

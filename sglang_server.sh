#!/bin/bash

MODEL_PATH="/root/deepseek/workspace/model/DeepSeek-R1-Distill-Qwen-1.5B"
HOST="0.0.0.0"
PORT=30000

python -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --tp-size 1 \
    --mem-fraction-static 0.85 \
    --max-running-requests 100 \
    --chunked-prefill-size 8192 \
    --enable-torch-compile \
    --log-level info


# 笔记：基于SGLang部署模型服务
> 资料来源：唐国梁Tommy 课程内容
> 官方资源：
> - 项目地址：https://github.com/sgl-project/sglang
> - 文档地址：https://docs.sglang.ai/

---
## 1 SGLang 简介
SGLang是面向大语言模型、视觉语言模型的高性能推理服务框架，通过后端运行时与前端语言的协同设计，实现模型交互的高性能、高可控性。

### 1.1 核心技术
SGLang的性能优势来源于三大核心技术：
#### （1）RadixAttention（基数注意力机制）
- **解决问题**：传统KV Cache管理无法利用共享前缀，存在内存浪费、重复计算问题
- **实现方案**：构建前缀树结构管理KV Cache，实现智能前缀缓存
- **核心优势**：
  ✅ 多请求前缀共享，避免重复计算与存储
  ✅ 大幅降低KV Cache内存占用
  ✅ 相同前缀请求可跳过前缀重计算，推理速度提升
  ✅ 适配多轮对话、复杂提示词场景
#### （2）零开销批处理调度器
- **解决问题**：传统调度器批处理管理开销大，拉低整体性能
- **实现方案**：实现CPU侧零开销调度器，优化批处理创建、执行、销毁全流程
- **核心优势**：
  ✅ 支持连续批处理，请求可动态加入/移出，保持GPU高利用率
  ✅ 基于请求特性、资源状态智能调度
  ✅ 调度开销极低，降低请求等待延迟
#### （3）多种高级优化技术
- Prefill-Decode阶段分离，分别优化两个阶段处理效率
- 支持推测解码，通过草稿模型加速生成
- 分块预填充，长序列分块处理避免OOM
- 多并行策略：张量并行、流水线并行、专家并行
- 多量化支持：FP8/INT4/AWQ/GPTQ等

### 1.2 为什么选择SGLang？
| 优势点 | 说明 |
| --- | --- |
| 卓越性能 | RadixAttention+零开销调度器，在多轮对话、复杂提示场景下性能提升显著 |
| 灵活前端接口 | 提供直观编程接口，支持链式生成、高级提示词、控制流、多模态输入 |
| 广泛模型适配 | 支持Llama、Qwen、DeepSeek、LLaVA等主流模型，对DeepSeek系列有专属优化 |
| 企业级稳定 | 已在大规模生产环境落地，日处理万亿级Token，被xAI、NVIDIA、AMD等企业采用 |
| OpenAI兼容 | 提供完全兼容OpenAI API的服务端点，可无缝对接现有生态 |

### 1.3 SGLang推理全流程
请求到达SGLang服务后的处理步骤：
1. **API请求接收**：兼容OpenAI格式的API服务器接收`/v1/chat/completions`请求
2. **RadixAttention前缀匹配**：匹配当前请求与缓存前缀树，复用已有前缀KV Cache
3. **零开销调度**：请求加入调度器，快速进入下一批次处理队列
4. **Token化**：输入Prompt被Tokenizer转换为Token ID序列
5. **KV Cache管理**：调度器基于RadixAttention为新Token序列分配/复用KV Cache内存
6. **模型前向传播**：
   - GPU执行前向计算，支持分块预填充、推测解码等优化
   - MoE模型（如DeepSeek）自动执行专家并行、负载分发
   - 新生成的KV值写入RadixAttention前缀树缓存
7. **Token解码与采样**：模型输出logits，经采样策略生成新Token
8. **流式响应**：如果是流式请求，新Token即时返回客户端
9. **循环迭代**：新Token追加到输入序列，回到第5步继续生成，直到触发停止条件
10. **缓存优化**：请求完成后，高价值前缀保留在RadixAttention树中供后续请求复用

---
## 2 DeepSeek模型部署实战
### 2.1 环境准备与配置
#### （1）硬件要求
- NVIDIA GPU：推荐Ampere架构及以上（A100/H100/RTX30/40/50系列），单卡显存≥24GB
- 内存≥32GB
- CUDA版本≥12.8

#### （2）虚拟环境搭建
```bash
# 创建conda环境
conda create -n sglang_venv python=3.10 -y
conda activate sglang_venv

# 安装C++编译工具链
conda install -c conda-forge gcc=12.3.0 gxx=12.3.0 -y

# 安装SGLang
pip install --upgrade pip
pip install sglang[all]==0.4.8
```

#### （3）模型下载
```bash
# 配置HuggingFace镜像（可选，解决国内网络问题）
export HF_ENDPOINT=https://hf-mirror.com

# 下载DeepSeek-R1蒸馏模型
git clone https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```
💡 替换模型路径即可支持其他主流模型，如Llama3、Qwen2.5等

---
### 2.2 离线推理（批量处理）
适用于无需对外提供接口，本地批量处理Prompt的场景
创建`sglang_offline_infer.py`：
```python
import sglang as sgl

def main():
    # 初始化推理引擎
    engine = sgl.Engine(
        model_path="/root/deepseek/workspace/model/DeepSeek-R1-Distill-Qwen-1.5B", # 替换为自己的模型路径
        tp_size=1, # 张量并行大小，多卡部署时设置为卡数
        mem_fraction_static=0.9, # GPU静态内存占比，OOM时可适当调小
        max_prefill_tokens=8192, # 最大预填充Token数
        trust_remote_code=True # 允许加载模型自定义代码
    )

    # 批量输入Prompt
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
            "stop": ["<|im_end|>"] # 模型停止词，根据不同模型调整
        }
    )

    # 输出结果
    for i, result in enumerate(results):
        print(f"Prompt {i+1}: {prompts[i]}")
        print(f"Response: {result['text']}\n")
        print("-" * 50)

    # 关闭引擎释放资源
    engine.shutdown()

if __name__ == '__main__':
    main()
```
运行命令：`python sglang_offline_infer.py`

---
### 2.3 在线推理（OpenAI兼容API服务）
适用于对外提供API接口的场景，支持流式/非流式响应
#### （1）启动服务脚本
创建`sglang_server.sh`：
```bash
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
    --max-running-requests 100 \ # 最大并发请求数
    --chunked-prefill-size 8192 \ # 分块预填充大小，处理长文本时调大
    --enable-torch-compile \ # 开启torch.compile加速，首次启动编译时间较长
    --log-level info
```
启动命令：`bash sglang_server.sh`

##### 核心参数说明：
| 参数 | 作用 |
| --- | --- |
| --tp-size | 张量并行大小，多卡部署时设置为卡数 |
| --mem-fraction-static | GPU内存使用比例，OOM时调小 |
| --max-running-requests | 最大并发请求数，根据显存调整 |
| --chunked-prefill-size | 分块预填充大小，长文本场景调优参数 |
| --enable-torch-compile | 开启torch编译，进一步提升性能 |

#### （2）API测试
##### 方式1：curl测试
```bash
# 非流式请求
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-R1-Distill-Qwen-1.5B",
    "messages": [
      {"role": "user", "content": "请用 Python 写一个二分查找算法，并解释时间复杂度。"}
    ],
    "max_tokens": 1024,
    "temperature": 0.7,
    "stream": false
  }'
```
💡 如需流式响应，将`stream`字段改为`true`即可

##### 方式2：Python客户端调用
创建`sglang_api_client.py`：
```python
import openai
import asyncio

# 配置客户端（完全兼容OpenAI SDK）
client = openai.OpenAI(
    base_url="http://localhost:30000/v1",
    api_key="xxx"  # SGLang不需要真实API Key，任意值即可
)
MODEL_NAME = "DeepSeek-R1-Distill-Qwen-1.5B"

def sync_chat_completion():
    """同步聊天完成示例"""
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
    print(f"Token用量: {completion.usage}")

async def async_chat_completion():
    """异步聊天完成示例"""
    print("\n=== 异步请求示例 ===")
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
```
运行命令：`pip install openai && python sglang_api_client.py`

---
### 2.4 Docker容器化部署
#### （1）单容器实例部署
创建`docker-compose.yml`：
```yaml
services:
  sglang-server:
    image: lmsysorg/sglang:latest
    container_name: sglang-deepseek
    # 启动命令
    command: >-
      python3 -m sglang.launch_server
      --model-path /root/models/DeepSeek-R1-Distill-Qwen-1.5B
      --host 0.0.0.0
      --port 30000
      --mem-fraction-static 0.8
    # 端口映射
    ports:
      - "30000:30000"
    # 卷挂载：本地模型路径映射到容器内
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
      - /root/chapter2/models:/root/models # 替换为本地模型存放路径
    # GPU配置
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 'all'
              capabilities: [gpu]
    # 共享内存配置，多卡部署可适当调大
    shm_size: '4g'
    networks:
      - sglang-net

networks:
  sglang-net:
    driver: bridge
```
常用操作命令：
```bash
# 后台启动服务
docker-compose up -d

# 查看服务日志
docker-compose logs -f sglang-server

# 测试服务
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-R1-Distill-Qwen-1.5B",
    "messages": [
      {"role": "user", "content": "请用 Python 写一个二分查找算法，并解释时间复杂度。"}
    ],
    "max_tokens": 1024,
    "temperature": 0.7,
    "stream": false
  }'

# 停止并删除服务
docker-compose down
```

#### （2）生产级多实例负载均衡部署
适用于高并发场景，通过Nginx实现多SGLang实例的负载均衡，支持会话粘滞提升缓存命中率
##### 步骤1：编写docker-compose.yml
```yaml
services:
  # Nginx 负载均衡器
  nginx:
    image: nginx:alpine
    container_name: sglang-nginx
    ports:
      - "8000:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
    depends_on:
      - sglang-1
      - sglang-2
    networks:
      - sglang-net

  # SGLang 实例1（绑定第0块GPU）
  sglang-1:
    image: lmsysorg/sglang:latest
    container_name: sglang-deepseek-1
    command: >-
      python3 -m sglang.launch_server
      --model-path /root/models/DeepSeek-R1-Distill-Qwen-1.5B
      --host 0.0.0.0
      --port 30000
      --mem-fraction-static 0.85
      --max-running-requests 500
    ports:
      - "30001:30000"
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
      - /root/chapter2/models:/root/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["0"]
              capabilities: [gpu]
    shm_size: '4g'
    networks:
      - sglang-net

  # SGLang 实例2（绑定第1块GPU）
  sglang-2:
    image: lmsysorg/sglang:latest
    container_name: sglang-deepseek-2
    command: >-
      python3 -m sglang.launch_server
      --model-path /root/models/DeepSeek-R1-Distill-Qwen-1.5B
      --host 0.0.0.0
      --port 30000
      --mem-fraction-static 0.85
      --max-running-requests 500
    ports:
      - "30002:30000"
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
      - /root/chapter2/models:/root/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["1"]
              capabilities: [gpu]
    shm_size: '4g'
    networks:
      - sglang-net

networks:
  sglang-net:
    driver: bridge
```

##### 步骤2：编写Nginx配置文件`nginx.conf`
```nginx
events {
    # 每个工作进程的最大连接数
    worker_connections 1024;
}
http {
    # 后端服务器组定义
    upstream sglang_backend {
        # 一致性哈希负载均衡，相同请求会打到同一个实例，提升KV Cache命中率
        hash $request_body consistent;
        server sglang-1:30000 max_fails=3 fail_timeout=30s;
        server sglang-2:30000 max_fails=3 fail_timeout=30s;
    }

    # 虚拟主机配置
    server {
        # 监听80端口
        listen 80;

        # API 端点
        location / {
            proxy_pass http://sglang_backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # 超时设置
            proxy_read_timeout 300s;
            proxy_connect_timeout 10s;
            proxy_send_timeout 300s;
            
            # 流式响应支持，必须关闭代理缓存否则流式输出会卡住
            proxy_buffering off;
            proxy_request_buffering off;
            
            # 请求大小限制，适配长文本输入场景
            client_max_body_size 50m;
        }
    }
}
```

##### 步骤3：多实例服务操作与测试
```bash
# 后台启动所有服务（Nginx + 2个SGLang实例）
docker-compose up -d

# 查看所有容器运行状态，确认全部为Up状态
docker-compose ps

# 查看Nginx调度日志
docker-compose logs -f nginx

# 测试负载均衡服务（请求统一发往8000端口，Nginx自动分发到后端实例）
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-R1-Distill-Qwen-1.5B",
    "messages": [
      {"role": "user", "content": "请用 Python 写一个二分查找算法，并解释时间复杂度。"}
    ],
    "max_tokens": 1024,
    "temperature": 0.7,
    "stream": false
  }'
```

💡 多实例部署核心优势：
1. 一致性哈希负载均衡：相同请求固定分发到同一个实例，大幅提升RadixAttention缓存命中率
2. 高可用：单实例故障时Nginx自动剔除故障节点，不影响整体服务可用性
3. 高并发：支持水平扩展SGLang实例，线性提升整体服务吞吐量

---
## 附录：常见问题排查
| 问题现象 | 解决方案 |
| --- | --- |
| 服务启动时报OOM（显存不足） | 1. 调小`--mem-fraction-static`参数，比如从0.9降到0.7<br>2. 减少`--max-running-requests`最大并发数<br>3. 开启量化，启动时添加`--quantization awq`参数（需提前下载对应量化版本模型） |
| 开启`--enable-torch-compile`后首次启动非常慢 | 正常现象：torch.compile需要时间编译模型内核，后续重启无需重新编译，编译后性能可提升10%~30% |
| 流式响应输出卡顿/不连贯 | 1. 反向代理（如Nginx）必须关闭`proxy_buffering`和`proxy_request_buffering`<br>2. 检查客户端是否开启了响应缓存 |
| 加载自定义模型报错`trust_remote_code`相关 | 启动服务时添加`--trust-remote-code`参数，允许加载模型仓库的自定义执行代码 |
| 多卡部署时多张显卡显存负载不均匀 | 检查`--tp-size`参数是否设置为实际使用的GPU卡数，张量并行会自动将模型参数均分至多张卡 |
| 国内环境拉取HuggingFace模型失败 | 运行脚本/启动容器前添加环境变量：`export HF_ENDPOINT=https://hf-mirror.com` |
| API请求返回404/400错误 | 1. 检查请求路径是否为`/v1/chat/completions`，`model`参数是否和启动的模型名匹配<br>2. 检查端口是否开放、防火墙是否允许访问 |

---
## 扩展使用建议
1. 生产环境建议搭配监控工具（如Prometheus+Grafana）监控SGLang的Token吞吐量、请求延迟、显存占用等核心指标
2. 对安全性要求高的场景，可在Nginx层添加API Key校验、请求限流、访问频率控制等能力
3. 多模型部署场景下，可通过Nginx路径路由将不同模型的请求分发到对应的SGLang实例集群
4. 高频请求场景可开启SGLang的`--enable-prefix-caching`参数，进一步提升前缀缓存复用率

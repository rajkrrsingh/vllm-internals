# Inside vLLM on one GPU: an architecture deep dive

A hands-on Jupyter notebook that explains how vLLM works inside by running it on a single GPU.
It serves `SmolLM2-1.7B-Instruct` for a made-up bookshop help desk ("PageTurn").
Each section makes a **claim** about the architecture, shows the **vLLM source code** behind it,
and checks it with **evidence** from logs, `/metrics` and benchmarks.

## Contents

| § | Topic |
|---|---|
| 0 | Setup: vLLM in its own Python 3.12 env (via `uv`), server helpers |
| 1 | Process map: API server vs. engine core, `EngineCore.step()` |
| 2 | Reading the start-up log; predicting the KV cache size |
| 3 | Paged KV cache: blocks, block tables, `allocate_slots` |
| 4 | Scheduler and continuous batching: throughput vs. TPOT |
| 5 | Automatic prefix caching: block hashes, stable vs. unstable prompts |
| 6 | `/metrics` and `vllm bench serve` |
| 7 | Model runner, torch.compile and CUDA graphs vs. `--enforce-eager` |
| 8 | Chunked prefill and the token budget (TTFT vs. ITL) |
| 9 | Preemption when the KV cache is full |
| 10 | Stepping through the engine in one process |
| 11 | Beyond one GPU: TP / PP / DP / EP (concepts only) |

## Mind map: important `vllm serve` flags

The flags are grouped by the part of the engine they control. The § column points to the notebook
section that uses or explains the flag (where there is one).

```mermaid
mindmap
  root((vllm serve))
    Model and precision
      --model
      --dtype
      --quantization
      --max-model-len
      --trust-remote-code
      --served-model-name
    Memory and KV cache
      --gpu-memory-utilization
      --kv-cache-dtype
      --block-size
      --num-gpu-blocks-override
      --enable-prefix-caching
      --swap-space
      --cpu-offload-gb
    Scheduler and batching
      --max-num-seqs
      --max-num-batched-tokens
      --enable-chunked-prefill
      --scheduling-policy
    Execution and compilation
      --enforce-eager
      --compilation-config
      --seed
    Parallelism
      --tensor-parallel-size
      --pipeline-parallel-size
      --data-parallel-size
      --enable-expert-parallel
      --distributed-executor-backend
    Advanced decoding and KV
      --speculative-config
      --kv-transfer-config
      --enable-lora
      --max-loras
    API server
      --host / --port
      --api-key
      --chat-template
      --enable-auto-tool-choice
      --tool-call-parser
      --disable-uvicorn-access-log
```

### Model and precision

| Flag | Why it is useful | § |
|---|---|---|
| `--model` | Hugging Face repo id or local path of the model to serve (can also be the positional argument). | 0 |
| `--dtype` | Weight and activation precision (`auto`, `half`, `bfloat16`, `float32`). A T4 has no bf16, so use `half`. | 0 |
| `--quantization` | Loads quantized weights (`awq`, `gptq`, `fp8`, ...) to cut weight memory and leave more room for KV cache. | – |
| `--max-model-len` | Longest context (prompt + output) per request. Lower values reduce the KV memory one request needs and let vLLM start on small GPUs. | 0, 3, 9 |
| `--trust-remote-code` | Allows custom model code from the Hugging Face repo. Needed for some new architectures; only enable for repos you trust. | – |
| `--served-model-name` | The model name clients send in the API `model` field. Handy for stable names or aliases. | – |

### Memory and KV cache

| Flag | Why it is useful | § |
|---|---|---|
| `--gpu-memory-utilization` | Share of GPU memory vLLM may use (default `0.9`). Whatever is left after weights and activations becomes KV cache. | 0, 2, 9 |
| `--kv-cache-dtype` | Stores the KV cache in a smaller type (e.g. `fp8`), which roughly doubles the number of tokens that fit. | 9 |
| `--block-size` | Tokens per KV block (page). Changes the granularity of allocation and prefix-cache hits. | 3, 10 |
| `--num-gpu-blocks-override` | Forces the number of KV blocks. Useful for experiments, such as making the cache small on purpose to cause preemption. | 9, 10 |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | Reuses KV blocks for shared prompt prefixes (system prompts, few-shot examples). On by default in V1. | 5 |
| `--swap-space` | CPU memory (GiB) per GPU for swapped-out KV blocks. | – |
| `--cpu-offload-gb` | Keeps part of the weights in CPU memory so models a bit larger than the GPU still load (slower). | – |

### Scheduler and batching

| Flag | Why it is useful | § |
|---|---|---|
| `--max-num-seqs` | Largest number of requests in one batch. Higher gives more throughput; lower gives a better TPOT and less KV pressure. | 4, 9 |
| `--max-num-batched-tokens` | Token budget per engine step. Trades TTFT (big prefills) against ITL (smooth decode). | 4, 8 |
| `--enable-chunked-prefill` | Splits long prompts into chunks so they share steps with decodes. On by default in V1. | 8 |
| `--scheduling-policy` | `fcfs` (default) or `priority`, which serves requests by their `priority` field. | – |

### Execution and compilation

| Flag | Why it is useful | § |
|---|---|---|
| `--enforce-eager` | Turns off torch.compile and CUDA graphs. Faster start and easier debugging, but slower decode. | 7 |
| `--compilation-config` (`-O`) | Sets the torch.compile level, CUDA graph capture sizes and fusion passes. | – |
| `--seed` | Random seed for reproducible sampling. | – |

### Parallelism (see § 11)

| Flag | Why it is useful | § |
|---|---|---|
| `--tensor-parallel-size` | Splits each layer across N GPUs. For models that do not fit on one GPU; needs fast links (NVLink). | 11 |
| `--pipeline-parallel-size` | Splits layers into stages on different GPUs or nodes. Works over slower links. | 11 |
| `--data-parallel-size` | Runs N copies of the engine for more throughput. | 11 |
| `--enable-expert-parallel` | Spreads MoE experts across GPUs instead of splitting each expert. | 11 |
| `--distributed-executor-backend` | `mp` (one node) or `ray` (many nodes) to start the workers. | 11 |

### Advanced decoding and KV

| Flag | Why it is useful | § |
|---|---|---|
| `--speculative-config` | JSON config for speculative decoding (n-gram, EAGLE, draft model). Lowers latency when the GPU is not saturated. | 11 |
| `--kv-transfer-config` | Connects to a KV connector for disaggregated prefill/decode or KV offloading (LMCache, NIXL). | 11 |
| `--enable-lora` / `--max-loras` | Serves many LoRA adapters on one base model; `--max-loras` limits how many are active in one batch. | – |

### API server

| Flag | Why it is useful | § |
|---|---|---|
| `--host` / `--port` | Address the OpenAI-compatible server listens on (default port `8000`). | 0 |
| `--api-key` | Requires a bearer token on every request. | – |
| `--chat-template` | Overrides the tokenizer's Jinja chat template. | – |
| `--enable-auto-tool-choice` / `--tool-call-parser` | Turns on tool/function calling and picks the parser for the model's tool-call format. | – |
| `--disable-uvicorn-access-log` | Hides per-request HTTP log lines so the engine log stays readable. | 0 |

## Requirements

- An NVIDIA GPU. The notebook is written for **Google Colab with a T4** and uses `/content` paths.
- Internet access to install vLLM and download the model from Hugging Face.

## Running

1. Open `vllm_deep_dive.ipynb` in Colab and choose a GPU runtime.
2. Run the cells in order. Section 0 installs vLLM (a few minutes) and starts the server.
3. Later sections restart the server with different flags. The last cell stops it.

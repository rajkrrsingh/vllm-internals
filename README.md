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

## Requirements

- An NVIDIA GPU. The notebook is written for **Google Colab with a T4** and uses `/content` paths.
- Internet access to install vLLM and download the model from Hugging Face.

## Running

1. Open `vllm_deep_dive.ipynb` in Colab and choose a GPU runtime.
2. Run the cells in order. Section 0 installs vLLM (a few minutes) and starts the server.
3. Later sections restart the server with different flags. The last cell stops it.

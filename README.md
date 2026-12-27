<p align="center">
  <img src="docs/assets/fastloop.svg" alt="FastLoop logo" width="160">
</p>

# FastLoop

Run looped language models on one CUDA GPU, an Apple Silicon Mac, or a CPU.

![Real-time race between sequential four-loop decoding and FastLoop on Dory1.0-4B](docs/demo/race.gif)

Dory1.0-4B on an NVIDIA A100 80GB in bf16. Both runs use the same 1,018-token prompt, seed, temperature, and top-p, and generate 320 tokens. The animation follows the recorded emission times, including prefill. [Raw trace](docs/demo/trace.json)

## Install

Python 3.10 or newer. Run one of these commands from this checkout.

```sh
pip install '.[cuda]'  # Linux with a CUDA GPU
pip install '.[mlx]'   # Apple Silicon
pip install '.[cpu]'   # PyTorch on CPU
```

## Quickstart

```python
from fastloop import LoopLM

llm = LoopLM.from_pretrained("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
print(llm.generate("Explain looped transformers.", max_new_tokens=256, temperature=1.0, top_p=0.95))
```

Use the checkpoint’s chat template with `llm.chat(messages)` or stream committed text with `llm.stream(messages=messages)`.

```python
messages = [{"role": "user", "content": "Why do we see two high tides most days?"}]
for chunk in llm.stream(messages=messages):
    print(chunk, end="", flush=True)

result = llm.chat(messages, return_stats=True)
print(result.stats.tokens_per_second, result.stats.passes_per_token)
```

Set `backend="cuda"`, `"mlx"`, or `"cpu"` to choose a backend explicitly. A local checkpoint directory also works. Pass `local_files_only=True` to use the Hub cache offline or `max_context` to cap prompt and completion length.

## Models and modes

| Model | Hugging Face checkpoint | Backends | Default |
| --- | --- | --- | --- |
| Dory1.0-4B | [Dory BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | CUDA, MLX, CPU | `fast` with a per-loop KV window and one-loop prompt body |
| Ouro | [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) | CUDA, CPU | `exact` |
| Huginn-0125 | [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | CUDA, CPU | `fast` with a per-loop KV window and full-depth prompt prefill |

- `fast` enables the model’s registered cache and prefill policy.
- `exact` uses wavefront decoding with full-depth prefill and original per-loop KV semantics. At the same loop depth and seed, it matches sequential decoding in exact arithmetic. Batch shapes can affect rounding and sampled tokens at reduced precision.
- `sequential` uses full-depth prefill and original per-loop attention, finishing every loop for a token before moving on. Dory runs at four loops in all three presets.

Choose a mode at load time or pass it to a generation method. CPU is a portable path for small checkpoints and testing. CUDA compiles kernels and captures graphs at first use.

A llama.cpp port for Dory, running on CPU or CUDA with quantized GGUF weights, is in [`ports/llama.cpp/`](ports/llama.cpp/).

A Lean 4 proof that parallel loop decoding emits the same tokens as sequential decoding, for greedy decoding and top-p sampling, is in [`lean/`](lean/).

## Command line

```sh
fastloop chat nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
fastloop bench nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
pip install '.[serve]'
fastloop serve nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
```

The benchmark warms each preset and reports median decode tokens per second, recurrent passes per token, and time to first token. Decode metrics exclude the first token, which comes from prefill. Use `--prompt-file` and `--tokens` to control the workload.

The server exposes `GET /v1/models` and `POST /v1/chat/completions` for single-choice text chat. Start it with `--port` to override the default port.

```sh
curl -N http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16","messages":[{"role":"user","content":"Write a field note about a tide pool."}],"max_tokens":128,"stream":true}'
```

## How it works

Looped language models reuse a recurrent block several times per token. FastLoop runs that block in one pass over tokens at different loop depths. It revises draft tokens as their predecessors advance and emits tokens once their predictions are final. Position-indexed Gumbel noise couples draft and final sampling to the sequential schedule. The Dory fast preset stores recent per-loop KV in ring buffers and runs one loop over the prompt body before reading the final prompt segment at full depth.

```text
                   Wave pass
      token t      loop 4  ──► commit prediction
      token t+1    loop 3
      token t+2    loop 2
      token t+3    loop 1  ──► draft next token
```

## Paper benchmarks

Dory1.0-4B sampled with temperature 1 and top-p 0.95. All runs use bf16. The A100 and RTX 3090 runs generate 512 tokens, and the MLX runs generate 256. Results are decode tokens per second from the FastLoop paper.

| Hardware | Prompt | Sequential, four loops | FastLoop | Speedup |
| --- | ---: | ---: | ---: | ---: |
| A100-80GB | 1K | 51 | 112 | 2.2× |
| A100-80GB | 32K | 45 | 95 | 2.1× |
| A100-80GB | 128K | 33 | 75 | 2.3× |
| RTX 3090 | 1K | 28.3 | 64.0 | 2.3× |
| RTX 3090 | 8K | 27.0 | 56.0 | 2.1× |
| RTX 3090 | 32K | 24.8 | 52.8 | 2.1× |
| RTX 3090 | 64K | 21.8 | 48.0 | 2.2× |
| MacBook Air M3 | 1K | 4.4 | 8.8 | 2.0× |

At 64K on the RTX 3090, peak GPU memory was 12.9 GB with FastLoop and 25.2 GB with four-loop sequential decoding.

## Citation

FastLoop. Anonymous, under review.

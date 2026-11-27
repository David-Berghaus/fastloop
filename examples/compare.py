"""Compare the exact wavefront and sequential presets on the same prompt."""

from fastloop import LoopLM

llm = LoopLM.from_pretrained("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
ids = llm.encode("Describe how a sundial works.")
for mode in ("sequential", "exact"):
    result = llm.generate_tokens(ids, mode=mode, max_new_tokens=64, seed=7, ignore_eos=True)
    print(mode, f"{result.stats.passes_per_token:.2f} passes/token")

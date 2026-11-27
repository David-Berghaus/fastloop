"""Generate a plain-text completion from a Hub checkpoint."""

from fastloop import LoopLM

llm = LoopLM.from_pretrained("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
print(llm.generate("A field notebook for a tide pool should record", max_new_tokens=96))

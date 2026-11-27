"""Stream a chat reply with the checkpoint's chat template."""

from fastloop import LoopLM

llm = LoopLM.from_pretrained("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
messages = [{"role": "user", "content": "What makes rock pools different from the open sea?"}]
for chunk in llm.stream(messages=messages, max_new_tokens=128):
    print(chunk, end="", flush=True)
print()

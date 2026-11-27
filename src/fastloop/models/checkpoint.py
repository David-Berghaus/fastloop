"""Read model metadata and weights without executing checkpoint code."""

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

from safetensors import safe_open


def snapshot(model: str, revision: str | None, local_files_only: bool) -> Path:
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model,
            revision=revision,
            local_files_only=local_files_only,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "*.safetensors",
                "model.safetensors.index.json",
                "tokenizer*",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.*",
                "merges.txt",
                "chat_template.jinja",
                "chat_templates/*.jinja",
            ],
        )
    )


def read_config(path: Path) -> dict:
    return json.loads((path / "config.json").read_text(encoding="utf-8"))


def weight_files(path: Path) -> list[Path]:
    index = path / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        if any(Path(name).name != name for name in files):
            raise ValueError("Invalid shard name in the safetensors index.")
        return [path / name for name in files]
    return [path / "model.safetensors"]


class TensorReader:
    def __init__(self, files, device, dtype):
        self.files, self.device, self.dtype = files, device, dtype

    def has(self, name):
        return name in self.files

    def __call__(self, name):
        return self.files[name].get_tensor(name).to(device=self.device, dtype=self.dtype)


@contextmanager
def open_tensors(path, device, dtype):
    with ExitStack() as stack:
        files = {}
        for file in weight_files(path):
            handle = stack.enter_context(safe_open(file, framework="pt"))
            files.update(dict.fromkeys(handle.keys(), handle))
        yield TensorReader(files, device, dtype)

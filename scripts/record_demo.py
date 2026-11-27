"""Record one timestamp per committed token from two real CUDA runs."""

import argparse
import json
import time
from pathlib import Path

from tokenizers.decoders import DecodeStream

from fastloop import LoopLM
from fastloop.cli import BENCH_PROMPT
from fastloop.models.registry import DORY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DORY)
    parser.add_argument("--revision")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    prompt_input = parser.add_mutually_exclusive_group()
    prompt_input.add_argument("--prompt")
    prompt_input.add_argument("--prompt-file", type=Path)
    parser.add_argument(
        "--no-thinking", action="store_true", help="Use the chat template with thinking disabled."
    )
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("docs/demo/trace.json"))
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("record at least two tokens")

    import torch

    llm = LoopLM.from_pretrained(
        args.model, backend="cuda", dtype=args.dtype, revision=args.revision, local_files_only=args.offline
    )
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if prompt is None:
        prompt = BENCH_PROMPT
    if args.no_thinking:
        formatted = llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = llm.tokenizer.encode(formatted, add_special_tokens=False)
    else:
        ids = llm.encode(prompt)
    hardware = torch.cuda.get_device_name()
    print(f"{hardware}, {llm.dtype}, {len(ids)} prompt tokens, {args.tokens} output tokens", flush=True)
    options = {
        "max_new_tokens": args.tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "seed": args.seed,
        "ignore_eos": True,
    }
    runs = {}
    for mode in ("sequential", "fast"):
        llm.generate_tokens(ids, mode=mode, **options)  # Warm the same kernels and graph shapes.
        tokens = []
        started = time.perf_counter()

        def record(token: int) -> None:
            tokens.append({"id": token, "time_s": time.perf_counter() - started})

        result = llm.generate_tokens(ids, mode=mode, on_token=record, **options)
        if tuple(token["id"] for token in tokens) != result.token_ids or len(tokens) != args.tokens:
            raise RuntimeError(f"{mode} did not emit the expected committed tokens.")
        decoder = DecodeStream(skip_special_tokens=True)
        for token in tokens:
            token["text"] = decoder.step(llm.tokenizer.backend_tokenizer, token["id"]) or ""
        full = llm.tokenizer.decode(
            result.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        rendered = "".join(token["text"] for token in tokens)
        if not full.startswith(rendered):
            raise RuntimeError("Incremental detokenization changed the recorded output.")
        tokens[-1]["text"] += full[len(rendered) :]
        runs[mode] = {"tokens": tokens, "passes": result.stats.passes}
        print(f"{mode}: {tokens[-1]['time_s']:.3f} s to last token", flush=True)

    trace = {
        "model": args.model,
        "revision": args.revision,
        "hardware": hardware,
        "dtype": llm.dtype,
        "loops": llm.loops,
        "prompt": prompt,
        "prompt_tokens": len(ids),
        "chat_no_thinking": args.no_thinking,
        "tokens_per_run": args.tokens,
        "seed": args.seed,
        "temperature": options["temperature"],
        "top_p": options["top_p"],
        "ignore_eos": options["ignore_eos"],
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

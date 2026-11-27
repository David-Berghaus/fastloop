"""Command-line entry points for chat, serving, and benchmarking."""

import argparse
from pathlib import Path
from statistics import median

from .model import LoopLM

BENCH_PROMPT = (
    "Write the opening of a friendly field guide to ocean tides. Use plain language and explain "
    "how the Moon, Sun, and shape of a coast affect the rise and fall of the sea.\n\n"
    "A Field Guide to Ocean Tides\n\n"
)


def chat(llm: LoopLM, args: argparse.Namespace) -> None:
    messages = []
    while True:
        try:
            prompt = input("You: ")
        except EOFError:
            break
        if not prompt.strip():
            continue
        if prompt == "/exit":
            break
        if prompt == "/clear":
            messages.clear()
            continue
        messages.append({"role": "user", "content": prompt})
        stream = None
        try:
            stream = llm.stream(
                messages=messages, max_new_tokens=args.tokens, temperature=args.temperature, top_p=args.top_p
            )
            print("Assistant: ", end="", flush=True)
            for chunk in stream:
                print(chunk, end="", flush=True)
            print()
            messages.append({"role": "assistant", "content": stream.result.text})
        except ValueError as exc:
            print(exc)
            messages.pop()
        finally:
            if stream is not None:
                stream.close()


def serve(llm: LoopLM, args: argparse.Namespace) -> None:
    try:
        import uvicorn

        from .server import create_app
    except ImportError as exc:
        raise ImportError("Install the server extra with pip install 'fastloop-lm[serve]'.") from exc
    uvicorn.run(create_app(llm), host=args.host, port=args.port)


def bench(llm: LoopLM, args: argparse.Namespace) -> None:
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    ids = llm.encode(prompt)
    options = dict(
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        ignore_eos=True,
    )
    if args.tokens < 2 or args.repeat < 1:
        raise ValueError("Benchmark requires at least two output tokens and one measured run.")
    print(
        f"{llm.model_id} | {llm.backend} | {llm.dtype} | {llm.loops} loops | "
        f"{len(ids)} prompt tokens | {args.tokens} output tokens",
        flush=True,
    )
    speeds = {}
    for mode in ("sequential", "fast"):
        llm.generate_tokens(ids, mode=mode, **options)
        samples = [llm.generate_tokens(ids, mode=mode, **options).stats for _ in range(args.repeat)]
        speeds[mode] = median(s.tokens_per_second for s in samples)
        print(
            f"{mode:10} {speeds[mode]:7.2f} tok/s  "
            f"{median(s.passes_per_token for s in samples):5.2f} passes/token  "
            f"{median(s.prefill_seconds for s in samples):.3f} s to first token",
            flush=True,
        )
    print(f"{speeds['fast'] / speeds['sequential']:.2f}x decode speedup")


def main(argv: list[str] | None = None) -> None:
    """Run the FastLoop CLI."""
    parser = argparse.ArgumentParser(
        prog="fastloop", description="FastLoop runs looped language models locally."
    )
    commands = parser.add_subparsers(required=True)
    for name, handler, help_text in (
        ("chat", chat, "interactive chat"),
        ("serve", serve, "OpenAI-compatible chat server"),
        ("bench", bench, "compare sequential and fast decoding"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("model", help="Hugging Face model ID or local checkpoint directory")
        cmd.add_argument("--backend", choices=("auto", "cuda", "mlx", "cpu"), default="auto")
        cmd.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
        cmd.add_argument("--context", type=int, help="maximum prompt and completion length combined")
        cmd.add_argument("--offline", action="store_true", help="use cached files only")
        if name != "bench":
            cmd.add_argument("--mode", choices=("fast", "exact", "sequential"))
        if name != "serve":
            cmd.add_argument("--tokens", type=int, default=128 if name == "bench" else 256)
            cmd.add_argument("--temperature", type=float, default=1.0 if name == "bench" else 0.0)
            cmd.add_argument("--top-p", type=float, default=0.95 if name == "bench" else 1.0)
        if name == "bench":
            prompts = cmd.add_mutually_exclusive_group()
            prompts.add_argument("--prompt", default=BENCH_PROMPT)
            prompts.add_argument("--prompt-file", type=Path)
            cmd.add_argument("--repeat", type=int, default=3)
            cmd.add_argument("--seed", type=int, default=17)
        if name == "serve":
            cmd.add_argument("--host", default="localhost")
            cmd.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    try:
        llm = LoopLM.from_pretrained(
            args.model,
            backend=args.backend,
            mode=getattr(args, "mode", None),
            dtype=args.dtype,
            local_files_only=args.offline,
            max_context=args.context,
        )
        args.handler(llm, args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"fastloop: {exc}\n")
    except KeyboardInterrupt:
        print()

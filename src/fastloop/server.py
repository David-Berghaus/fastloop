"""OpenAI-compatible text chat endpoints."""

import json
import time
from uuid import uuid4

from anyio import CancelScope
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .model import GenerationStats, LoopLM


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    messages: list[dict[str, str]] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    seed: int = Field(default=0, ge=0, le=(2**63 - 18) // 7919)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: dict[str, bool] | None = None
    n: int = Field(default=1, ge=1, le=1)


def usage(stats: GenerationStats) -> dict[str, int]:
    return {
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.completion_tokens,
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
    }


def error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}}, status_code=status)


def create_app(llm: LoopLM) -> FastAPI:
    """Serve the loaded model through /v1/models and /v1/chat/completions."""
    app = FastAPI(title="FastLoop")

    @app.exception_handler(ValueError)
    async def invalid(request: Request, exc: ValueError):
        return error(str(exc), 400)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        detail = exc.errors()[0]
        field = ".".join(map(str, detail["loc"]))
        return error(f"{field}: {detail['msg']}", 400)

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": llm.model_id, "object": "model", "created": 0, "owned_by": "local"}],
        }

    @app.post("/v1/chat/completions")
    async def completions(req: ChatRequest):
        if req.model != llm.model_id:
            return error(f"Unknown model {req.model!r}.", 404)
        if req.max_tokens is not None and req.max_completion_tokens is not None:
            raise ValueError("Choose either max_tokens or max_completion_tokens.")
        stops = [req.stop] if isinstance(req.stop, str) else req.stop or []
        if len(stops) > 4 or not all(stops):
            raise ValueError("Provide up to four nonempty stop sequences.")

        options = {
            "max_new_tokens": req.max_completion_tokens or req.max_tokens or 256,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "seed": req.seed,
            "stop": stops,
        }
        header = {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion.chunk" if req.stream else "chat.completion",
            "created": int(time.time()),
            "model": llm.model_id,
        }
        if not req.stream:
            result = await run_in_threadpool(llm.chat, req.messages, return_stats=True, **options)
            message = {"role": "assistant", "content": result.text}
            return {
                **header,
                "choices": [{"index": 0, "message": message, "finish_reason": result.finish_reason}],
                "usage": usage(result.stats),
            }

        stream = llm.stream(messages=req.messages, **options)
        include_usage = (req.stream_options or {}).get("include_usage", False)

        def event(payload: dict) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=True)}\n\n"

        def chunk(delta: dict, finish: str | None = None) -> str:
            payload = {**header, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if include_usage:
                payload["usage"] = None
            return event(payload)

        async def events():
            try:
                yield chunk({"role": "assistant", "content": ""})
                while (text := await run_in_threadpool(next, stream, None)) is not None:
                    yield chunk({"content": text})
                result = stream.result
                yield chunk({}, result.finish_reason)
                if include_usage:
                    yield event({**header, "choices": [], "usage": usage(result.stats)})
            except Exception:
                yield event({"error": {"message": "Generation failed.", "type": "server_error"}})
            finally:
                with CancelScope(shield=True):
                    await run_in_threadpool(stream.close)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    return app

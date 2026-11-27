import json

import pytest
from fastapi.testclient import TestClient

from fastloop import LoopLM
from fastloop.server import create_app


@pytest.fixture
def server(tiny_checkpoint):
    llm = LoopLM.from_pretrained(tiny_checkpoint, backend="cpu", max_context=64)
    with TestClient(create_app(llm)) as client:
        yield client, llm.model_id


def test_models_and_completions(server):
    client, name = server
    assert client.get("/v1/models").json()["data"][0]["id"] == name
    body = {
        "model": name,
        "messages": [{"role": "user", "content": "word1 word2"}],
        "max_completion_tokens": 8,
        "seed": 17,
    }
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["role"] == "assistant"
    assert payload["usage"]["prompt_tokens"] == 3

    body.update(stream=True, stream_options={"include_usage": True})
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = [line.removeprefix("data: ") for line in response.iter_lines() if line]
    assert lines[-1] == "[DONE]"
    events = [json.loads(line) for line in lines[:-1]]
    choices = [event["choices"][0] for event in events if event["choices"]]
    assert choices[0]["delta"]["role"] == "assistant"
    assert (
        "".join(choice["delta"].get("content", "") for choice in choices)
        == payload["choices"][0]["message"]["content"]
    )
    assert choices[-1]["finish_reason"] == payload["choices"][0]["finish_reason"]
    assert events[-1]["usage"] == payload["usage"] and events[-1]["choices"] == []


@pytest.mark.parametrize(
    "change, status",
    [
        ({"model": "unknown"}, 404),
        ({"messages": []}, 400),
        ({"messages": [{"role": "tool", "content": "word1"}]}, 400),
        ({"stop": [""]}, 400),
        ({"max_tokens": 100, "stream": True}, 400),
        ({"max_tokens": 0}, 400),
    ],
)
def test_request_errors(server, change, status):
    client, name = server
    body = {"model": name, "messages": [{"role": "user", "content": "word1"}], "max_tokens": 8}
    body.update(change)
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == status
    assert response.json()["error"]["type"] == "invalid_request_error"

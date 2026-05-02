def test_chat_completions_503_while_loading(client):
    resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]})
    assert resp.status_code == 503


def test_chat_completions_success(client_ready):
    client, mock = client_ready
    mock.return_value = {
        "choices": [{"text": " I am an AI assistant."}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
    }
    resp = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Who are you?"}]
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["choices"][0]["message"]["content"] == "I am an AI assistant."
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"]["completion_tokens"] == 6
    assert data["id"].startswith("chatcmpl-")


def test_chat_completions_with_system_prompt(client_ready):
    client, mock = client_ready
    mock.return_value = {
        "choices": [{"text": " Sure!"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
    }
    resp = client.post("/v1/chat/completions", json={
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Help me."},
        ]
    })
    assert resp.status_code == 200
    call_args = mock.call_args
    assert "<<SYS>>" in call_args[0][0]
    assert "You are a helpful assistant." in call_args[0][0]


def test_chat_completions_stream(client_ready):
    client, mock = client_ready

    chunks = [{"choices": [{"text": "Hi"}]}, {"choices": [{"text": "!"}]}]

    def streaming_side_effect(*args, **kwargs):
        if kwargs.get("stream"):
            return iter(chunks)
        return {"choices": [{"text": ""}], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

    mock.side_effect = streaming_side_effect

    resp = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Say hi"}],
        "stream": True,
    })
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "chat.completion.chunk" in body
    assert "data: [DONE]" in body


def test_chat_completions_empty_messages(client_ready):
    client, _ = client_ready
    resp = client.post("/v1/chat/completions", json={"messages": []})
    assert resp.status_code == 422

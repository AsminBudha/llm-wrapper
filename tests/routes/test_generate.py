import main


def test_generate_503_while_loading(client):
    resp = client.post("/generate", json={"prompt": "Hello"})
    assert resp.status_code == 503
    assert "loading" in resp.json()["detail"]


def test_generate_503_after_failed_load(client):
    main.app.state.model_loading = False
    resp = client.post("/generate", json={"prompt": "Hello"})
    assert resp.status_code == 503
    assert "failed" in resp.json()["detail"]


def test_generate_success(client_ready):
    client, mock = client_ready
    mock.return_value = {
        "choices": [{"text": " The sky is blue."}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }
    resp = client.post("/generate", json={"prompt": "What color is the sky?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["generated_text"] == "The sky is blue."
    assert data["tokens_used"] == 5
    assert data["model"] == "llama-2-7b-chat"


def test_generate_validates_prompt_length(client_ready):
    client, _ = client_ready
    resp = client.post("/generate", json={"prompt": ""})
    assert resp.status_code == 422


def test_stream_503_while_loading(client):
    resp = client.post("/generate/stream", json={"prompt": "Hello"})
    assert resp.status_code == 503


def test_stream_success(client_ready):
    client, mock = client_ready

    chunks = [
        {"choices": [{"text": "Hello"}]},
        {"choices": [{"text": " world"}]},
    ]

    def streaming_side_effect(*args, **kwargs):
        if kwargs.get("stream"):
            return iter(chunks)
        return {"choices": [{"text": ""}], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

    mock.side_effect = streaming_side_effect

    resp = client.post("/generate/stream", json={"prompt": "Hi"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert 'data: {"token": "Hello"}' in body
    assert 'data: {"token": " world"}' in body
    assert "data: [DONE]" in body

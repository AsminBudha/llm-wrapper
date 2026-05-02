import main


def test_health_loading(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "loading", "model_loaded": False}


def test_health_ready(client_ready):
    client, _ = client_ready
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model_loaded": True}


def test_health_error(client):
    main.app.state.model_loading = False
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "error", "model_loaded": False}


def test_list_models(client):
    resp = client.get("/models")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["name"] == "llama-2-7b-chat"


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert "chat_completions" in data["endpoints"]
    assert "generate_stream" in data["endpoints"]

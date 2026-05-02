import asyncio
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
import main


def make_mock_model(text=" Hello world", completion_tokens=2):
    m = MagicMock()
    m.return_value = {
        "choices": [{"text": text}],
        "usage": {"prompt_tokens": 5, "completion_tokens": completion_tokens, "total_tokens": 5 + completion_tokens},
    }
    return m


@pytest.fixture
def client():
    """Server with no model loaded (still loading)."""
    with patch("llm._load_model"):
        with TestClient(main.app) as c:
            main.app.state.model = None
            main.app.state.model_loading = True
            main.app.state.inference_semaphore = asyncio.Semaphore(1)
            yield c
        main.app.state.model = None
        main.app.state.model_loading = False


@pytest.fixture
def client_ready(client):
    """Server with model loaded."""
    mock = make_mock_model()
    main.app.state.model = mock
    main.app.state.model_loading = False
    yield client, mock
    main.app.state.model = None

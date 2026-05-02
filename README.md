# llm-wrapper

A production-ready FastAPI server that runs Llama 2 locally with an OpenAI-compatible API. Drop it in anywhere you'd use OpenAI's `/v1/chat/completions` endpoint.

## Features

- **OpenAI-compatible** `/v1/chat/completions` — works with existing OpenAI clients
- **Streaming** via Server-Sent Events on all generation endpoints
- **Async model loading** — server accepts requests immediately; returns `503` while model loads
- **Request queuing** — semaphore prevents concurrent inference on the non-thread-safe llama.cpp backend
- **Config via env vars** — all settings readable from `.env` using pydantic-settings
- **Auto model download** — fetches model from HuggingFace on first startup (~4GB)
- **Health checks** — `/health` reports `loading` / `ok` / `error` states
- **Docker support** with model volume for persistent caching
- **GitHub Actions CI** — runs tests on every push
- **Swagger UI** at `/docs`

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- 4GB+ RAM (8GB+ recommended)
- Optional: CUDA-capable GPU for faster inference

### Local Installation

1. **Install dependencies:**
```bash
cd llm-wrapper
uv sync
```

2. **Configure (optional):**
```bash
cp .env.example .env
# edit .env to override defaults
```

3. **Run the server:**
```bash
uv run uvicorn main:app --app-dir src --reload
```

The model (`llama-2-7b-chat.Q4_K_M.gguf`, ~4GB) downloads automatically on first startup. The server is available immediately at `http://localhost:8000` — `/health` returns `status: loading` until the model is ready.

Visit `http://localhost:8000/docs` for interactive API documentation.

## API Endpoints

### Health Check
```
GET /health
```
**Response:**
```json
{"status": "loading" | "ok" | "error", "model_loaded": false | true}
```

### List Models
```
GET /models
```

### Generate Text
```
POST /generate
```
```json
{
  "prompt": "Write a haiku about coding",
  "max_tokens": 100,
  "temperature": 0.7,
  "top_p": 0.95
}
```
**Response:**
```json
{
  "prompt": "Write a haiku about coding",
  "generated_text": "Lines of logic flow,\nDebugging through the long night,\nSuccess at last.",
  "tokens_used": 22,
  "model": "llama-2-7b-chat"
}
```

### Stream Generation
```
POST /generate/stream
```
Same request body as `/generate`. Streams tokens via SSE:
```
data: {"token": "Lines"}
data: {"token": " of"}
...
data: [DONE]
```

### OpenAI-Compatible Chat Completions
```
POST /v1/chat/completions
```
```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain quantum computing in one sentence."}
  ],
  "max_tokens": 100,
  "temperature": 0.7,
  "stream": false
}
```
Returns an OpenAI-shaped response. Set `"stream": true` for SSE output using the `delta.content` chunk format.

## Example Requests

### curl
```bash
# Health check
curl http://localhost:8000/health

# Basic generation
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello, my name is", "max_tokens": 50}'

# Chat completion
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}]}'

# Streaming
curl -X POST http://localhost:8000/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum computing", "max_tokens": 100}'
```

### Python
```python
import requests

response = requests.post("http://localhost:8000/generate", json={
    "prompt": "The future of AI is",
    "max_tokens": 100,
    "temperature": 0.8,
})
print(response.json()["generated_text"])
```

### OpenAI SDK (drop-in)
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
response = client.chat.completions.create(
    model="llama-2-7b-chat",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

## Docker Deployment

### Build and Run
```bash
# Build the image
docker build -t llm-wrapper .

# Run the container
docker run -p 8000:8000 -v $(pwd)/models:/app/models llm-wrapper
```

The `-v $(pwd)/models:/app/models` mount persists the downloaded model between container restarts — without it the 4GB model re-downloads every time.

On first run, the model downloads automatically. Until it finishes, `/health` returns `{"status": "loading", "model_loaded": false}`.

**Override settings via env vars:**
```bash
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -e GPU_LAYERS=0 \
  -e CONTEXT_SIZE=1024 \
  llm-wrapper
```

### Docker Compose
Create `docker-compose.yml`:
```yaml
version: '3.8'
services:
  llm-wrapper:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
    env_file:
      - .env
    restart: unless-stopped
```

```bash
docker-compose up
```

## Configuration

A `.env.example` is committed to the repo with all available settings and their defaults. Copy it to get started:
```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `models/llama-2-7b-chat.Q4_K_M.gguf` | Local path to the model file |
| `MODEL_REPO_ID` | `TheBloke/Llama-2-7B-Chat-GGUF` | HuggingFace repo to download from |
| `MODEL_FILENAME` | `llama-2-7b-chat.Q4_K_M.gguf` | Filename within the repo |
| `GPU_LAYERS` | `-1` | Layers to offload to GPU (`-1` = all, `0` = CPU only) |
| `CONTEXT_SIZE` | `2048` | Context window in tokens |
| `SERVER_PORT` | `8000` | Port to listen on |

### Switching Models
Point `MODEL_REPO_ID`, `MODEL_FILENAME`, and `MODEL_PATH` at any GGUF model on HuggingFace:
```env
MODEL_REPO_ID=TheBloke/Mistral-7B-Instruct-v0.2-GGUF
MODEL_FILENAME=mistral-7b-instruct-v0.2.Q4_K_M.gguf
MODEL_PATH=models/mistral-7b-instruct-v0.2.Q4_K_M.gguf
```
All available models: https://huggingface.co/TheBloke

## Running Tests

```bash
uv run pytest tests/ -v
```

## Performance Tips

- **GPU acceleration**: set `GPU_LAYERS=-1` and install `llama-cpp-python` with CUDA support
- **Model quantization**: Q4 (default) gives a good speed/quality tradeoff
- **Context size**: reduce `CONTEXT_SIZE` if memory is limited

## Troubleshooting

**Server returns `503` on startup**
The model is still loading — poll `/health` until `model_loaded` is `true`.

**Out of memory**
- Use a smaller model (7B instead of 13B)
- Set `CONTEXT_SIZE=1024` in `.env`
- Set `GPU_LAYERS=0` to run fully on CPU with lower VRAM use

**Slow inference**
- Increase `GPU_LAYERS` if you have a GPU
- Use a Q4 quantized model

## Project Structure

```
llm-wrapper/
├── src/
│   ├── main.py            # App wiring + lifespan
│   ├── config.py          # Settings (pydantic-settings)
│   ├── schemas.py         # Pydantic request/response models
│   ├── llm.py             # Model loading + Llama 2 prompt formatting
│   ├── dependencies.py    # FastAPI dependencies
│   └── routes/
│       ├── health.py      # GET /health, /models, /
│       ├── generate.py    # POST /generate, /generate/stream
│       └── chat.py        # POST /v1/chat/completions
├── tests/
│   ├── conftest.py        # Shared fixtures
│   ├── test_llm.py        # Prompt formatting tests
│   └── routes/
│       ├── test_health.py
│       ├── test_generate.py
│       └── test_chat.py
├── .env.example           # Config reference (copy to .env)
├── .github/
│   └── workflows/
│       └── ci.yml         # GitHub Actions CI
├── pyproject.toml
├── uv.lock
├── Dockerfile
└── models/                # Downloaded model files (gitignored)
```

## License

MIT

## Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- [TheBloke GGUF Models](https://huggingface.co/TheBloke)

---

**Questions?** Check the interactive docs at `http://localhost:8000/docs`

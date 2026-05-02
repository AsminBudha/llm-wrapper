import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from config import settings
from llm import load_model_async
from routes import chat, generate, health

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_loading = True
    app.state.inference_semaphore = asyncio.Semaphore(1)
    task = asyncio.create_task(load_model_async(app))
    yield
    task.cancel()


app = FastAPI(
    title="Llama API",
    description="OpenAI-compatible LLM inference API powered by Llama 2",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(generate.router)
app.include_router(chat.router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=settings.server_port)

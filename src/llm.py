import asyncio
import logging
import os

from fastapi import FastAPI
from llama_cpp import Llama
from huggingface_hub import hf_hub_download

from config import settings
from schemas import ChatMessage

logger = logging.getLogger(__name__)


def _format_llama2_prompt(messages: list[ChatMessage]) -> str:
    """Convert OpenAI-style messages to Llama 2 chat format."""
    system_prompt = ""
    prompt = ""

    for msg in messages:
        if msg.role == "system":
            system_prompt = msg.content
        elif msg.role == "user":
            if system_prompt and not prompt:
                prompt += f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{msg.content} [/INST]"
                system_prompt = ""
            else:
                prompt += f"[INST] {msg.content} [/INST]"
        elif msg.role == "assistant":
            prompt += f" {msg.content} "

    return prompt


def _load_model() -> Llama:
    """Blocking download + load — called from thread pool."""
    model_dir = os.path.dirname(settings.model_path) or "models"
    os.makedirs(model_dir, exist_ok=True)

    if not os.path.exists(settings.model_path):
        logger.info("Model not found locally, downloading from HuggingFace (~4GB)...")
        hf_hub_download(
            repo_id=settings.model_repo_id,
            filename=settings.model_filename,
            local_dir=model_dir,
        )
        logger.info("Model downloaded successfully")

    return Llama(
        model_path=settings.model_path,
        n_gpu_layers=settings.gpu_layers,
        n_ctx=settings.context_size,
        verbose=False,
    )


async def load_model_async(app: FastAPI) -> None:
    try:
        logger.info("Starting model load in background — server ready to accept requests...")
        app.state.model = await asyncio.to_thread(_load_model)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.info("Make sure dependencies are installed: uv sync")
    finally:
        app.state.model_loading = False

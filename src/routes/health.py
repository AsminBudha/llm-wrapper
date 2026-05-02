from fastapi import APIRouter, Depends

from dependencies import get_state
from schemas import HealthResponse, ModelInfo

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(state=Depends(get_state)):
    if state.model is not None:
        return HealthResponse(status="ok", model_loaded=True)
    elif state.model_loading:
        return HealthResponse(status="loading", model_loaded=False)
    else:
        return HealthResponse(status="error", model_loaded=False)


@router.get("/models", response_model=list[ModelInfo])
async def list_models():
    return [ModelInfo(name="llama-2-7b-chat", description="Llama 2 7B Chat model (quantized)")]


@router.get("/")
async def root():
    return {
        "message": "Llama API is running",
        "docs": "/docs",
        "endpoints": {
            "health": "/health",
            "models": "/models",
            "generate": "/generate",
            "generate_stream": "/generate/stream",
            "chat_completions": "/v1/chat/completions",
        },
    }

import asyncio
import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from dependencies import get_state, require_model
from llm import _format_llama2_prompt
from schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    ChatMessage,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1")


@router.post("/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    model=Depends(require_model),
    state=Depends(get_state),
):
    prompt = _format_llama2_prompt(request.messages)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    if request.stream:
        async def stream_chunks():
            await state.inference_semaphore.acquire()
            try:
                llm_stream = model(
                    prompt,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    echo=False,
                    stream=True,
                )
                loop = asyncio.get_event_loop()

                def next_chunk():
                    try:
                        return next(llm_stream)
                    except StopIteration:
                        return None

                while True:
                    chunk = await loop.run_in_executor(None, next_chunk)
                    if chunk is None:
                        break
                    data = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request.model,
                        "choices": [{"index": 0, "delta": {"content": chunk["choices"][0]["text"]}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(data)}\n\n"

                yield "data: [DONE]\n\n"
            except Exception as e:
                logger.error(f"Error during chat streaming: {e}")
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            finally:
                state.inference_semaphore.release()

        return StreamingResponse(stream_chunks(), media_type="text/event-stream")

    async with state.inference_semaphore:
        try:
            output = await asyncio.to_thread(
                model,
                prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                echo=False,
            )
        except Exception as e:
            logger.error(f"Error during chat completion: {e}")
            raise HTTPException(status_code=500, detail=f"Chat completion failed: {str(e)}")

    content = output["choices"][0]["text"].strip()
    usage = output["usage"]

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[ChatCompletionChoice(
            index=0,
            message=ChatMessage(role="assistant", content=content),
            finish_reason="stop",
        )],
        usage=ChatCompletionUsage(
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
        ),
    )

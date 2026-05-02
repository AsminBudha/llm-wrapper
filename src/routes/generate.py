import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from dependencies import get_state, require_model
from schemas import GenerateRequest, GenerateResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest, model=Depends(require_model), state=Depends(get_state)):
    async with state.inference_semaphore:
        try:
            logger.info(f"Generating text for prompt: {request.prompt[:50]}...")
            output = await asyncio.to_thread(
                model,
                request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                echo=False,
            )
        except Exception as e:
            logger.error(f"Error during generation: {e}")
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    generated_text = output["choices"][0]["text"].strip()
    tokens_used = output["usage"]["completion_tokens"]
    logger.info(f"Generated {tokens_used} tokens")

    return GenerateResponse(
        prompt=request.prompt,
        generated_text=generated_text,
        tokens_used=tokens_used,
        model="llama-2-7b-chat",
    )


@router.post("/generate/stream")
async def generate_stream(request: GenerateRequest, model=Depends(require_model), state=Depends(get_state)):
    async def token_generator():
        await state.inference_semaphore.acquire()
        try:
            logger.info(f"Streaming generation for prompt: {request.prompt[:50]}...")
            loop = asyncio.get_event_loop()
            stream = model(
                request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                echo=False,
                stream=True,
            )

            def next_chunk():
                try:
                    return next(stream)
                except StopIteration:
                    return None

            while True:
                chunk = await loop.run_in_executor(None, next_chunk)
                if chunk is None:
                    break
                yield f"data: {json.dumps({'token': chunk['choices'][0]['text']})}\n\n"

            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Error during streaming generation: {e}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            state.inference_semaphore.release()

    return StreamingResponse(token_generator(), media_type="text/event-stream")

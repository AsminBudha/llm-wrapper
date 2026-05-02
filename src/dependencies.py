from fastapi import Depends, HTTPException, Request


def get_state(request: Request):
    return request.app.state


def require_model(state=Depends(get_state)):
    if state.model is None:
        detail = "Model is still loading, try again shortly." if state.model_loading else "Model failed to load."
        raise HTTPException(status_code=503, detail=detail)
    return state.model

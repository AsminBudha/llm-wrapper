from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_path: str = "models/llama-2-7b-chat.Q4_K_M.gguf"
    model_repo_id: str = "TheBloke/Llama-2-7B-Chat-GGUF"
    model_filename: str = "llama-2-7b-chat.Q4_K_M.gguf"
    gpu_layers: int = -1
    context_size: int = 2048
    server_port: int = 8000

    model_config = {"env_file": ".env", "protected_namespaces": ()}


settings = Settings()

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"
KB_DIR = BASE_DIR / "app" / "data" / "kb"


class Settings(BaseSettings):
    """All runtime configuration. Everything has a safe offline default."""

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

    # ---- LLM ----
    # Provider: "deepseek" (OpenAI-compatible) | "openai" | "mock"
    llm_provider: str = "deepseek"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_timeout: float = 30.0

    # ---- Embedding ----
    # bge-small-zh-v1.5 is small (~90MB) and good at Chinese retrieval
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_backend: str = "sentence_transformers"  # sentence_transformers | hash

    # ---- Rerank ----
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_enabled: bool = True

    # ---- Retrieval ----
    chunk_size: int = 420
    chunk_overlap: int = 60
    retrieve_top_k: int = 5
    rrf_k: int = 60

    # ---- Agent ----
    max_agent_steps: int = 6

    # ---- Server ----
    cors_origins: str = "*"
    mcp_transport: str = "streamable-http"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765

    @property
    def use_mock_llm(self) -> bool:
        return self.llm_provider == "mock" or not self.llm_api_key


settings = Settings()

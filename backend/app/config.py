from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str = Field(validation_alias="DATABASE_URL")
    DASHSCOPE_API_KEY: str = Field(validation_alias="DASHSCOPE_API_KEY")
    DASHSCOPE_BASE_URL: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        validation_alias="DASHSCOPE_BASE_URL",
    )
    EMBEDDING_MODEL: str = Field(
        default="text-embedding-v4",
        validation_alias="EMBEDDING_MODEL",
    )
    EMBEDDING_DIMENSIONS: int = Field(
        default=1024,
        validation_alias="EMBEDDING_DIMENSIONS",
    )
    DEEPSEEK_API_KEY: str = Field(validation_alias="DEEPSEEK_API_KEY")
    DEEPSEEK_BASE_URL: str = Field(
        default="https://api.deepseek.com",
        validation_alias="DEEPSEEK_BASE_URL",
    )
    DEEPSEEK_MODEL: str = Field(
        default="deepseek-v4-flash",
        validation_alias="DEEPSEEK_MODEL",
    )
    RERANKER_MODEL_PATH: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        validation_alias="RERANKER_MODEL_PATH",
    )
    RERANKER_MODE: str = Field(
        default="local",
        validation_alias="RERANKER_MODE",
        description="Reranker backend: 'local' (bge-reranker-v2-m3 on-device) or 'api' (DashScope qwen3-rerank cloud)",
    )
    RERANKER_API_MODEL: str = Field(
        default="qwen3-rerank",
        validation_alias="RERANKER_API_MODEL",
        description="Model name for DashScope rerank API (used when RERANKER_MODE=api)",
    )
    CHUNK_SIZE: int = Field(
        default=512,
        validation_alias="CHUNK_SIZE",
        description="Token limit per leaf chunk for document splitting",
    )
    PARENT_CHUNK_SIZE: int = Field(
        default=2048,
        validation_alias="PARENT_CHUNK_SIZE",
        description="Token limit per parent chunk (small-to-big retrieval: LLM sees parent, retrieval hits leaf)",
    )
    PARENT_DOC_ENABLED: bool = Field(
        default=True,
        validation_alias="PARENT_DOC_ENABLED",
        description="Enable parent document two-pass splitting (small-to-big pattern)",
    )
    CONTEXTUAL_RETRIEVAL_ENABLED: bool = Field(
        default=False,
        validation_alias="CONTEXTUAL_RETRIEVAL_ENABLED",
        description="Enable Anthropic-style contextual retrieval (LLM generates context prefix per chunk at ingest time)",
    )
    CHUNK_OVERLAP_RATIO: float = Field(
        default=0.2,
        validation_alias="CHUNK_OVERLAP_RATIO",
        description="Fraction of CHUNK_SIZE for sentence-level overlap between chunks",
    )
    QUERY_REWRITE_ENABLED: bool = Field(
        default=False,
        validation_alias="QUERY_REWRITE_ENABLED",
        description="Enable RAG-Fusion query rewriting (generates variant queries for broader recall)",
    )

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def get_settings() -> Settings:
    return Settings()

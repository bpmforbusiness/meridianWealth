"""Configuration loader and LLM/Embedding factory helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


class PathsConfig(BaseModel):
    db_path: Path = Path("data/meridian.db")
    pdfs_dir: Path = Path("data/pdfs")
    chroma_dir: Path = Path("data/chroma")
    bm25_path: Path = Path("data/bm25_index.pkl")
    checkpoint_db: Path = Path("data/checkpoints.db")
    semantic_layer: Path = Path("app/sql/semantic_layer.yaml")

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else ROOT_DIR / path


class RoleConfig(BaseModel):
    role: str
    advisor_id: str | None = None
    label: str


class ModelOption(BaseModel):
    id: str
    provider: str
    label: str


class TierConfig(BaseModel):
    deepseek_model: str = "deepseek-chat"
    openai_model: str
    anthropic_model: str
    temperature: float = 0.0


class LLMConfig(BaseModel):
    default_provider: str = "deepseek"
    router: TierConfig
    strong: TierConfig
    available_models: list[ModelOption] = Field(default_factory=list)


class EmbeddingsConfig(BaseModel):
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    fallback_local_dim: int = 384


class RAGConfig(BaseModel):
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    collection_name: str = "meridian_docs"
    candidate_k: int = 20
    rrf_k: int = 60
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5
    min_rerank_score: float = -5.0


class SQLConfig(BaseModel):
    max_rows: int = 200
    max_retries: int = 2
    use_mcp: bool = True
    mcp_server_module: str = "mcp_server.sql_server"


class AppConfig(BaseModel):
    paths: PathsConfig
    llm: LLMConfig
    embeddings: EmbeddingsConfig
    rag: RAGConfig
    sql: SQLConfig
    roles: dict[str, RoleConfig]


def load_config(config_path: Path | None = None) -> AppConfig:
    path = config_path or (ROOT_DIR / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    return AppConfig(**raw)


_CONFIG_CACHE: AppConfig | None = None


def get_config() -> AppConfig:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None:
        _CONFIG_CACHE = load_config()
    return _CONFIG_CACHE


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else ROOT_DIR / p


def has_deepseek_key() -> bool:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    return bool(key and not key.startswith("your_"))


def has_openai_key() -> bool:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(key and not key.startswith("your_"))


def has_anthropic_key() -> bool:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    return bool(key and not key.startswith("your_"))


def has_any_llm_key() -> bool:
    return has_deepseek_key() or has_openai_key() or has_anthropic_key()


def _resolve_provider_key_check(provider: str) -> bool:
    if provider == "deepseek":
        return has_deepseek_key()
    if provider == "anthropic":
        return has_anthropic_key()
    return has_openai_key()


def get_chat_model(
    tier: str = "strong",
    model_override: str | None = None,
    provider_override: str | None = None,
):
    """Instantiate a LangChain chat model based on config.yaml and available API keys."""
    cfg = get_config()
    tier_cfg = cfg.llm.router if tier == "router" else cfg.llm.strong

    provider = provider_override or cfg.llm.default_provider
    model_name = model_override

    if model_name:
        for opt in cfg.llm.available_models:
            if opt.id == model_name:
                provider = opt.provider
                break
        if provider_override is None:
            if model_name.startswith("deepseek"):
                provider = "deepseek"
            elif model_name.startswith("claude"):
                provider = "anthropic"
            elif model_name.startswith(("gpt", "o1", "o3")):
                provider = "openai"
    else:
        # Auto-select provider based on available keys if default key is missing
        if not _resolve_provider_key_check(provider):
            for candidate in ("deepseek", "openai", "anthropic"):
                if _resolve_provider_key_check(candidate):
                    provider = candidate
                    break
        if provider == "deepseek":
            model_name = tier_cfg.deepseek_model
        elif provider == "anthropic":
            model_name = tier_cfg.anthropic_model
        else:
            model_name = tier_cfg.openai_model

    if provider == "deepseek":
        if not has_deepseek_key():
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not configured in .env or environment."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            temperature=tier_cfg.temperature,
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )

    if provider == "anthropic":
        if not has_anthropic_key():
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not configured in .env or environment."
            )
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model_name, temperature=tier_cfg.temperature)

    if not has_openai_key():
        raise RuntimeError(
            "OPENAI_API_KEY is not configured in .env or environment."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model_name, temperature=tier_cfg.temperature)


def invoke_structured(llm, schema, messages: list[dict[str, str]]):
    """Invoke structured output cleanly across OpenAI, Anthropic, and DeepSeek."""
    model_name = str(getattr(llm, "model_name", getattr(llm, "model", "")) or "").lower()
    if model_name.startswith("deepseek"):
        structured = llm.with_structured_output(schema, method="function_calling")
    else:
        structured = llm.with_structured_output(schema)
    return structured.invoke(messages)

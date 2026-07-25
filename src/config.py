from enum import Enum

from pydantic_settings import BaseSettings, SettingsConfigDict


class Intent(str, Enum):
    POLICY = "policy"
    ACTION = "action"
    AMBIGUOUS = "ambiguous"


class AgentName(str, Enum):
    ROUTER = "router"
    POLICY_AGENT = "policy_agent"
    ACTION_AGENT = "action_agent"


class LLMProvider(str, Enum):
    OPENAI = "openai"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "hr-policy-assistant"
    llm_provider: LLMProvider = LLMProvider.OPENAI
    router_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    retrieval_top_k: int = 3
    retrieval_score_threshold: float = 0.3
    policy_doc_path: str = "data/hr_policy.pdf"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None


settings = Settings()

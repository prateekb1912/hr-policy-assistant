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
    CACHE = "cache"


class LLMProvider(str, Enum):
    OPENAI = "openai"


class ToolName(str, Enum):
    LEAVE_BALANCE = "leave_balance"
    APPLY_LEAVE = "apply_leave"
    FETCH_PAYSLIP = "fetch_payslip"


class ErrorClass(str, Enum):
    RECOVERABLE = "recoverable"
    UNRECOVERABLE = "unrecoverable"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "hr-policy-assistant"
    llm_provider: LLMProvider = LLMProvider.OPENAI
    router_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    retrieval_top_k: int = 3
    retrieval_score_threshold: float = 0.3
    policy_doc_path: str = "data/hr_policy.pdf"
    # >0 injects simulated transient tool failures to exercise retry/backoff (demo knob)
    tool_failure_rate: float = 0.0
    cache_enabled: bool = True
    cache_threshold: float = 0.7
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None


settings = Settings()

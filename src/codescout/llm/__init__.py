"""LLM planner provider contracts, real Gemini/Groq providers, router, and fake planner."""

from codescout.llm.base import PlannerProvider, PlannerProviderError
from codescout.llm.fake_planner import DeterministicFakePlanner
from codescout.llm.gemini import GeminiPlannerProvider
from codescout.llm.groq import GroqPlannerProvider
from codescout.llm.openai_compatible import OpenAICompatibleClient
from codescout.llm.parsing import (
    LLMSynthesisOutput,
    parse_planner_json,
    parse_reflection_json,
    parse_synthesis_json,
)
from codescout.llm.router import ProviderRouter, build_planner_from_settings
from codescout.llm.types import (
    APPROVED_GEMINI_BASE_URL,
    APPROVED_GROQ_BASE_URL,
    InvalidCredentialError,
    LLMProviderConfig,
    ProviderCallRecord,
    ProviderError,
    TokenUsage,
    VisitorCredentials,
    is_approved_provider_base_url,
    redact_secrets,
    validate_provider_base_url,
    validate_visitor_api_key,
)

__all__ = [
    "APPROVED_GEMINI_BASE_URL",
    "APPROVED_GROQ_BASE_URL",
    "DeterministicFakePlanner",
    "GeminiPlannerProvider",
    "GroqPlannerProvider",
    "InvalidCredentialError",
    "LLMProviderConfig",
    "LLMSynthesisOutput",
    "OpenAICompatibleClient",
    "PlannerProvider",
    "PlannerProviderError",
    "ProviderCallRecord",
    "ProviderError",
    "ProviderRouter",
    "TokenUsage",
    "VisitorCredentials",
    "build_planner_from_settings",
    "is_approved_provider_base_url",
    "parse_planner_json",
    "parse_reflection_json",
    "parse_synthesis_json",
    "redact_secrets",
    "validate_provider_base_url",
    "validate_visitor_api_key",
]

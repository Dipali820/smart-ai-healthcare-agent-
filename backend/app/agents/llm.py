"""LLM access layer.

Agents depend on the small :class:`LLMClient` protocol instead of a concrete
provider, which keeps them unit-testable with a fake client and lets the
provider (Gemini, any OpenAI-compatible free API, or none) be chosen by config.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.config.settings import Settings
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when the LLM call fails or returns unusable output."""


class LLMClient(Protocol):
    """Minimal interface the agents need."""

    name: str

    def generate_structured(self, schema: type[T], system: str, user: str) -> T:
        """Return an instance of ``schema`` generated from the prompts."""
        ...


class LangChainLLMClient:
    """:class:`LLMClient` backed by any LangChain chat model with structured output."""

    def __init__(
        self,
        chat_model,
        name: str,
        structured_method: str | None = None,
        fallback: "LangChainLLMClient | None" = None,
    ) -> None:
        self._chat_model = chat_model
        self.name = name
        self._method = structured_method
        self._fallback = fallback

    def _invoke(self, schema: type[T], system: str, user: str) -> T:
        try:
            kwargs = {"method": self._method} if self._method else {}
            runnable = self._chat_model.with_structured_output(schema, **kwargs)
            result = runnable.invoke([("system", system), ("human", user)])
        except Exception as exc:  # provider/network/quota errors
            raise LLMError(f"{self.name} call failed: {type(exc).__name__}: {str(exc)[:160]}") from exc
        if result is None:
            raise LLMError(f"{self.name} returned no structured output")
        if isinstance(result, dict):
            result = schema.model_validate(result)
        return result

    def generate_structured(self, schema: type[T], system: str, user: str) -> T:
        try:
            return self._invoke(schema, system, user)
        except LLMError as exc:
            if self._fallback is None:
                raise
            # Rate limit / bad output on the primary model: answer from the fallback
            # model right away instead of waiting for the limit to reset.
            logger.warning("%s; using fallback %s", exc, self._fallback.name)
            return self._fallback.generate_structured(schema, system, user)


def build_llm_client(settings: Settings) -> LLMClient | None:
    """Create the configured LLM client, or ``None`` for extractive mode / missing keys."""
    if settings.llm_provider == "extractive":
        return None
    if not settings.llm_configured:
        logger.warning(
            "LLM provider '%s' selected but not configured; falling back to extractive answers.",
            settings.llm_provider,
        )
        return None

    common = {
        "temperature": settings.llm_temperature,
        "max_retries": settings.llm_max_retries,
        "timeout": settings.llm_timeout_seconds,
    }
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key.get_secret_value(),  # type: ignore[union-attr]
            max_output_tokens=settings.llm_max_output_tokens,
            **common,
        )
        return LangChainLLMClient(model, f"gemini:{settings.gemini_model}")

    from langchain_openai import ChatOpenAI

    api_key = settings.openai_compatible_api_key.get_secret_value() if settings.openai_compatible_api_key else "not-needed"
    if settings.llm_reasoning_effort:
        common["reasoning_effort"] = settings.llm_reasoning_effort

    def make(model_name: str, retries: int, fallback: LangChainLLMClient | None = None) -> LangChainLLMClient:
        model = ChatOpenAI(
            model=model_name,
            base_url=settings.openai_compatible_base_url,
            api_key=api_key,
            max_tokens=settings.llm_max_output_tokens,
            **{**common, "max_retries": retries},
        )
        return LangChainLLMClient(
            model, f"openai_compatible:{model_name}", structured_method=settings.llm_structured_method, fallback=fallback
        )

    fallback_name = settings.llm_fallback_model
    if fallback_name and fallback_name != settings.openai_compatible_model:
        fallback = make(fallback_name, settings.llm_max_retries)
        # No retries on the primary: a rate-limited call fails fast and the fallback answers.
        return make(settings.openai_compatible_model, 0, fallback)  # type: ignore[arg-type]
    return make(settings.openai_compatible_model, settings.llm_max_retries)  # type: ignore[arg-type]

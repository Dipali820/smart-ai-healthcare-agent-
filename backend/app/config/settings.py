"""Application configuration.

All tunable behaviour lives here and is read from environment variables
(or a ``.env`` file). Business logic must never read ``os.environ`` directly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config/settings.py -> project root is three levels above ``app``.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

LLMProvider = Literal["gemini", "openai_compatible", "extractive"]
DeviceOption = Literal["auto", "cpu", "cuda", "mps"]


class Settings(BaseSettings):
    """Typed application settings loaded from the environment."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application -------------------------------------------------------
    app_name: str = "AI Healthcare Assistant"
    app_version: str = "1.0.0"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        description="Comma-separated list of allowed CORS origins.",
    )
    documents_admin_token: SecretStr | None = Field(
        default=None,
        description="If set, document ingest/delete endpoints require the X-Admin-Token header.",
    )

    # --- LLM ---------------------------------------------------------------
    llm_provider: LLMProvider = "gemini"
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_compatible_base_url: str | None = None
    openai_compatible_api_key: SecretStr | None = None
    openai_compatible_model: str | None = None
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_output_tokens: int = Field(default=1024, ge=128, le=8192)
    llm_reasoning_effort: Literal["low", "medium", "high"] | None = Field(
        default=None, description="For reasoning models (e.g. gpt-oss on Groq); lower = faster."
    )
    llm_structured_method: Literal["function_calling", "json_schema", "json_mode"] = Field(
        default="function_calling",
        description="How OpenAI-compatible models return structured answers. json_schema is most reliable on Groq gpt-oss.",
    )
    llm_fallback_model: str | None = Field(
        default=None, description="Second model used immediately if the main one is rate-limited or fails."
    )
    research_use_llm: bool = True
    validation_use_llm: bool = False

    # --- Embeddings --------------------------------------------------------
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: DeviceOption = "auto"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_num_threads: int = Field(
        default=0, ge=0, description="Torch CPU threads; 0 keeps the library default."
    )
    preload_embedding_model: bool = True

    # --- Vector store / RAG ------------------------------------------------
    chroma_persist_dir: Path = PROJECT_ROOT / "data" / "chroma"
    chroma_collection: str = "medical_documents"
    documents_dir: Path = PROJECT_ROOT / "data" / "medical_documents"
    chunk_size: int = Field(default=800, ge=200, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    min_chunk_chars: int = Field(default=40, ge=0)
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    retrieval_min_score: float = Field(
        default=0.35, ge=0.0, le=1.0, description="Minimum cosine similarity for a chunk."
    )
    pdf_page_batch_size: int = Field(default=20, ge=1, le=500)
    max_upload_mb: int = Field(default=25, ge=1, le=200)

    # --- Concurrency -------------------------------------------------------
    max_workers: int = Field(default=2, ge=1, le=32)
    max_concurrent_requests: int = Field(default=4, ge=1, le=64)
    request_queue_timeout_seconds: float = Field(default=10.0, ge=0)

    # --- Validation & safety ----------------------------------------------
    max_query_chars: int = Field(default=1000, ge=10, le=10000)
    max_validation_retries: int = Field(default=1, ge=0, le=3)
    grounding_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    max_unsupported_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    emergency_number: str = "112"
    mental_health_helpline: str = "Tele-MANAS 14416"

    # --- Conversational assistant -------------------------------------------
    assistant_name: str = "Mira"
    hospital_name: str = Field(default="", description="Optional, used in the greeting: 'from <hospital>'.")
    assistant_max_turns: int = Field(default=30, ge=2, le=100, description="Messages of history sent to the LLM.")
    assistant_max_output_tokens: int = Field(default=1500, ge=256, le=8192)
    assistant_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    assistant_model: str | None = Field(default=None, description="Override the model for the assistant only.")
    openfda_enabled: bool = Field(default=True, description="Attach FDA label facts to suggested medicines.")
    openfda_timeout_seconds: float = Field(default=4.0, gt=0)
    # "Connect to a doctor": a phone number and/or a teleconsultation / booking page.
    doctor_phone: str = ""
    doctor_booking_url: str = "https://esanjeevani.mohfw.gov.in"
    doctor_label: str = "eSanjeevani – free government teleconsultation"

    # --- Voice (speech-to-text / text-to-speech) ----------------------------
    # "browser" = Web Speech API in the user's browser (free, no key, quality varies).
    stt_provider: Literal["browser", "deepgram", "groq"] = "browser"
    tts_provider: Literal["browser", "deepgram", "elevenlabs", "groq"] = "browser"
    voice_timeout_seconds: float = Field(default=20.0, gt=0)
    max_audio_mb: int = Field(default=10, ge=1, le=50)
    max_tts_chars: int = Field(default=2000, ge=100, le=5000)
    deepgram_api_key: SecretStr | None = None
    deepgram_stt_model: str = "nova-3-medical"
    deepgram_tts_voice: str = "aura-2-thalia-en"
    groq_api_key: SecretStr | None = None
    groq_stt_model: str = "whisper-large-v3-turbo"
    groq_tts_model: str = "canopylabs/orpheus-v1-english"
    groq_tts_voice: str = "hannah"
    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"
    elevenlabs_model: str = "eleven_flash_v2_5"

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_smaller_than_chunk(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 800)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        """CORS origins as a list."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def llm_configured(self) -> bool:
        """Whether the selected LLM provider has the credentials it needs."""
        if self.llm_provider == "gemini":
            return bool(self.google_api_key and self.google_api_key.get_secret_value())
        if self.llm_provider == "openai_compatible":
            if not (self.openai_compatible_base_url and self.openai_compatible_model):
                return False
            # Hosted APIs need a key; local servers (Ollama, LM Studio) do not.
            local = any(h in self.openai_compatible_base_url for h in ("localhost", "127.0.0.1", "[::1]"))
            has_key = bool(self.openai_compatible_api_key and self.openai_compatible_api_key.get_secret_value())
            return local or has_key
        return True  # extractive mode needs no credentials


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()

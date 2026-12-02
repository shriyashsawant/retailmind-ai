import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from ..config import LLM_API_KEY_ENV, LLM_MODEL, LLM_MODEL_ENV

load_dotenv()


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM API is not configured correctly."""


class LLMError(RuntimeError):
    """Raised when the LLM call fails or returns no text."""


class LLMClient:
    """Simple Gemini client using LangChain init_chat_model."""

    def __init__(self, model=None, api_key=None, transport=None, environ=None):
        self.environ = environ if environ is not None else os.environ
        self.model = model or self.environ.get(LLM_MODEL_ENV) or LLM_MODEL
        self.api_key = api_key or self.environ.get(LLM_API_KEY_ENV) or self.environ.get("GEMINI_API_KEY")
        self._transport = transport
        self._chat_model = None
        if self._transport is None and not self.api_key:
            raise LLMConfigurationError(
                f"Set {LLM_API_KEY_ENV} (or GEMINI_API_KEY) before using the LLM API."
            )

    def __repr__(self):
        return f"LLMClient(model={self.model!r}, api_key='***')"

    def _get_model(self):
        if self._chat_model is None:
            self._chat_model = init_chat_model(
                self.model,
                model_provider="google_genai",
                api_key=self.api_key,
            )
        return self._chat_model

    def as_langchain_model(self):
        """Return the configured LangChain model for integrations such as RAGAS."""
        return self._get_model()

    def chat(self, messages, max_tokens=300, temperature=0.2):
        if not messages:
            raise ValueError("messages must contain at least one message")
        if self._transport is not None:
            text = self._transport(messages=messages, model=self.model, max_tokens=max_tokens, temperature=temperature)
        else:
            model = self._get_model()
            try:
                response = model.invoke(messages, max_tokens=max_tokens, temperature=temperature)
            except TypeError:
                response = model.invoke(messages)
            text = getattr(response, "content", response)
            if isinstance(text, list):
                text = "".join(part.get("text", str(part)) if isinstance(part, dict) else str(part) for part in text)
        if not isinstance(text, str) or not text.strip():
            raise LLMError("The LLM returned an empty response.")
        return text.strip()

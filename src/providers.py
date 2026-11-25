from math import isfinite
from typing import Any

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from src.config import AppConfig


class ProviderError(RuntimeError):
    """Safe, user-facing provider initialization or connectivity error."""


def initialize_chat_model(config: AppConfig) -> ChatGoogleGenerativeAI:
    if not config.gemini_api_key:
        raise ProviderError("Gemini API key is missing.")
    if not config.chat_model:
        raise ProviderError("CHAT_MODEL is missing.")

    try:
        return ChatGoogleGenerativeAI(
            model=config.chat_model,
            api_key=config.gemini_api_key,
            request_timeout=config.chat_timeout_seconds,
        )
    except Exception as error:
        raise ProviderError(
            "Gemini chat model could not be initialized."
        ) from error


def initialize_embedding_model(
    config: AppConfig,
) -> GoogleGenerativeAIEmbeddings:
    if not config.gemini_api_key:
        raise ProviderError("Gemini API key is missing.")
    if not config.embedding_model:
        raise ProviderError("EMBEDDING_MODEL is missing.")

    try:
        return GoogleGenerativeAIEmbeddings(
            model=config.embedding_model,
            api_key=config.gemini_api_key,
        )
    except Exception as error:
        raise ProviderError(
            "Gemini embedding model could not be initialized."
        ) from error


def smoke_test_chat(model: ChatGoogleGenerativeAI) -> str:
    try:
        response = model.invoke("Reply with the single word OK.")
        content = getattr(response, "content", "")
        if isinstance(content, str):
            has_text = bool(content.strip())
        elif isinstance(content, list):
            has_text = any(
                isinstance(block, dict)
                and isinstance(block.get("text"), str)
                and bool(block["text"].strip())
                for block in content
            )
        else:
            has_text = False

        if not has_text:
            raise ProviderError("Gemini chat smoke test returned no text.")
        return "Chat connectivity passed"
    except ProviderError:
        raise
    except Exception as error:
        raise ProviderError(
            "Gemini chat connectivity test failed."
        ) from error


def smoke_test_embedding(
    model: GoogleGenerativeAIEmbeddings,
) -> dict[str, Any]:
    try:
        vector = model.embed_query("HR policy")
        if not vector:
            raise ProviderError("Gemini embedding smoke test returned an empty vector.")
        if not all(isinstance(value, (int, float)) and isfinite(value) for value in vector):
            raise ProviderError("Gemini embedding smoke test returned invalid values.")
        return {
            "passed": True,
            "dimensions": len(vector),
        }
    except ProviderError:
        raise
    except Exception as error:
        raise ProviderError(
            "Gemini embedding connectivity test failed."
        ) from error


def run_provider_smoke_test(config: AppConfig) -> dict[str, Any]:
    chat_model = initialize_chat_model(config)
    embedding_model = initialize_embedding_model(config)

    chat_status = smoke_test_chat(chat_model)
    embedding_status = smoke_test_embedding(embedding_model)

    return {
        "chat": chat_status,
        "embedding": embedding_status,
    }

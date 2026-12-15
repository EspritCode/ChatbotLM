"""LLM / embedding providers supported by ChatbotLM.

Every provider is described by the ``Provider`` dataclass below.  The actual
LangChain integration modules are imported lazily inside ``build_llm`` and
``build_embeddings`` so that this module (and the provider list in the UI) can
be imported even when an optional package is not installed yet.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Tuple

OPENAI_COMPATIBLE = "openai"
ANTHROPIC = "anthropic"
GOOGLE = "google"


class ProviderConfigError(RuntimeError):
    """Raised when a provider is missing configuration (key, package, ...)."""


@dataclass(frozen=True)
class Provider:
    key: str
    label: str
    kind: str
    default_model: str
    default_base_url: str = ""
    api_key_env: str = ""
    requires_api_key: bool = True
    default_embedding_model: str = "text-embedding-3-small"
    help: str = ""

    @property
    def is_local(self) -> bool:
        return not self.requires_api_key


PROVIDERS: Dict[str, Provider] = {
    "openai": Provider(
        key="openai",
        label="OpenAI",
        kind=OPENAI_COMPATIBLE,
        default_model="gpt-4o-mini",
        default_base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
    ),
    "ollama": Provider(
        key="ollama",
        label="Ollama (local)",
        # Ollama exposes an OpenAI-compatible API on /v1 (since 0.1.24), which
        # avoids importing the heavy `ollama` Python package.
        kind=OPENAI_COMPATIBLE,
        default_model="llama3.2",
        default_base_url="http://localhost:11434/v1",
        requires_api_key=False,
        default_embedding_model="nomic-embed-text",
        help="Run `ollama serve` and pull a model, e.g. `ollama pull llama3.2`.",
    ),
    "lmstudio": Provider(
        key="lmstudio",
        label="LM Studio (local)",
        kind=OPENAI_COMPATIBLE,
        default_model="local-model",
        default_base_url="http://localhost:1234/v1",
        requires_api_key=False,
        default_embedding_model="text-embedding-nomic-embed-text-v1.5",
        help="In LM Studio start the local server (Developer tab) and load a model.",
    ),
    "llamacpp": Provider(
        key="llamacpp",
        label="llama.cpp (local)",
        kind=OPENAI_COMPATIBLE,
        default_model="local-model",
        default_base_url="http://localhost:8080/v1",
        requires_api_key=False,
        default_embedding_model="local-model",
        help="Start `llama-server -m model.gguf --port 8080 --embeddings`.",
    ),
    "openrouter": Provider(
        key="openrouter",
        label="OpenRouter",
        kind=OPENAI_COMPATIBLE,
        default_model="openai/gpt-4o-mini",
        default_base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
    ),
    "mistral": Provider(
        key="mistral",
        label="Mistral AI",
        kind=OPENAI_COMPATIBLE,
        # Mistral exposes an OpenAI-compatible endpoint, but uses the native
        # package for embeddings below.
        default_model="mistral-small-latest",
        default_base_url="https://api.mistral.ai/v1",
        api_key_env="MISTRAL_API_KEY",
        default_embedding_model="mistral-embed",
    ),
    "claude": Provider(
        key="claude",
        label="Anthropic Claude",
        kind=ANTHROPIC,
        default_model="claude-sonnet-4-5",
        default_base_url="",
        api_key_env="ANTHROPIC_API_KEY",
        # Anthropic has no embeddings endpoint: fall back to another provider.
    ),
    "deepseek": Provider(
        key="deepseek",
        label="DeepSeek",
        kind=OPENAI_COMPATIBLE,
        default_model="deepseek-chat",
        default_base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
    ),
    "gemini": Provider(
        key="gemini",
        label="Google Gemini",
        kind=GOOGLE,
        default_model="gemini-2.5-flash",
        default_base_url="",
        api_key_env="GEMINI_API_KEY",
        default_embedding_model="models/gemini-embedding-001",
    ),
    "nvidia": Provider(
        key="nvidia",
        label="NVIDIA (NIM)",
        kind=OPENAI_COMPATIBLE,
        default_model="meta/llama-3.3-70b-instruct",
        default_base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_API_KEY",
        default_embedding_model="nvidia/nv-embedqa-e5-v5",
    ),
    "freellmapi": Provider(
        key="freellmapi",
        label="FreeLLMAPI",
        kind=OPENAI_COMPATIBLE,
        default_model="auto",
        default_base_url="http://localhost:3001/v1",
        api_key_env="FREELLMAPI_API_KEY",
        default_embedding_model="auto",
        help=(
            "Self-hosted OpenAI-compatible router (github.com/tashfeenahmed/"
            "freellmapi). Default URL is the local server; change it if you "
            "deployed FreeLLMAPI elsewhere. `auto` lets it pick a model."
        ),
    ),
}

DEFAULT_PROVIDER = "openai"


def get_provider(key: str) -> Provider:
    try:
        return PROVIDERS[key]
    except KeyError as exc:
        raise ProviderConfigError(f"Unknown provider: {key!r}") from exc


def env_value(name: str) -> str:
    """Read an environment variable, ignoring the old placeholder value."""
    if not name:
        return ""
    value = os.environ.get(name, "").strip()
    if not value or "enter your" in value.lower():
        return ""
    return value


def mask_key(key: str) -> str:
    if not key:
        return "not set"
    if len(key) <= 8:
        return "set"
    return f"{key[:4]}…{key[-4:]}"


def is_free_model(model: str) -> bool:
    """Whether a model id looks like a no-cost model (e.g. OpenRouter ``:free``)."""
    name = (model or "").strip().lower()
    return name.endswith(":free") or name.endswith("-free") or name.endswith("/free")


def model_label(provider_key: str, model: str) -> str:
    """Display label used in the model dropdown, marking free models."""
    if is_free_model(model) or (provider_key == "freellmapi" and model == "auto"):
        return f"free · {model}"
    return model


def _require_package(module: str, package: str, extra: str = ""):
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        packages = f"{package} {extra}".strip()
        raise ProviderConfigError(
            f"Missing package `{package}`. Install it with `pip install {packages}`."
        ) from exc


def build_llm(
    provider_key: str,
    *,
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    temperature: float = 0.0,
):
    """Create a LangChain chat model for the selected provider."""
    provider = get_provider(provider_key)
    model = (model or provider.default_model).strip()
    base_url = (base_url or provider.default_base_url).strip()
    api_key = (api_key or env_value(provider.api_key_env)).strip()

    if provider.kind == ANTHROPIC:
        _require_package("langchain_anthropic", "langchain-anthropic")
        from langchain_anthropic import ChatAnthropic

        if not api_key:
            raise ProviderConfigError(
                "Claude needs an API key. Paste one or set ANTHROPIC_API_KEY."
            )
        kwargs = {
            "model": model,
            "api_key": api_key,
            "temperature": temperature,
            "max_tokens": 1024,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatAnthropic(**kwargs)

    if provider.kind == GOOGLE:
        _require_package("langchain_google_genai", "langchain-google-genai")
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = api_key or env_value("GOOGLE_API_KEY")
        if not api_key:
            raise ProviderConfigError(
                "Gemini needs an API key. Paste one or set GEMINI_API_KEY."
            )
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )

    # OpenAI-compatible endpoints: OpenAI, Ollama, LM Studio, llama.cpp,
    # OpenRouter, Mistral, DeepSeek, FreeLLMAPI.
    _require_package("langchain_openai", "langchain-openai")
    from langchain_openai import ChatOpenAI

    if provider.requires_api_key and not api_key:
        raise ProviderConfigError(
            f"{provider.label} needs an API key. Paste one or set "
            f"{provider.api_key_env}."
        )

    kwargs = {
        "model": model,
        "temperature": temperature,
        "api_key": api_key or "not-needed",
    }
    if base_url:
        kwargs["base_url"] = base_url
    if provider.key == "openrouter":
        kwargs["default_headers"] = {
            "HTTP-Referer": "https://github.com/ChatTeach/ChatWithPDF",
            "X-Title": "ChatbotLM",
        }
    return ChatOpenAI(**kwargs)


EMBEDDING_CHOICES: Dict[str, str] = {
    "auto": "Auto (follow provider)",
    "openai": "OpenAI",
    "ollama": "Ollama (local)",
    "mistral": "Mistral",
    "google": "Google Gemini",
    "huggingface": "HuggingFace (local)",
    "endpoint": "OpenAI-compatible endpoint",
}

EMBEDDING_DEFAULT_MODELS: Dict[str, str] = {
    "openai": "text-embedding-3-small",
    "ollama": "nomic-embed-text",
    "mistral": "mistral-embed",
    "google": "models/gemini-embedding-001",
    "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
}

EMBEDDING_LABELS: Dict[str, str] = {
    "openai": "OpenAI",
    "ollama": "Ollama",
    "mistral": "Mistral",
    "google": "Gemini",
    "huggingface": "HuggingFace",
    "endpoint": "local endpoint",
}


def auto_embedding_kind(provider: Provider) -> str:
    """Pick a sensible default embedding backend for a chat provider."""
    if provider.kind == GOOGLE:
        return "google"
    if provider.key == "ollama":
        return "ollama"
    if provider.key in ("lmstudio", "llamacpp", "nvidia", "freellmapi"):
        return "endpoint"
    if provider.key == "mistral":
        return "mistral"
    if provider.key == "openai":
        return "openai"
    # OpenRouter, DeepSeek and Claude do not serve embeddings.
    if env_value("OPENAI_API_KEY"):
        return "openai"
    if env_value("MISTRAL_API_KEY"):
        return "mistral"
    if env_value("GEMINI_API_KEY") or env_value("GOOGLE_API_KEY"):
        return "google"
    # Last resort: a local Ollama instance.
    return "ollama"


def default_embedding_model(provider: Provider, kind: str) -> str:
    if kind == "endpoint":
        return provider.default_embedding_model
    return EMBEDDING_DEFAULT_MODELS[kind]


def build_embeddings(
    kind: str,
    model: str = "",
    *,
    api_key: str = "",
    base_url: str = "",
) -> Tuple[object, str]:
    """Create the embedding model for an explicitly selected backend.

    ``kind`` is ``openai``, ``ollama``, ``mistral``, ``google``,
    ``huggingface`` or ``endpoint`` (an OpenAI-compatible server). The
    backend is independent from the chat provider: you can chat through
    OpenRouter and embed with a local Ollama model, for example.
    """
    kind = (kind or "ollama").strip()
    api_key = (api_key or "").strip()
    base_url = (base_url or "").strip()
    if kind not in EMBEDDING_DEFAULT_MODELS and kind != "endpoint":
        raise ProviderConfigError(f"Unknown embedding backend: {kind!r}")
    model = (model or EMBEDDING_DEFAULT_MODELS.get(kind, "")).strip()
    if kind == "endpoint" and not model:
        raise ProviderConfigError("Choose an embedding model for the endpoint.")

    if kind in ("openai", "endpoint", "ollama"):
        _require_package("langchain_openai", "langchain-openai")
        from langchain_openai import OpenAIEmbeddings

        if kind == "endpoint" and not base_url:
            raise ProviderConfigError("The local embedding server needs a base URL.")
        if kind == "openai" and not api_key:
            raise ProviderConfigError(
                "OpenAI embeddings need an API key (OPENAI_API_KEY)."
            )

        if kind == "ollama":
            base_url = base_url or "http://localhost:11434/v1"
            api_key = api_key or "not-needed"
            label = f"Ollama · {model}"
            tokenize = False
        elif kind == "endpoint":
            api_key = api_key or "not-needed"
            label = f"Local endpoint · {model}"
            tokenize = False
        else:
            label = f"OpenAI · {model}"
            tokenize = True

        kwargs = {
            "model": model,
            "api_key": api_key,
            "check_embedding_ctx_length": tokenize,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAIEmbeddings(**kwargs), label

    if kind == "mistral":
        _require_package("langchain_mistralai", "langchain-mistralai")
        from langchain_mistralai import MistralAIEmbeddings

        if not api_key:
            raise ProviderConfigError(
                "Mistral embeddings need a Mistral API key (MISTRAL_API_KEY)."
            )
        kwargs = {"model": model, "api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return MistralAIEmbeddings(**kwargs), f"Mistral · {model}"

    if kind == "google":
        _require_package("langchain_google_genai", "langchain-google-genai")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if not api_key:
            raise ProviderConfigError(
                "Gemini embeddings need a Google API key (GEMINI_API_KEY)."
            )
        return (
            GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key),
            f"Gemini · {model}",
        )

    # HuggingFace: runs locally, downloads the model on first use.
    _require_package("langchain_huggingface", "langchain-huggingface", "sentence-transformers")
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model), f"HuggingFace · {model}"


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------

# Tokens used to keep non-chat models out of the chat model picker, and to
# keep only embedding models in the embedding picker.
NON_CHAT_TOKENS = (
    "embed",
    "whisper",
    "tts",
    "dall-e",
    "moderation",
    "transcribe",
    "audio",
    "rerank",
    "guard",
    "bge",
    "clip",
    "sora",
    "image",
    "realtime",
    "ocr",
)
EMBEDDING_TOKENS = ("embed", "bge", "minilm", "e5", "gte", "nomic-embed")


def _dedupe(values: List[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _filter_models(models: List[str], kind: str) -> List[str]:
    result = []
    for model in models:
        lowered = model.lower()
        if kind == "embedding":
            if any(token in lowered for token in EMBEDDING_TOKENS):
                result.append(model)
        elif not any(token in lowered for token in NON_CHAT_TOKENS):
            result.append(model)
    return result


def _v1_root(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    return base_url


def _get_json(url: str, headers: Dict[str, str] | None = None, timeout: float = 10):
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace").strip()[:300]
        except Exception:  # noqa: BLE001 - best effort error detail
            pass
        message = f"{url} returned HTTP {exc.code}."
        if body:
            message += f" {body}"
        raise ProviderConfigError(message) from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise ProviderConfigError(f"Could not reach {url}: {exc}") from exc


def _ollama_models(base_url: str, kind: str, timeout: float) -> List[str]:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    names: List[str] = []
    errors: List[str] = []
    # /api/ps returns the currently loaded models first, so the defaults below
    # follow what the server is actually running.
    for path in ("/api/ps", "/api/tags"):
        try:
            payload = _get_json(root + path, timeout=min(timeout, 5))
        except ProviderConfigError as exc:
            errors.append(str(exc))
            continue
        for entry in payload.get("models") or []:
            name = entry.get("name") or entry.get("model")
            if name:
                names.append(name)
    if not names:
        try:
            payload = _get_json(_v1_root(base_url) + "/models", timeout=timeout)
            names = [
                entry.get("id")
                for entry in payload.get("data") or []
                if isinstance(entry, dict) and entry.get("id")
            ]
        except ProviderConfigError as exc:
            errors.append(str(exc))
    if not names and errors:
        raise ProviderConfigError(errors[-1])
    return _filter_models(_dedupe(names), kind)


def _compatible_models(
    base_url: str,
    api_key: str,
    kind: str,
    timeout: float,
) -> List[str]:
    """List models from any OpenAI-compatible ``/v1/models`` endpoint."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = _get_json(_v1_root(base_url) + "/models", headers=headers, timeout=timeout)
    entries = payload.get("data") or payload.get("models") or []
    if isinstance(entries, dict):
        entries = list(entries.values())
    models: List[str] = []
    for entry in entries:
        if isinstance(entry, str):
            models.append(entry)
        elif isinstance(entry, dict):
            name = entry.get("id") or entry.get("name") or entry.get("model")
            if isinstance(name, str):
                models.append(name)
    return _filter_models(_dedupe(models), kind)


def list_endpoint_models(
    base_url: str,
    *,
    api_key: str = "",
    kind: str = "chat",
    timeout: float = 10,
) -> List[str]:
    """List models on an arbitrary OpenAI-compatible server.

    Used by the embedding picker so embeddings can point at any local server
    independently of the chat provider.
    """
    kind = "embedding" if kind == "embedding" else "chat"
    base_url = (base_url or "").strip()
    if not base_url:
        raise ProviderConfigError("Enter the endpoint's base URL to list its models.")
    return _compatible_models(base_url, api_key, kind, timeout)


def list_models(
    provider_key: str,
    *,
    api_key: str = "",
    base_url: str = "",
    kind: str = "chat",
    timeout: float = 10,
) -> List[str]:
    """Fetch the model ids exposed by a provider.

    ``kind`` is ``"chat"`` or ``"embedding"``; the result is filtered so the
    chat picker does not show embedding/audio/image models and the embedding
    picker only shows embedding models.
    """
    provider = get_provider(provider_key)
    kind = "embedding" if kind == "embedding" else "chat"
    api_key = (api_key or env_value(provider.api_key_env)).strip()
    base_url = (base_url or provider.default_base_url).strip()

    if provider.kind == ANTHROPIC:
        if not api_key:
            raise ProviderConfigError("Anthropic needs an API key to list models.")
        root = base_url or "https://api.anthropic.com"
        if not root.endswith("/v1"):
            root += "/v1"
        payload = _get_json(
            root + "/models",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            timeout=timeout,
        )
        models = [
            entry.get("id")
            for entry in payload.get("data") or []
            if isinstance(entry, dict) and entry.get("id")
        ]
        return _filter_models(_dedupe(models), kind)

    if provider.kind == GOOGLE:
        if not api_key:
            raise ProviderConfigError("Gemini needs an API key to list models.")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models?key="
            + urllib.parse.quote(api_key)
        )
        payload = _get_json(url, timeout=timeout)
        wanted = "embedContent" if kind == "embedding" else "generateContent"
        models = []
        for entry in payload.get("models") or []:
            methods = entry.get("supportedGenerationMethods") or []
            name = entry.get("name") or ""
            if not name or wanted not in methods:
                continue
            if kind == "chat":
                name = name.removeprefix("models/")
            models.append(name)
        return _dedupe(models)

    if provider.key == "ollama":
        return _ollama_models(base_url, kind, timeout)

    if provider.requires_api_key and not api_key:
        raise ProviderConfigError(
            f"{provider.label} needs an API key to list models."
        )

    return _compatible_models(base_url, api_key, kind, timeout)

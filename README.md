# ChatbotLM
Discute avec ton document. 📚

Ask questions about your documents with the LLM provider of your choice:
OpenAI, **Ollama**, **LM Studio**, **llama.cpp**, **OpenRouter**, **Mistral**,
**Claude**, **DeepSeek**, **Gemini**, **NVIDIA (NIM)** and **FreeLLMAPI**.

# Installation

git clone https://github.com/EspritCode/ChatbotLM.git

pip install -r requirements.txt

#Run

streamlit run app.py

# Providers

Pick a provider in the sidebar, then set the model, base URL and API key.
Keys can also be provided through environment variables.

| Provider       | Default model             | Base URL                          | API key env var       |
| -------------- | ------------------------- | --------------------------------- | --------------------- |
| OpenAI         | `gpt-4o-mini`             | `https://api.openai.com/v1`        | `OPENAI_API_KEY`      |
| Ollama         | `llama3.2`                | `http://localhost:11434/v1`        | *not required*        |
| LM Studio      | `local-model`             | `http://localhost:1234/v1`         | *not required*        |
| llama.cpp      | `local-model`             | `http://localhost:8080/v1`         | *not required*        |
| OpenRouter     | `openai/gpt-4o-mini`      | `https://openrouter.ai/api/v1`     | `OPENROUTER_API_KEY`  |
| Mistral AI     | `mistral-small-latest`    | `https://api.mistral.ai/v1`        | `MISTRAL_API_KEY`     |
| Claude         | `claude-sonnet-4-5`       | *SDK default*                      | `ANTHROPIC_API_KEY`   |
| DeepSeek       | `deepseek-chat`           | `https://api.deepseek.com/v1`      | `DEEPSEEK_API_KEY`    |
| Google Gemini  | `gemini-2.5-flash`        | *SDK default*                      | `GEMINI_API_KEY`      |
| NVIDIA (NIM)   | `meta/llama-3.3-70b-instruct` | `https://integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY` |
| FreeLLMAPI     | `auto`                    | `http://localhost:3001/v1`         | `FREELLMAPI_API_KEY`  |

All model names, base URLs and keys are editable in the sidebar, so new models
and proxy endpoints work without code changes. API keys you paste are saved on
this machine (see [Saved API keys](#saved-api-keys)), so you only enter them
once.

## Automatic model list

The model dropdown is filled from the provider itself:

- **Ollama** defaults to the model currently loaded/running on the server
  (`/api/ps`, then `/api/tags`).
- **OpenAI, OpenRouter, Mistral, NVIDIA, DeepSeek, FreeLLMAPI, LM Studio,
  llama.cpp** expose their models through their `/v1/models` endpoint.
- **Claude** and **Gemini** use their native model-listing APIs.

As soon as an API key is set (or the local server is reachable), the full model
list appears in the dropdown; type in it to filter. Free models (for example
OpenRouter's `:free` models) are marked with a `free ·` prefix. Use **Refresh
model list** to clear the 5-minute cache. If the list cannot be fetched, a text
field lets you enter the model name manually.

## Local providers

- **Ollama**: `ollama serve` then pull a model, e.g. `ollama pull llama3.2`.
  ChatbotLM uses Ollama's OpenAI-compatible `/v1` API and picks the model
  currently loaded on the server by default. Embeddings default to
  `nomic-embed-text` (`ollama pull nomic-embed-text`), with the embedding
  dropdown listing the embedding models pulled locally. Ollama can also serve
  embeddings while you chat through a different provider.
- **LM Studio**: enable the local server in the Developer tab and load a chat
  model plus an embedding model (e.g. `text-embedding-nomic-embed-text-v1.5`).
- **llama.cpp**: `llama-server -m model.gguf --port 8080 --embeddings`.
  `--embeddings` is needed to index the PDFs.

## Embeddings

The "Embeddings" section controls how PDFs are indexed and is independent of
the chat provider. You can, for example, chat through OpenRouter and index with
a local Ollama model.

- **Auto (follow provider)** uses the provider's own embedding API when it has
  one (OpenAI, Mistral, Gemini, Ollama, local servers) and otherwise falls back
  to OpenAI if `OPENAI_API_KEY` is set, or to a local Ollama instance.
- Choose **OpenAI**, **Ollama (local)**, **Mistral**, **Google Gemini**,
  **HuggingFace (local)** or **OpenAI-compatible endpoint** explicitly. Each
  backend has its own model list and, when needed, its own base URL and API
  key, so the chat provider does not restrict the embedding choice.
- Ollama embeddings default to `nomic-embed-text` and use
  `http://localhost:11434/v1`, even when you chat through another provider.
- The endpoint option accepts any OpenAI-compatible embedding server (LM
  Studio, llama.cpp, vLLM, ...).

Changing any embedding setting re-indexes the uploaded PDFs automatically.

## Saved API keys

Keys typed into the sidebar are saved in a local JSON file, so they are
prefilled the next time you start the app:

- Windows: `%APPDATA%\ChatWithPDF\config.json`
- Linux / macOS: `~/.config/ChatWithPDF/config.json`
- Set `CHATWITHPDF_CONFIG` to use a different path.

The file stores keys as plain text and is intended for a local, single-user
installation. Clear a key field and press Enter to remove that saved key.
Environment variables keep working as a fallback.

## Avatars

The chat avatars come from the local `assets/` folder:

- `assets/robot.png` — chatbot avatar
- `assets/utilisateur.png` — user avatar

Replace those files to customize the icons. They are embedded as data URIs
(once, in the page CSS) so they display without a separate static file server.
If a file is missing, the app falls back to the original remote image.

## Deleting documents

Each indexed document is listed in the sidebar with a delete button. Deleting
one removes its chunks and rebuilds the FAISS index (and therefore its
embeddings) from the remaining documents. Deleting the last one — or using
**Delete all documents** — clears the vector store and the conversation
entirely.

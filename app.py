import streamlit as st
from PyPDF2 import PdfReader

import settings_store

try:  # LangChain 1.x moved the legacy chains to langchain-classic.
    from langchain_classic.chains import ConversationalRetrievalChain
    from langchain_classic.memory import ConversationBufferMemory
except ImportError:  # LangChain < 1.0
    from langchain.chains import ConversationalRetrievalChain
    from langchain.memory import ConversationBufferMemory

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter

from htmlTemplates import bot_template, css, user_template
from providers import (
    DEFAULT_PROVIDER,
    EMBEDDING_CHOICES,
    EMBEDDING_DEFAULT_MODELS,
    EMBEDDING_LABELS,
    GOOGLE,
    PROVIDERS,
    auto_embedding_kind,
    build_embeddings,
    build_llm,
    env_value,
    get_provider,
    list_endpoint_models,
    list_models,
    mask_key,
    model_label,
)


@st.cache_data(ttl=300, show_spinner=False)
def load_models(provider_key, base_url, api_key, kind="chat"):
    """Fetch a provider's model list, caching failures as well as successes."""
    try:
        if provider_key == "endpoint":
            return list_endpoint_models(
                base_url,
                api_key=api_key,
                kind=kind,
            ), ""
        return list_models(
            provider_key,
            api_key=api_key,
            base_url=base_url,
            kind=kind,
        ), ""
    except Exception as exc:  # noqa: BLE001 - shown to the user as a caption
        return [], str(exc)


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text


def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n", chunk_size=1000, chunk_overlap=200, length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


def get_vectorstore(text_chunks, embeddings):
    return FAISS.from_texts(texts=text_chunks, embedding=embeddings)


def get_conversation_chain(vectorstore, llm):
    memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True, output_key="answer"
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=vectorstore.as_retriever(), memory=memory
    )


def index_documents(documents, settings):
    """Build the FAISS index + conversation chain for the given documents."""
    chunks = [chunk for doc_chunks in documents.values() for chunk in doc_chunks]
    if not chunks:
        raise ValueError("No text to index.")

    # Build the chat model first: a missing key then fails before any
    # (paid) embedding requests are made.
    llm = build_llm(
        settings["provider_key"],
        api_key=settings["api_key"],
        base_url=settings["base_url"],
        model=settings["model"],
        temperature=settings["temperature"],
    )
    embeddings, label = build_embeddings(
        settings["embedding_kind"],
        settings["embedding_model"],
        api_key=settings["embedding_api_key"],
        base_url=settings["embedding_base_url"],
    )
    vectorstore = get_vectorstore(chunks, embeddings)
    return vectorstore, get_conversation_chain(vectorstore, llm), label


def message_text(message):
    """Normalise LangChain message content (str or list of blocks) to text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def handle_userinput(user_question):
    if st.session_state.conversation is None:
        st.info("Add a PDF first, then ask your question.")
        return

    try:
        response = st.session_state.conversation({"question": user_question})
    except Exception as exc:  # noqa: BLE001 - network / provider errors
        st.error(f"The model call failed: {exc}")
        return
    st.session_state.chat_history = response["chat_history"]


def render_chat_history():
    for i, message in enumerate(st.session_state.chat_history or []):
        template = user_template if i % 2 == 0 else bot_template
        st.write(
            template.replace("{{MSG}}", message_text(message)),
            unsafe_allow_html=True,
        )


def set_flash(message):
    st.session_state.flash = message


def reset_index(keep_documents=False):
    st.session_state.vectorstore = None
    st.session_state.conversation = None
    st.session_state.llm_signature = None
    st.session_state.embedding_signature = None
    st.session_state.embedding_error_signature = None
    st.session_state.chat_history = None
    if not keep_documents:
        st.session_state.documents = {}


def delete_document(name, settings):
    """Remove a document and rebuild (or clear) the embeddings."""
    documents = dict(st.session_state.documents)
    documents.pop(name, None)
    st.session_state.documents = documents
    reset_index(keep_documents=True)

    if not documents:
        set_flash(f"{name} deleted — embeddings cleared.")
        return

    with st.spinner("Rebuilding embeddings..."):
        try:
            vectorstore, conversation, label = index_documents(documents, settings)
        except Exception as exc:  # noqa: BLE001 - shown as a flash message
            # Never keep an index that still contains the deleted document.
            reset_index(keep_documents=True)
            set_flash(f"{name} deleted, but re-indexing failed: {exc}")
            return
        st.session_state.vectorstore = vectorstore
        st.session_state.conversation = conversation
        st.session_state.llm_signature = llm_signature(settings)
        st.session_state.embedding_signature = embedding_signature(settings)
    set_flash(f"{name} deleted — embeddings rebuilt ({label}).")


def model_picker(provider, models, model_error):
    """Select the chat model, ideally from the provider's live model list."""
    value_key = f"model_value_{provider.key}"
    stored = st.session_state.get(value_key)
    current = stored or provider.default_model

    if models:
        options = list(models)
        if stored is None:
            current = models[0] if provider.key == "ollama" else current
            if current not in options:
                current = options[0]
        elif current not in options:
            options.insert(0, current)

        select_key = f"model_select_{provider.key}"
        if st.session_state.get(select_key) not in options:
            st.session_state[select_key] = current
        model = st.selectbox(
            "Model",
            options,
            format_func=lambda name: model_label(provider.key, name),
            key=select_key,
            help=f"{len(options)} models available — type to filter the list.",
        )
        if st.toggle("Enter a model name manually", key=f"model_manual_{provider.key}"):
            model = st.text_input(
                "Model name",
                value=model,
                key=f"model_text_{provider.key}",
            )
    else:
        model = st.text_input(
            "Model",
            value=current,
            key=f"model_text_{provider.key}",
        )

    if model_error:
        st.caption(f":orange[Model list unavailable — {model_error[:200]}]")
    st.session_state[value_key] = model
    return model


EMBEDDING_LISTING_PROVIDERS = {
    "openai": "openai",
    "ollama": "ollama",
    "mistral": "mistral",
    "google": "gemini",
    "endpoint": "endpoint",
}


def embedding_model_picker(provider, kind, listing_base_url, listing_api_key):
    """Pick the embedding model for the chosen backend.

    The embedding backend is independent of the chat provider, so its model
    list is loaded from that backend's own server (for example a local Ollama
    instance) instead of the provider used for chat.
    """
    listing_key = EMBEDDING_LISTING_PROVIDERS.get(kind, "")
    value_key = f"embedding_value_{kind}"
    stored = st.session_state.get(value_key)

    if kind == "endpoint":
        fallback = provider.default_embedding_model
    else:
        fallback = EMBEDDING_DEFAULT_MODELS.get(kind, "")

    options = []
    needs_key = (
        listing_key
        and listing_key != "endpoint"
        and get_provider(listing_key).requires_api_key
        and not listing_api_key
    )
    if listing_key and not needs_key:
        options, _ = load_models(
            listing_key, listing_base_url, listing_api_key, "embedding"
        )

    if options:
        if stored and stored in options:
            preferred = stored
        elif kind == "ollama":
            nomic = next(
                (name for name in options if name.startswith("nomic-embed-text")),
                None,
            )
            preferred = nomic or (fallback if fallback in options else options[0])
        elif fallback in options:
            preferred = fallback
        elif stored:
            preferred = stored
        else:
            preferred = options[0]
        if preferred not in options:
            options.insert(0, preferred)

        select_key = f"embedding_select_{kind}"
        if st.session_state.get(select_key) not in options:
            st.session_state[select_key] = preferred
        model = st.selectbox(
            "Embedding model",
            options,
            key=select_key,
            help=f"{len(options)} embedding models available.",
        )
    else:
        model = st.text_input(
            "Embedding model (optional)",
            value=stored or "",
            placeholder=fallback,
            key=f"embedding_text_{kind}",
            help=(
                "Used to index the PDFs. Local backends need an embedding model "
                "on that server, e.g. `ollama pull nomic-embed-text`."
            ),
        )

    model = (model or fallback or "").strip()
    st.session_state[value_key] = model
    return model


def provider_sidebar():
    """Render the provider / embeddings selectors and return their settings."""
    st.sidebar.subheader("Model settings")

    provider_key = st.sidebar.selectbox(
        "Provider",
        options=list(PROVIDERS),
        index=list(PROVIDERS).index(DEFAULT_PROVIDER),
        format_func=lambda key: PROVIDERS[key].label,
        key="provider",
    )
    provider = get_provider(provider_key)
    if provider.help:
        st.sidebar.caption(provider.help)

    base_url = provider.default_base_url
    if provider.kind != GOOGLE:
        base_url = st.sidebar.text_input(
            "Base URL",
            value=provider.default_base_url,
            key=f"base_url_{provider_key}",
            help="Leave the default unless you use a proxy or a custom port.",
        )

    api_key = ""
    if provider.api_key_env:
        saved_key = settings_store.get_key("api_keys", provider.key)
        key_default = saved_key or env_value(provider.api_key_env)
        api_key = st.sidebar.text_input(
            "API key",
            value=key_default,
            type="password",
            key=f"api_key_{provider_key}",
            help=(
                "Saved on this machine, so you only enter it once. Leave empty "
                f"to use the {provider.api_key_env} environment variable."
            ),
        )
        api_key = (api_key or "").strip()
        if api_key != key_default:
            settings_store.set_key("api_keys", provider.key, api_key)

    api_key = (api_key or "").strip()
    base_url = (base_url or "").strip()
    missing_key = provider.requires_api_key and not api_key

    models, model_error = [], ""
    if not missing_key:
        models, model_error = load_models(provider_key, base_url, api_key, "chat")
    else:
        model_error = f"enter a key to load the models ({provider.api_key_env})."

    model = model_picker(provider, models, model_error)

    if not missing_key and st.sidebar.button(
        "Refresh model list",
        icon=":material/refresh:",
        key=f"refresh_models_{provider_key}",
    ):
        load_models.clear()
        st.rerun()

    temperature = st.sidebar.slider(
        "Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1
    )

    with st.sidebar.expander("Embeddings", expanded=False):
        embedding_choice = st.selectbox(
            "Embedding backend",
            options=list(EMBEDDING_CHOICES),
            format_func=lambda key: EMBEDDING_CHOICES[key],
            key="embedding_choice",
        )
        embedding_kind = (
            auto_embedding_kind(provider)
            if embedding_choice == "auto"
            else embedding_choice
        )
        st.caption(
            f"Using **{EMBEDDING_LABELS[embedding_kind]}** — independent of the "
            "chat provider."
        )

        embedding_base_url = ""
        if embedding_kind == "ollama":
            default_url = (
                base_url
                if provider.key == "ollama" and base_url
                else "http://localhost:11434/v1"
            )
            embedding_base_url = st.text_input(
                "Embedding base URL",
                value=default_url,
                key="embedding_base_url_ollama",
                help=(
                    "Ollama server used only for embeddings; you can chat "
                    "through a different provider."
                ),
            )
        elif embedding_kind == "endpoint":
            embedding_base_url = st.text_input(
                "Embedding base URL",
                value=base_url,
                placeholder="http://localhost:11434/v1",
                key=f"embedding_base_url_{provider_key}",
                help="Any OpenAI-compatible embedding server.",
            )
        embedding_base_url = (embedding_base_url or "").strip()

        embedding_api_key = ""
        if embedding_kind in ("openai", "mistral", "google"):
            env_name = {
                "openai": "OPENAI_API_KEY",
                "mistral": "MISTRAL_API_KEY",
                "google": "GEMINI_API_KEY",
            }[embedding_kind]
            same_provider = (
                (embedding_kind == "openai" and provider.key == "openai")
                or (embedding_kind == "mistral" and provider.key == "mistral")
                or (embedding_kind == "google" and provider.kind == GOOGLE)
            )
            saved_key = settings_store.get_key(
                "embedding_api_keys", embedding_kind
            )
            key_default = (
                saved_key
                or (api_key if same_provider else "")
                or env_value(env_name)
            )
            embedding_api_key = st.text_input(
                "Embedding API key",
                value=key_default,
                type="password",
                key=f"embedding_api_key_{embedding_kind}",
                help=(
                    "Saved on this machine. Leave empty to use the chat key or "
                    f"{env_name}."
                ),
            )
            embedding_api_key = (embedding_api_key or "").strip()
            if embedding_api_key != key_default:
                settings_store.set_key(
                    "embedding_api_keys", embedding_kind, embedding_api_key
                )
        elif embedding_kind == "endpoint":
            if embedding_base_url == base_url:
                # Same server as the chat provider: reuse its key without
                # copying it into the endpoint-specific saved key.
                embedding_api_key = api_key
                if embedding_base_url and api_key:
                    st.caption("Using the chat provider's API key.")
            else:
                store_name = f"endpoint_{provider_key}"
                saved_key = settings_store.get_key(
                    "embedding_api_keys", store_name
                )
                key_default = saved_key
                embedding_api_key = st.text_input(
                    "Embedding API key (optional)",
                    value=key_default,
                    type="password",
                    key=f"embedding_api_key_endpoint_{provider_key}",
                    help="Only needed when the embedding server requires a key.",
                )
                embedding_api_key = (embedding_api_key or "").strip()
                if embedding_api_key != key_default:
                    settings_store.set_key(
                        "embedding_api_keys", store_name, embedding_api_key
                    )

        embedding_model = embedding_model_picker(
            provider,
            embedding_kind,
            embedding_base_url,
            embedding_api_key,
        )

    st.sidebar.caption(
        f"Chat: **{provider.label}** · "
        f"{model_label(provider.key, model or provider.default_model)}  \n"
        f"Embeddings: **{EMBEDDING_LABELS[embedding_kind]}** · "
        f"`{embedding_model}`  \n"
        f"Key: {mask_key(api_key) if provider.requires_api_key else 'not required'}"
    )

    return {
        "provider_key": provider_key,
        "provider": provider,
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "temperature": temperature,
        "embedding_choice": embedding_choice,
        "embedding_kind": embedding_kind,
        "embedding_model": embedding_model,
        "embedding_base_url": embedding_base_url,
        "embedding_api_key": embedding_api_key,
    }


def main():
    st.set_page_config(page_title="ChatbotLM", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    defaults = {
        "conversation": None,
        "chat_history": None,
        "documents": {},
        "vectorstore": None,
        "llm_signature": None,
        "embedding_signature": None,
        "embedding_error_signature": None,
        "flash": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.header("ChatbotLM :books:")

    with st.sidebar:
        if st.session_state.flash:
            st.success(st.session_state.flash)
            st.session_state.flash = None

        settings = provider_sidebar()

        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Add data'",
            accept_multiple_files=True,
        )
        if st.button("Add data", icon=":material/library_add:"):
            if not pdf_docs:
                st.warning("Upload at least one PDF first.")
            else:
                with st.spinner("Adding data..."):
                    try:
                        parsed = {}
                        for pdf in pdf_docs:
                            text = get_pdf_text([pdf])
                            if text.strip():
                                parsed[pdf.name] = get_text_chunks(text)
                        if not parsed:
                            raise ValueError(
                                "No extractable text found in the uploaded PDF(s)."
                            )

                        documents = dict(st.session_state.documents)
                        documents.update(parsed)
                        vectorstore, conversation, label = index_documents(
                            documents, settings
                        )

                        st.session_state.documents = documents
                        st.session_state.vectorstore = vectorstore
                        st.session_state.conversation = conversation
                        st.session_state.llm_signature = llm_signature(settings)
                        st.session_state.embedding_signature = embedding_signature(
                            settings
                        )
                        st.session_state.embedding_error_signature = None
                        st.session_state.chat_history = None
                        st.success(f"Ready — embeddings: {label}")
                    except Exception as exc:  # noqa: BLE001 - shown to the user
                        st.error(f"Could not add the documents: {exc}")

        st.subheader("Indexed documents")
        if st.session_state.documents:
            for name in list(st.session_state.documents):
                row = st.columns([0.85, 0.15], vertical_alignment="center")
                row[0].caption(name)
                if row[1].button(
                    "",
                    icon=":material/delete:",
                    key=f"delete_doc_{name}",
                    help=f"Delete {name} and its embeddings",
                ):
                    delete_document(name, settings)
                    st.rerun()

            if st.button("Re-index documents", icon=":material/refresh:"):
                with st.spinner("Re-indexing..."):
                    try:
                        vectorstore, conversation, label = index_documents(
                            st.session_state.documents, settings
                        )
                    except Exception as exc:  # noqa: BLE001 - shown to the user
                        st.error(f"Could not re-index the documents: {exc}")
                    else:
                        st.session_state.vectorstore = vectorstore
                        st.session_state.conversation = conversation
                        st.session_state.llm_signature = llm_signature(settings)
                        st.session_state.embedding_signature = embedding_signature(
                            settings
                        )
                        st.session_state.embedding_error_signature = None
                        st.session_state.chat_history = None
                        st.success(f"Re-indexed — embeddings: {label}")

            if st.button("Delete all documents", icon=":material/delete_sweep:"):
                reset_index()
                set_flash("All documents and embeddings were deleted.")
                st.rerun()
        else:
            st.caption("No indexed documents.")

    # Re-index when the embedding settings changed, or rebuild the chain when
    # only the chat model changed.
    if st.session_state.vectorstore is not None:
        current_embedding = embedding_signature(settings)
        current_llm = llm_signature(settings)

        if (
            st.session_state.embedding_signature != current_embedding
            and st.session_state.embedding_error_signature != current_embedding
        ):
            with st.spinner("Re-indexing with the new embeddings..."):
                try:
                    vectorstore, conversation, label = index_documents(
                        st.session_state.documents, settings
                    )
                except Exception as exc:  # noqa: BLE001 - no retry loop
                    st.session_state.embedding_error_signature = current_embedding
                    st.error(f"Could not re-index the documents: {exc}")
                else:
                    st.session_state.vectorstore = vectorstore
                    st.session_state.conversation = conversation
                    st.session_state.llm_signature = current_llm
                    st.session_state.embedding_signature = current_embedding
                    st.session_state.embedding_error_signature = None
                    st.session_state.chat_history = None
                    st.caption(f"Re-indexed — embeddings: {label}")
        elif st.session_state.llm_signature != current_llm:
            try:
                llm = build_llm(
                    settings["provider_key"],
                    api_key=settings["api_key"],
                    base_url=settings["base_url"],
                    model=settings["model"],
                    temperature=settings["temperature"],
                )
                st.session_state.conversation = get_conversation_chain(
                    st.session_state.vectorstore, llm
                )
                st.session_state.llm_signature = current_llm
                st.session_state.chat_history = None
            except Exception as exc:  # noqa: BLE001 - shown to the user
                st.sidebar.error(f"Could not start a conversation: {exc}")

    with st.form("question_form", clear_on_submit=True):
        user_question = st.text_input("Ask a question about your documents:")
        submitted = st.form_submit_button("Ask")
    if submitted and user_question:
        handle_userinput(user_question)

    render_chat_history()

    st.caption("ChatbotLM · Discute avec ton document.")


def llm_signature(settings):
    return (
        settings["provider_key"],
        settings["model"].strip(),
        (settings["base_url"] or "").strip(),
        settings["temperature"],
        settings["api_key"],
    )


def embedding_signature(settings):
    return (
        settings["embedding_kind"],
        (settings["embedding_model"] or "").strip(),
        (settings["embedding_base_url"] or "").strip(),
        settings.get("embedding_api_key", ""),
    )


if __name__ == "__main__":
    main()

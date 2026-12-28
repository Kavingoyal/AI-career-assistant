"""Streamlit chat UI for the V1 AI Career & Interview Agent."""

import streamlit as st

from src.config import ConfigurationError, Settings, load_settings
from src.llm.base import ChatMessage, LLMError
from src.llm.gemini_client import GeminiClient
from src.services.assistant import CareerAssistantService


@st.cache_resource
def build_assistant() -> tuple[CareerAssistantService, Settings]:
    """Initialize config, LLM client, and assistant service once per server."""
    settings = load_settings()
    llm_client = GeminiClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        log_level=settings.log_level,
    )
    assistant = CareerAssistantService(
        llm_client=llm_client,
        max_history_messages=settings.max_history_messages,
        log_level=settings.log_level,
    )
    return assistant, settings


def main() -> None:
    """Render the V1 career mentor chat interface."""
    st.set_page_config(
        page_title="AI Career & Interview Agent",
        page_icon="🎯",
        layout="centered",
    )

    st.title("AI Career & Interview Agent")
    st.caption(
        "V1 — Your personal placement mentor for careers, internships, "
        "DSA, ML, and interview preparation."
    )

    try:
        assistant, settings = build_assistant()
    except ConfigurationError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.subheader("Session Info")
        st.write(f"**Model:** `{settings.gemini_model}`")
        st.write(f"**Context window:** last {settings.max_history_messages} messages")
        st.caption(
            "V1 note: chat history lives only in this browser session and "
            "resets if you refresh the page."
        )
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Render saved conversation history on every Streamlit rerun.
    for message in st.session_state.messages:
        with st.chat_message(message.role):
            st.markdown(message.content)

    prompt = st.chat_input(
        "Ask about careers, internships, DSA, ML, or interviews..."
    )
    if not prompt:
        return

    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        st.warning("Please enter a question before sending.")
        return

    with st.chat_message("user"):
        st.markdown(cleaned_prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply = assistant.reply(
                    st.session_state.messages,
                    cleaned_prompt,
                )
        except (ValueError, LLMError) as exc:
            st.error(str(exc))
            return

        st.markdown(reply)

    # Save both turns only after the reply succeeds to keep history clean.
    st.session_state.messages.append(
        ChatMessage(role="user", content=cleaned_prompt)
    )
    st.session_state.messages.append(
        ChatMessage(role="assistant", content=reply)
    )


if __name__ == "__main__":
    main()

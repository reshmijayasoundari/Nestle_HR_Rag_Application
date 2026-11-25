import streamlit as st

from src.config import ConfigurationError, load_config
from src.rag import AnswerGenerationError, answer_question
from src.rag import RetrievalError


st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon=":speech_balloon:",
)
st.title("HR Policy Assistant")
st.caption(
    "Ask questions about the HR policy. Answers are based on the provided policy; "
    "contact HR for clarification when information is unavailable."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("New Chat", key="new_chat"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])

question = st.chat_input("Ask an HR policy question")
if question is not None:
    clean_question = question.strip()
    if not clean_question:
        st.warning("Please enter a question.")
    else:
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.messages
            if not message.get("error")
        ]
        st.session_state.messages.append(
            {"role": "user", "content": clean_question}
        )

        with st.chat_message("user"):
            st.markdown(clean_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the HR policy and preparing a response..."):
                try:
                    config = load_config(require_chat_model=True)
                    result = answer_question(
                        clean_question,
                        config,
                        history=history,
                    )
                    st.markdown(result.answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": result.answer}
                    )
                except (ConfigurationError, RetrievalError, AnswerGenerationError) as error:
                    error_message = (
                        f"Sorry, I couldn't process that request. {error}"
                    )
                    st.error(error_message)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_message,
                            "error": True,
                        }
                    )
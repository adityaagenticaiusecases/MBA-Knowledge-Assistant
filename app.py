
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Load local .env when running on your computer
load_dotenv()

# Load Streamlit Cloud secrets into environment variables
SECRET_KEYS = [
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "PINECONE_API_KEY",
    "PINECONE_INDEX_NAME",
    "GEMINI_MODEL",
    "OPENAI_MODEL",
    "OPENROUTER_MODEL",
    "LLM_PROVIDER_ORDER",
    "ENABLE_DEEPSEEK",
]

try:
    for key in SECRET_KEYS:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

# Project paths
BASE_DIR = Path(__file__).resolve().parent
RETRIEVAL_DIR = BASE_DIR / "src" / "retrieval"

sys.path.insert(0, str(RETRIEVAL_DIR))

from answer_generator import generate_answer


# Page configuration
st.set_page_config(
    page_title="MBA Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)


# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

.stChatMessage {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "questions_count" not in st.session_state:
    st.session_state.questions_count = 0


# Sidebar
with st.sidebar:

    st.title("🎓 MBA Assistant")

    st.caption("Your personal MBA knowledge system")

    st.divider()

    st.subheader("Knowledge Base")

    st.write("4,511 verified document vectors")

    st.write("Pinecone vector database")

    st.write("Gemini embeddings")

    st.divider()

    st.subheader("LLM Providers")

    st.write("1. Gemini")
    st.write("2. OpenAI")
    st.write("3. OpenRouter")
    st.write("4. DeepSeek (optional)")

    st.divider()

    st.metric(
        "Questions asked",
        st.session_state.questions_count
    )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.questions_count = 0
        st.rerun()


# Main interface
st.title("MBA Knowledge Assistant")

st.write(
    "Ask questions about your MBA cases, frameworks, "
    "lecture notes, assignments and presentations."
)

st.info(
    "Answers are grounded in your uploaded MBA materials "
    "where relevant information is retrieved."
)


# Suggested questions
if not st.session_state.messages:

    st.subheader("Try asking")

    suggestions = [
        "Explain Porter's Five Forces with examples.",
        "Explain the Bullwhip Effect from my materials.",
        "Summarize important supply chain frameworks.",
        "What do my documents say about Industry 4.0?"
    ]

    for suggestion in suggestions:

        if st.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Question input
question = st.chat_input(
    "Ask anything from your MBA materials..."
)

if question:
    st.session_state.pending_question = question


# Process question
if st.session_state.get("pending_question"):

    question = st.session_state.pending_question
    del st.session_state.pending_question

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching MBA documents and generating your answer..."
        ):

            try:

                answer = generate_answer(question)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

                st.session_state.questions_count += 1

            except Exception as error:

                error_message = (
                    "I couldn't process your question. "
                    "Please check the API quota, Pinecone connection "
                    "and LLM provider configuration.\n\n"
                    f"Error: {str(error)[:500]}"
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })

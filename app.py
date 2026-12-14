
import streamlit as st
import sys
from pathlib import Path

# Make retrieval modules accessible
sys.path.append(str(Path(__file__).parent / "src" / "retrieval"))

from answer_generator import generate_answer

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MBA Knowledge Assistant",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f7f8fc;
}

.header {
    font-size: 32px;
    font-weight: 700;
    color: #183153;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.stChatMessage {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="header">🎓 MBA Knowledge Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your personal AI assistant for MBA cases, frameworks, '
    'lecture notes and presentations.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("MBA Assistant")

    st.markdown("""
    **Knowledge base**

    Your selected Google Drive MBA folder.

    **Capabilities**

    - Case study explanations
    - MBA frameworks
    - Subject revision
    - Concept comparisons
    - Assignment support
    - Cross-document research
    """)

    st.divider()

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Gemini + Pinecone + Streamlit")

# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask anything about your MBA materials..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching your MBA documents and preparing an answer..."
        ):

            try:
                answer = generate_answer(question)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                error_message = (
                    "I couldn't process that question. "
                    "Please check the API quota, Pinecone connection "
                    "and embedding upload."
                )

                st.error(error_message)

                st.caption(str(error))

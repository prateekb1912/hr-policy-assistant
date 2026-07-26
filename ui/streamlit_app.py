import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schemas import ChatResponse
from src.services.orchestrator import Orchestrator

SESSION_ID = "streamlit"


@st.cache_resource
def get_orchestrator() -> Orchestrator:
    return Orchestrator()


def render_details(result: ChatResponse) -> None:
    st.caption(
        f"routed to **{result.intent.value}** · "
        f"{result.cost.total_tokens} tokens · ${result.cost.usd:.5f}"
    )
    with st.expander("reasoning trace"):
        for step in result.trace:
            st.markdown(f"**{step.agent.value}** — {step.latency_ms:.0f} ms")
            st.caption(step.output)
    if result.citations:
        with st.expander(f"citations ({len(result.citations)})"):
            for citation in result.citations:
                st.caption(f"[{citation.chunk_id}] {citation.snippet}")


st.set_page_config(page_title="HR Policy Assistant", page_icon="💬")
st.title("HR Policy Assistant")
st.caption(
    "Ask about HR policy, or request an action (leave balance · apply leave · payslip)."
)

orchestrator = get_orchestrator()
if "history" not in st.session_state:
    st.session_state.history = []

for role, content, result in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)
        if result is not None:
            render_details(result)

if message := st.chat_input("Ask a question…"):
    with st.chat_message("user"):
        st.markdown(message)
    st.session_state.history.append(("user", message, None))

    with st.chat_message("assistant"), st.spinner("Thinking…"):
        result = orchestrator.run(message, session_id=SESSION_ID)
        st.markdown(result.response)
        render_details(result)
    st.session_state.history.append(("assistant", result.response, result))

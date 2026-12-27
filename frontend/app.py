"""AuroraStay QnA: Streamlit interface for hotel staff. All answers come from the Flask API."""
import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:5000").rstrip("/")
TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
EXAMPLES = ["What are the check-in time and parking cost at ASH-DEN Union?",
            "A guest arrived late and was marked a no-show on a flexible rate. What is charged?",
            "Is there a rooftop pool at ASH-ATL Midtown?"]

st.set_page_config(page_title="AuroraStay QnA", page_icon="🏨", layout="centered")
st.title("AuroraStay QnA")
st.caption("Internal proof of concept. Answers come only from policies AS-01 to AS-04. Do not enter card numbers or medical details.")


def backend_status():
    """Return a short status line for the sidebar."""
    try:
        reply = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return {200: "Ready", 503: "Loading the models"}.get(reply.status_code, "Unavailable")
    except requests.RequestException:
        return "Unavailable"


def ask(question):
    """Send the question to the API. Returns (result, error message)."""
    try:
        reply = requests.post(f"{BACKEND_URL}/ask", json={"question": question}, timeout=TIMEOUT)
        body = reply.json()
        return (body, None) if reply.ok else (None, body.get("error", "The service returned an error."))
    except requests.Timeout:
        return None, "The answer took too long. Try again, or ask one thing at a time."
    except (requests.RequestException, ValueError):
        return None, "The QnA service cannot be reached. Check that the backend is running, then try again."


def show(result):
    """Display an answer with its evidence."""
    if result["status"] == "ABSTAINED":
        st.warning(result["answer"], icon="⚠️")
        st.caption(f"Why there is no direct answer: {result['reason']}.")
    else:
        st.success(result["answer"], icon="✅")
    if result["staff_checks"]:
        st.markdown("**Check first**\n" + "\n".join(f"- {check}" for check in result["staff_checks"]))
    if result["escalation"]:
        st.markdown(f"**If this needs escalation:** {result['escalation']['owner']}")
    if result["citations"]:
        st.markdown("**Sources**\n" + "\n".join(f"- [{c['n']}] {c['document']} ({c['policy_code']}), {c['section']}, page {c['page']}" for c in result["citations"]))
    with st.expander(f"Retrieved passages ({len(result['retrieved_chunks'])})", expanded=True):
        for chunk in result["retrieved_chunks"]:
            score = "policy rule" if chunk["score"] is None else f"relevance {chunk['score']}"
            st.markdown(f"**[{chunk['n']}] {chunk['policy_code']}, {chunk['section']}, page {chunk['page']}** · {score}")
            st.text(chunk["text"])


with st.sidebar:
    st.subheader("Service status")
    st.write(backend_status())
    st.subheader("Try an example")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state["question"] = example
    st.subheader("What it covers")
    st.write("Group-wide rules, plus check-in, parking, pets and breakfast for six properties. For anything else, ask the property team.")

with st.form("ask"):
    question = st.text_area("Guest question", key="question", max_chars=600, placeholder="Type the guest's question. Include the property name if you know it.")
    submitted = st.form_submit_button("Get answer", type="primary")

if submitted:
    if len(question.strip()) < 5:
        st.error("Type a question first.")
    else:
        with st.spinner("Searching the policies and writing a grounded answer..."):
            result, error = ask(question.strip())
        if error:
            st.error(error)
        else:
            show(result)

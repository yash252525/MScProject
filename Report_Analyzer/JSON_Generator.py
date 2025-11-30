import os
import openai
import streamlit as st
from dotenv import load_dotenv
from hashlib import md5
# Integration ChromaDB for RAG
import chromadb
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
import numpy as np
import torch
import os
# Imported Functions
from ocr_utils import extract_text_from_pdf_bytes, extract_text_from_image_bytes
from PDFConverter import summary_to_pdf
from gen_eval_logger import new_qid, log_example


####
# This file is created after Inspector's review for more evaluation on RAG.
# Keeping project readiness and last moment errors I've differently created this script  for evaluation
# Most elements are similar from app.py except for retrieve_context function
####

load_dotenv()
openai.api_key = os.getenv("OPEN_ROUTER_KEY")
openai.api_base = "https://openrouter.ai/api/v1"
MODEL_NAME = "deepseek/deepseek-r1:free"

st.set_page_config(page_title="Medical Report Analyzer", layout="wide")
st.title("🧠 Medical Report Analyzer")
st.sidebar.title("Medi Data")

## chatgpt enhancement
defaults = {
    "conversation": [{
        "role": "system",
        "content": "You are a clinical expert specializing in medical report analysis. "
                   "Provide clear, structured summaries and recommendations."
    }],
    "report_text": "",
    "summary_output": "",
    "auto_summary_done": False,
    "chat_start": None,
    "reset_input": False,  # flag to clear the chat input box
}
for key, val in defaults.items():
    st.session_state.setdefault(key, val)


@st.cache_data(show_spinner=False)
def cached_extract_text(file_bytes: bytes, ext: str) -> str | None:
    _ = md5(file_bytes).hexdigest()  # unique cache key
    if ext == "pdf":
        return extract_text_from_pdf_bytes(file_bytes)
    if ext in {"png", "jpg", "jpeg"}:
        return extract_text_from_image_bytes(file_bytes)
    if ext == "txt":
        return file_bytes.decode("utf-8")
    return None


uploaded = st.file_uploader(
    "Upload a report (PDF, PNG, JPG, TXT)",
    type=["pdf", "png", "jpg", "jpeg", "txt"]
)
if uploaded and not st.session_state.report_text:
    ext = uploaded.name.lower().split(".")[-1]
    data = uploaded.read()
    with st.spinner("Extracting text..."):
        text = cached_extract_text(data, ext)
    if text:
        st.session_state.report_text = text
    else:
        st.error("Unsupported or unreadable file.")

summary_box = st.empty()
if st.session_state.summary_output:
    summary_box.markdown(st.session_state.summary_output)


def generate_summary():
    prompt = f"""
You are a clinical expert specializing in diagnostic report analysis.

Carefully read the following raw medical report and provide a comprehensive, clear, and structured summary. Your summary should help a healthcare professional or patient understand the key aspects of the report. Follow this structure:

1. **Overview**:
   - Provide a brief summary of the report’s type (e.g., blood test, metabolic panel, etc.).
   - Mention if it contains any urgent or abnormal findings.

2. **Patient Information** (if available):
   - Gender, date, or patient ID (if mentioned in the report).

3. **Positive Attributes**:
   - Good values in report.
   - Try to list as much as possible.

4. **Key Findings**:
   - List all test names with values.
   - Clearly mention whether each value is **Normal**, **High**, or **Low**.
   - Include reference ranges if present.
   - Try to list as much as possible.

5. **Abnormalities and Concerns**:
   - Highlight **any abnormal test values** and their potential clinical significance.
   - Suggest common causes or conditions linked to these abnormalities.

6. **Pattern Recognition**:
   - Identify if multiple results point to a related condition.
   - Mention whether results suggest inflammation, infection, anemia, or organ dysfunction.

7. **Overall Assessment**
    - General Health Statics

8. **Recommendations**:
   - Suggest what a patient should do next (e.g., consult a physician, follow-up tests).
   - Clearly state if **immediate medical attention** is needed.

9. **Medical Follow-Up Advice**:
   - Suggest which specialist to consult (e.g., cardiologist, endocrinologist).
   - Mention further diagnostic tests, if any.

10. **Lifestyle Improvement and Home Remedies**:
   - Provide do's and dont's.
   - Recommend diet, exercise, or habits to improve conditions.
   - Suggest natural remedies, if appropriate.

11. **Disclaimer**:
   - *"This summary is AI-generated for informational purposes and is not a substitute for professional medical advice."*
   - If you do not have enough information mention it thereby.

Here is the medical report text:

{st.session_state.report_text}
"""
    st.session_state.conversation.append({"role": "user", "content": prompt})

    stream = openai.ChatCompletion.create(
        model=MODEL_NAME,
        messages=st.session_state.conversation,
        stream=True,
    )

    full = ""
    for chunk in stream:
        full += chunk["choices"][0]["delta"].get("content", "")
        summary_box.markdown(full)

    st.session_state.conversation.append({"role": "assistant", "content": full})
    st.session_state.summary_output = full
    st.session_state.chat_start = len(st.session_state.conversation)
    st.session_state.auto_summary_done = True


if st.session_state.report_text and not st.session_state.auto_summary_done:
    with st.spinner("Generating summary..."):
        generate_summary()
    st.success("Summary generated!")

if st.session_state.summary_output:
    pdf_bytes = summary_to_pdf(st.session_state.summary_output.replace("**", ""))
    st.download_button(
        "📄 Download Summary as PDF",
        data=pdf_bytes,
        file_name="medical_summary.pdf",
        mime="application/pdf"
    )

# RAG Components


if "rag_client" not in st.session_state:
    chroma_dir = os.path.join("rag_pipeline", "chroma_store")
    st.session_state.rag_client = PersistentClient(path=chroma_dir)
    st.session_state.rag_collection = st.session_state.rag_client.get_collection(name="rag_medical_docs")
    # st.write("Using ChromaDB path:", chroma_dir)

if "embedder" not in st.session_state:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st.session_state.embedder = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)
    # st.write("RAG collection loaded")




# --- RAG helpers ---
def retrieve_context(question: str, top_k: int = 5):
    qtext = f"query: {question}"  # BGE best practice
    emb = st.session_state.embedder.encode(
        qtext, convert_to_numpy=True, normalize_embeddings=True
    )
    res = st.session_state.rag_collection.query(
        query_embeddings=[emb],
        n_results=top_k,
        # include=["documents","metadatas"]  # either keep this
        # or just omit 'include' entirely:
        # include=[]
    )
    chunks = res["documents"][0]           # list[str]
    context = "\n\n".join(chunks)
    return context, chunks

# --- Chat loop ---
if st.session_state.chat_start is not None:
    # show history after summary
    for m in st.session_state.conversation[st.session_state.chat_start:]:
        with st.chat_message("assistant" if m["role"] == "assistant" else "user"):
            st.markdown(m["content"])

    user_q = st.chat_input("Type your question")
    if user_q:
        # display user turn
        with st.chat_message("user"):
            st.markdown(user_q)
        st.session_state.conversation.append({"role": "user", "content": user_q})

        # retrieve context
        with st.spinner("Retrieving context..."):
            rag_context, chunks = retrieve_context(user_q, top_k=5)
        st.write(rag_context)  # visual

        # build prompt
        chat_prompt = (
            "Answer the user's medical question using only the information provided "
            "in the CONTEXT below. If the context is insufficient, say you don't "
            "have enough information.\n\n"
            f"CONTEXT:\n{rag_context}\n\nQUESTION:\n{user_q}\n"
            f"REPORTSUMMARY:{st.session_state.summary_output}\n"
        )

        # generate
        with st.chat_message("assistant"):
            reply_box = st.empty()
            reply_text = ""
            with st.spinner("Thinking…"):
                stream = openai.ChatCompletion.create(
                    model=MODEL_NAME,
                    messages=[st.session_state.conversation[0], {"role": "user", "content": chat_prompt}],
                    stream=True,
                )
                for chunk in stream:
                    reply_text += chunk["choices"][0]["delta"].get("content", "")
                    reply_box.markdown(reply_text)

        # persist
        st.session_state.conversation.append({"role": "assistant", "content": reply_text})

        # log JSONL for generation evaluation
        qid = new_qid(user_q)
        log_example(
            qid=qid,
            question=user_q,
            context_text=chunks,     # list[str]
            answer=reply_text,
            path="gen_eval_input.jsonl"
        )
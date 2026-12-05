import hashlib
import html
import io
import os
from typing import List, Tuple

import faiss
import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader


# ---------------------------------------------------------------------------
# Page Configuration & Hospital Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Hospital | Medical Report Explainer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

HOSPITAL_CSS = """
<style>
    .stApp {
        background-color: #f4f8fb;
        color: #1e293b;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #dbeafe;
    }
    .hospital-header {
        background: linear-gradient(135deg, #0f4c81 0%, #0284c7 100%);
        color: #ffffff;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(15, 76, 129, 0.14);
    }
    .hospital-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hospital-header p {
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        color: #e0f2fe;
    }
    .disclaimer-banner {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 6px solid #d97706;
        color: #78350f;
        padding: 0.95rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
        font-size: 0.92rem;
        line-height: 1.5;
    }
    .clinical-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }
    .chunk-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        font-size: 0.88rem;
        color: #334155;
        white-space: pre-wrap;
    }
</style>
"""

st.markdown(HOSPITAL_CSS, unsafe_allow_html=True)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-2.5-flash"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 4


# ---------------------------------------------------------------------------
# Helper Functions: API Key, PDF Extraction, Chunking, Embeddings, FAISS, LLM
# ---------------------------------------------------------------------------
def resolve_api_key(sidebar_key: str) -> Tuple[str, str]:
    cleaned = (sidebar_key or "").strip()
    if cleaned:
        return cleaned, "Sidebar input"
    try:
        if "GOOGLE_API_KEY" in st.secrets and str(st.secrets["GOOGLE_API_KEY"]).strip():
            return str(st.secrets["GOOGLE_API_KEY"]).strip(), "Streamlit Secrets"
    except Exception:
        pass
    env_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key, "Environment variable"
    return "", "Not configured"


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> Tuple[str, int]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    page_texts: List[str] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            page_texts.append(f"[Page {page_idx}]\n{text}")
    return "\n\n".join(page_texts), len(reader.pages)


def split_text_into_chunks(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def get_embeddings(client: genai.Client, texts: List[str], batch_size: int = 50) -> np.ndarray:
    vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
        )
        for item in response.embeddings:
            vectors.append(item.values)

    matrix = np.array(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    return matrix


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def retrieve_top_chunks(
    client: genai.Client,
    index: faiss.IndexFlatIP,
    chunks: List[str],
    query: str,
    top_k: int = TOP_K,
) -> List[Tuple[int, float, str]]:
    query_embedding = get_embeddings(client, [query])
    k = min(top_k, len(chunks))
    scores, indices = index.search(query_embedding, k)

    results: List[Tuple[int, float, str]] = []
    for rank_idx, chunk_idx in enumerate(indices[0]):
        if 0 <= chunk_idx < len(chunks):
            score = float(scores[0][rank_idx])
            results.append((int(chunk_idx), score, chunks[chunk_idx]))
    return results


def generate_patient_explanation(
    client: genai.Client,
    question: str,
    retrieved_chunks: List[Tuple[int, float, str]],
    language: str = "English",
) -> str:
    context_blocks = []
    for idx, (chunk_idx, score, text) in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"--- Source Excerpt {idx} (Chunk #{chunk_idx + 1}, Relevance: {score:.3f}) ---\n{text}"
        )
    formatted_context = "\n\n".join(context_blocks)

    lang_instruction = (
        f"IMPORTANT: Write your entire response in clear, simple, natural {language} so a local patient "
        f"can easily read and understand it. Keep medical test names (like HbA1c, LDL, Hemoglobin) in English "
        f"brackets alongside the {language} explanation."
        if language != "English"
        else "Write in warm, empathetic, plain English."
    )

    system_instruction = (
        "You are a compassionate, clear, and trustworthy Smart Hospital patient-education assistant. "
        "Your job is to explain medical reports and laboratory test results in simple, everyday language "
        "that a patient with no medical background can easily understand.\n\n"
        f"{lang_instruction}\n\n"
        "Guidelines:\n"
        "1. Base your explanation strictly on the provided Medical Report Excerpts. Do not invent values, "
        "reference ranges, or diagnoses that are not in the excerpts.\n"
        "2. When summarizing or checking abnormal values, include a clean Markdown Table showing: "
        "| Test Name | Patient Value | Normal Range | Status (🟢 Normal / 🔴 High / 🟡 Low) |.\n"
        "3. Explain gently what abnormal tests generally measure without causing panic.\n"
        "4. Always remind the patient kindly to review the full report with their licensed healthcare provider."
    )

    prompt = (
        f"Patient Question / Request:\n{question}\n\n"
        f"Retrieved Medical Report Excerpts:\n{formatted_context}\n\n"
        "Please provide a clear, empathetic, and structured explanation."
    )

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.3,
        ),
    )
    return response.text or "I could not generate a response. Please try rephrasing your question."


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
for key, default in [
    ("doc_signature", None),
    ("doc_name", ""),
    ("page_count", 0),
    ("chunks", []),
    ("faiss_index", None),
    ("qa_history", []),
    ("use_sample", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Sidebar: Configuration & Language Selector
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🩺 Hospital Portal Settings")
    sidebar_api_key = st.text_input(
        "Google API Key",
        type="password",
        placeholder="Enter your Gemini API key...",
        help="Your key is used only in this session. You can also configure GOOGLE_API_KEY in Streamlit Cloud Secrets.",
    )
    api_key, key_source = resolve_api_key(sidebar_api_key)

    if api_key:
        st.success(f"API Key ready ({key_source})")
    else:
        st.warning("Enter your `GOOGLE_API_KEY` above or configure `st.secrets['GOOGLE_API_KEY']`.")

    st.divider()
    st.markdown("### 🌐 Patient Language")
    selected_lang = st.selectbox(
        "Explanation Language",
        options=["English", "Telugu (తెలుగు)", "Hindi (हिंदी)"],
        index=0,
        help="Choose the language in which the AI will explain the medical report.",
    )

    st.divider()
    st.markdown("### ⚙️ RAG Pipeline Specs")
    st.caption(
        f"- **Embeddings:** `{EMBEDDING_MODEL}`\n"
        f"- **Vector Store:** In-memory `FAISS`\n"
        f"- **Chunking:** {CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap\n"
        f"- **Retrieval:** Top {TOP_K} chunks\n"
        f"- **Explainer Model:** `{GENERATION_MODEL}`"
    )
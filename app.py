import hashlib
import html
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
    /* Clean clinical background & typography */
    .stApp {
        background-color: #f4f8fb;
        color: #1e293b;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #dbeafe;
    }

    /* Header banner */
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

    /* Medical disclaimer banner */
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

    /* Card containers */
    .clinical-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    .answer-card {
        background-color: #ffffff;
        border: 1px solid #bae6fd;
        border-left: 5px solid #0284c7;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 10px rgba(2, 132, 199, 0.07);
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
GENERATION_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 3


# ---------------------------------------------------------------------------
# Helper Functions: API Key, PDF Extraction, Chunking, Embeddings, FAISS, LLM
# ---------------------------------------------------------------------------
def resolve_api_key(sidebar_key: str) -> Tuple[str, str]:
    """Return (api_key, source_label) checking sidebar input first, then st.secrets."""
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


def extract_text_from_pdf(uploaded_file) -> Tuple[str, int]:
    """Extract text from every page of an uploaded PDF file using pypdf."""
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)
    page_texts: List[str] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            page_texts.append(f"[Page {page_idx}]\n{text}")
    return "\n\n".join(page_texts), len(reader.pages)


def split_text_into_chunks(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """Split text into overlapping character chunks (700 chars, 100 overlap)."""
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
    """Generate normalized float32 embeddings using Google Gemini gemini-embedding-001."""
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
    """Build an in-memory FAISS index (cosine similarity via L2-normalized inner product)."""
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
    """Retrieve the top-k most relevant chunks for a user query from FAISS."""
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
) -> str:
    """Use gemini-3.5-flash-lite to explain retrieved medical context empathetically."""
    context_blocks = []
    for idx, (chunk_idx, score, text) in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"--- Source Excerpt {idx} (Chunk #{chunk_idx + 1}, Relevance: {score:.3f}) ---\n{text}"
        )
    formatted_context = "\n\n".join(context_blocks)

    system_instruction = (
        "You are a compassionate, clear, and trustworthy Smart Hospital patient-education assistant. "
        "Your job is to explain medical reports and laboratory test results in simple, everyday language "
        "that a patient with no medical background can easily understand.\n\n"
        "Guidelines:\n"
        "1. Base your explanation strictly on the provided Medical Report Excerpts. Do not invent values, "
        "reference ranges, or diagnoses that are not in the excerpts.\n"
        "2. If a value is flagged as High, Low, Borderline, or Abnormal in the excerpts, explain gently what "
        "that test generally measures and why a doctor might look closely at it—without causing panic.\n"
        "3. Use warm, empathetic, plain English, bullet points where helpful, and briefly translate medical jargon.\n"
        "4. If the excerpts do not contain enough information to answer part of the question, clearly state "
        "what is missing from the retrieved sections.\n"
        "5. Always remind the patient kindly to review the full report with their licensed healthcare provider "
        "for personalized medical advice."
    )

    prompt = (
        f"Patient Question / Request:\n{question}\n\n"
        f"Retrieved Medical Report Excerpts:\n{formatted_context}\n\n"
        "Please provide a clear, empathetic, and easy-to-understand explanation."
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
    ("page_count", 0),
    ("chunks", []),
    ("faiss_index", None),
    ("qa_history", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Sidebar: Configuration & Document Status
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
    st.markdown("### ⚙️ RAG Pipeline Specs")
    st.caption(
        f"- **Embeddings:** `{EMBEDDING_MODEL}`\n"
        f"- **Vector Store:** In-memory `FAISS`\n"
        f"- **Chunking:** {CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap\n"
        f"- **Retrieval:** Top {TOP_K} chunks\n"
        f"- **Explainer Model:** `{GENERATION_MODEL}`"
    )

    if st.session_state.faiss_index is not None:
        st.divider()
        st.markdown("### 📄 Active Report Index")
        st.info(
            f"**Pages:** {st.session_state.page_count}\n\n"
            f"**Indexed Chunks:** {len(st.session_state.chunks)}\n\n"
            f"**Vector Count:** {st.session_state.faiss_index.ntotal}"
        )
        if st.button("Clear Conversation History", use_container_width=True):
            st.session_state.qa_history = []
            st.rerun()


# ---------------------------------------------------------------------------
# Main UI: Header & Medical Disclaimer
# ---------------------------------------------------------------------------
st.image(
    "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=1200&q=80",
    use_container_width=True,
)

st.markdown(
    """
    <div class="hospital-header">
        <h1>🏥 Smart Hospital — Medical Report Explainer</h1>
        <p>Upload your lab test or medical report PDF to get clear, compassionate explanations grounded directly in your document.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-banner">
        <strong>⚠️ Medical Disclaimer:</strong> This tool uses AI (Retrieval-Augmented Generation) for
        <strong>educational and informational purposes only</strong>. It is not a substitute for professional
        medical advice, diagnosis, or treatment. Always consult a qualified physician or healthcare provider
        regarding any medical condition or test result. In a medical emergency, call your local emergency services immediately.
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# PDF Upload & Indexing
# ---------------------------------------------------------------------------
st.markdown("### 1. Upload Your Medical Report (PDF)")
uploaded_pdf = st.file_uploader(
    "Choose a patient Medical Report or Lab Test PDF",
    type=["pdf"],
    help="Text-based PDF reports work best. A sample_lab_report.pdf is included in the app folder for quick testing.",
)

if uploaded_pdf is not None:
    file_bytes = uploaded_pdf.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    current_sig = f"{uploaded_pdf.name}:{file_hash}"

    if not api_key:
        st.info("👈 Please enter your **Google API Key** in the sidebar to index and analyze this report.")
    elif st.session_state.doc_signature != current_sig:
        with st.spinner("Reading PDF, splitting into chunks, and building FAISS vector index..."):
            try:
                raw_text, page_count = extract_text_from_pdf(uploaded_pdf)
                chunks = split_text_into_chunks(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)

                if not chunks:
                    st.error(
                        "No readable text was found in this PDF. Please upload a text-based PDF rather than a scanned image."
                    )
                else:
                    client = genai.Client(api_key=api_key)
                    embeddings = get_embeddings(client, chunks)
                    index = build_faiss_index(embeddings)

                    st.session_state.doc_signature = current_sig
                    st.session_state.page_count = page_count
                    st.session_state.chunks = chunks
                    st.session_state.faiss_index = index
                    st.session_state.qa_history = []
                    st.success(
                        f"Indexed **{uploaded_pdf.name}** ({page_count} page(s), {len(chunks)} chunks) into FAISS."
                    )
            except Exception as exc:
                st.error(f"Failed to process the PDF: {exc}")
    else:
        st.markdown(
            f'<span class="status-pill">✓ Report Ready: {uploaded_pdf.name} '
            f'({st.session_state.page_count} page(s), {len(st.session_state.chunks)} chunks indexed)</span>',
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        """
        <div class="clinical-card">
            <strong>Getting Started</strong><br/>
            1. Enter your <code>GOOGLE_API_KEY</code> in the left sidebar.<br/>
            2. Upload a medical report or lab test PDF above (you can try <code>sample_lab_report.pdf</code> from the app folder).<br/>
            3. Use the quick-action buttons or ask your own question in plain language.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Quick Actions & Custom Question Input
# ---------------------------------------------------------------------------
def run_rag_query(display_title: str, retrieval_query: str, user_prompt: str) -> None:
    """Execute FAISS retrieval (top 3 chunks) + Gemini 2.5 Flash explanation."""
    if not api_key:
        st.error("Please enter your Google API Key in the sidebar first.")
        return
    if st.session_state.faiss_index is None or not st.session_state.chunks:
        st.error("Please upload and index a PDF report first.")
        return

    with st.spinner("Searching your report and preparing a simple explanation..."):
        try:
            client = genai.Client(api_key=api_key)
            retrieved = retrieve_top_chunks(
                client=client,
                index=st.session_state.faiss_index,
                chunks=st.session_state.chunks,
                query=retrieval_query,
                top_k=TOP_K,
            )
            explanation = generate_patient_explanation(
                client=client,
                question=user_prompt,
                retrieved_chunks=retrieved,
            )
            st.session_state.qa_history.insert(
                0,
                {
                    "title": display_title,
                    "answer": explanation,
                    "sources": retrieved,
                },
            )
        except Exception as exc:
            st.error(f"Error generating explanation: {exc}")


if st.session_state.faiss_index is not None and api_key:
    st.markdown("### 2. Explore & Understand Your Report")

    col1, col2 = st.columns(2)
    with col1:
        summarize_clicked = st.button(
            "📋 Summarize Key Findings",
            use_container_width=True,
            type="primary",
        )
    with col2:
        abnormal_clicked = st.button(
            "🚨 Highlight Abnormal Values",
            use_container_width=True,
        )

    with st.form("custom_question_form", clear_on_submit=False):
        custom_question = st.text_input(
            "Ask any question about your medical report",
            placeholder="e.g., What does my HbA1c or LDL cholesterol result mean? Should I worry about my Vitamin D?",
        )
        ask_submitted = st.form_submit_button("💬 Ask About My Report")

    if summarize_clicked:
        run_rag_query(
            display_title="📋 Summary of Key Findings",
            retrieval_query=(
                "Patient summary, key lab findings, overall impression, vital signs, "
                "diagnoses, and clinician notes or follow-up recommendations"
            ),
            user_prompt=(
                "Please summarize the key findings from these excerpts of my medical report "
                "in simple, reassuring, everyday language."
            ),
        )

    if abnormal_clicked:
        run_rag_query(
            display_title="🚨 Abnormal & Out-of-Range Values",
            retrieval_query=(
                "Abnormal values, high, low, elevated, borderline, out of range, "
                "flagged results, reference range, clinician comments"
            ),
            user_prompt=(
                "Please identify any abnormal, high, low, or borderline values mentioned in these "
                "report excerpts and explain what each one means in simple, empathetic language."
            ),
        )

    if ask_submitted:
        if not custom_question.strip():
            st.warning("Please type a question before submitting.")
        else:
            run_rag_query(
                display_title=f"💬 {custom_question.strip()}",
                retrieval_query=custom_question.strip(),
                user_prompt=custom_question.strip(),
            )


# ---------------------------------------------------------------------------
# Display Explanations & Retrieved RAG Source Chunks
# ---------------------------------------------------------------------------
if st.session_state.qa_history:
    st.markdown("### 3. Patient-Friendly Explanation")
    for entry_idx, entry in enumerate(st.session_state.qa_history):
        with st.container(border=True):
            st.markdown(f"#### {entry['title']}")
            st.markdown(entry["answer"])
            with st.expander(
                f"🔍 View Retrieved RAG Source Chunks (Top {len(entry['sources'])})",
                expanded=(entry_idx == 0),
            ):
                for rank, (chunk_idx, score, chunk_text) in enumerate(entry["sources"], start=1):
                    st.markdown(
                        f"**Source {rank}** — Chunk `#{chunk_idx + 1}` | Cosine Similarity: `{score:.4f}`"
                    )
                    escaped_chunk = html.escape(chunk_text)
                    st.markdown(
                        f'<div class="chunk-box">{escaped_chunk}</div>',
                        unsafe_allow_html=True,
                    )

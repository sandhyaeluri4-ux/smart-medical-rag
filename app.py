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
from gtts import gTTS
from pypdf import pdfReader
st.set_page_config(
    page_title="Smart Hospital | Medical Report Explainer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

HOSPITAL_CSS = """
<style>
    .stApp { background-color: #f4f8fb; color: #1e293b; }
    section[data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #dbeafe; }
    .hospital-header {
        background: linear-gradient(135deg, #0f4c81 0%, #0284c7 100%);
        color: #ffffff; padding: 1.5rem 2rem; border-radius: 14px; margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(15, 76, 129, 0.14);
    }
    .hospital-header h1 { margin: 0; font-size: 1.85rem; font-weight: 700; color: #ffffff; }
    .hospital-header p { margin: 0.4rem 0 0 0; font-size: 0.98rem; color: #e0f2fe; }
    .disclaimer-banner {
        background-color: #fffbeb; border: 1px solid #fde68a; border-left: 6px solid #d97706;
        color: #78350f; padding: 0.95rem 1.25rem; border-radius: 10px; margin-bottom: 1.25rem; font-size: 0.92rem;
    }
    .clinical-card {
        background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
        padding: 1.25rem 1.5rem; margin-bottom: 1rem;
    }
    .status-pill {
        display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px; font-size: 0.82rem;
        font-weight: 600; background-color: #dcfce7; color: #166534; border: 1px solid #bbf7d0;
    }
    .chunk-box {
        background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px;
        padding: 0.85rem 1rem; margin-bottom: 0.65rem; font-size: 0.88rem; color: #334155; white-space: pre-wrap;
    }
</style>
"""
st.markdown(HOSPITAL_CSS, unsafe_allow_html=True)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 4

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

def split_text_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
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
        response = client.models.embed_content(model=EMBEDDING_MODEL, contents=batch)
        for item in response.embeddings:
            vectors.append(item.values)
    matrix = np.array(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    return matrix

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

def retrieve_top_chunks(client: genai.Client, index: faiss.IndexFlatIP, chunks: List[str], query: str, top_k: int = TOP_K) -> List[Tuple[int, float, str]]:
    query_embedding = get_embeddings(client, [query])
    scores, indices = index.search(query_embedding, min(top_k, len(chunks)))
    results: List[Tuple[int, float, str]] = []
    for rank_idx, chunk_idx in enumerate(indices[0]):
        if 0 <= chunk_idx < len(chunks):
            results.append((int(chunk_idx), float(scores[0][rank_idx]), chunks[chunk_idx]))
    return results
def generate_patient_explanation(client: genai.Client, question: str, retrieved_chunks: List[Tuple[int, float, str]], language: str = "English") -> str:
    context_blocks = [f"--- Source Excerpt {idx} (Chunk #{chunk_idx + 1}, Relevance: {score:.3f}) ---\n{text}" for idx, (chunk_idx, score, text) in enumerate(retrieved_chunks, start=1)]
    formatted_context = "\n\n".join(context_blocks)
    lang_instruction = (
        f"IMPORTANT: Write your entire response in clear, simple, natural {language} so a local patient can easily read it. Keep medical test names in English brackets."
        if language != "English" else "Write in warm, empathetic, plain English."
    )
    system_instruction = (
        "You are a compassionate Smart Hospital patient-education assistant. Explain medical reports in simple everyday language.\n"
        f"{lang_instruction}\n"
        "1. Base your explanation strictly on the provided Medical Report Excerpts.\n"
        "2. Include a clean Markdown Table: | Test Name | Patient Value | Normal Range | Status (🟢 Normal / 🔴 High / 🟡 Low) |.\n"
        "3. Always remind the patient kindly to consult their doctor."
    )
    prompt = f"Patient Question:\n{question}\n\nRetrieved Medical Report Excerpts:\n{formatted_context}"
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system_instruction, temperature=0.3),
    )
    return response.text or "Could not generate response."
def text_to_speech(text: str, language: str) -> bytes:
    lang_code = "te" if "Telugu" in language else ("hi" if "Hindi" in language else "en")
    clean_text = text.replace("*", "").replace("#", "").replace("|", " ")[:600]
    tts = gTTS(text=clean_text, lang=lang_code)
    fp = io.BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp.read()
for key, default in [("doc_signature", None), ("doc_name", ""), ("page_count", 0), ("chunks", []), ("faiss_index", None), ("qa_history", []), ("use_sample", False)]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("### 🩺 Hospital Portal Settings")
    sidebar_api_key = st.text_input("Google API Key", type="password", placeholder="Enter your Gemini API key...")
    api_key, key_source = resolve_api_key(sidebar_api_key)
    if api_key:
        st.success(f"API Key ready ({key_source})")
    else:
        st.warning("Enter your `GOOGLE_API_KEY` above.")

    st.divider()
    st.markdown("### 🌐 Patient Language")
    selected_lang = st.selectbox("Explanation Language", options=["English", "Telugu (తెలుగు)", "Hindi (हिंदी)"], index=0)

    st.divider()
    st.markdown("### ⚙️ RAG Pipeline Specs")
    st.caption(f"- **Embeddings:** `{EMBEDDING_MODEL}`\n- **Vector Store:** `FAISS`\n- **Model:** `{GENERATION_MODEL}`")

    if st.session_state.faiss_index is not None:
        st.divider()
        st.info(f"**File:** {st.session_state.doc_name}\n\n**Pages:** {st.session_state.page_count} | **Chunks:** {len(st.session_state.chunks)}")
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.qa_history = []
            st.rerun()

if os.path.exists("hospital_banner.jpeg"):
    st.image("hospital_banner.jpeg", use_container_width=True)

st.markdown("""
<div class="hospital-header">
    <h1>🏥 Smart Hospital — Medical Report Explainer</h1>
    <p>Upload your lab test or medical report PDF to get clear explanations in English, Telugu, or Hindi.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-banner">
    <strong>⚠️ Medical Disclaimer:</strong> This AI tool is for <strong>educational purposes only</strong>. Always consult a qualified physician regarding any medical test result.
</div>
""", unsafe_allow_html=True)

st.markdown("### 1. Upload Your Medical Report (PDF)")
up_col1, up_col2 = st.columns([3, 1])
with up_col1:
    uploaded_pdf = st.file_uploader("Choose a patient Medical Report PDF", type=["pdf"], label_visibility="collapsed")
with up_col2:
    if os.path.exists("sample_lab_report.pdf"):
        if st.button("🧪 Load Sample Lab Report", use_container_width=True):
            st.session_state.use_sample = True

active_bytes = None
active_name = ""
if uploaded_pdf is not None:
    st.session_state.use_sample = False
    active_bytes = uploaded_pdf.getvalue()
    active_name = uploaded_pdf.name
elif st.session_state.use_sample and os.path.exists("sample_lab_report.pdf"):
    with open("sample_lab_report.pdf", "rb") as f:
        active_bytes = f.read()
    active_name = "sample_lab_report.pdf"

if active_bytes is not None:
    current_sig = f"{active_name}:{hashlib.sha256(active_bytes).hexdigest()}"
    if not api_key:
        st.info("👈 Please enter your **Google API Key** in the sidebar.")
    elif st.session_state.doc_signature != current_sig:
        with st.spinner("Indexing PDF into FAISS..."):
            try:
                raw_text, page_count = extract_text_from_pdf_bytes(active_bytes)
                chunks = split_text_into_chunks(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
                if not chunks:
                    st.error("No readable text found in this PDF.")
                else:
                    client = genai.Client(api_key=api_key)
                    index = build_faiss_index(get_embeddings(client, chunks))
                    st.session_state.doc_signature = current_sig
                    st.session_state.doc_name = active_name
                    st.session_state.page_count = page_count
                    st.session_state.chunks = chunks
                    st.session_state.faiss_index = index
                    st.session_state.qa_history = []
                    st.success(f"Indexed **{active_name}** ({page_count} page(s), {len(chunks)} chunks).")
            except Exception as exc:
                st.error(f"Failed to process PDF: {exc}")
    else:
        st.markdown(f'<span class="status-pill">✓ Report Ready: {active_name} ({st.session_state.page_count} page(s), {len(st.session_state.chunks)} chunks)</span>', unsafe_allow_html=True)
else:
    st.markdown('<div class="clinical-card"><strong>Getting Started:</strong> Upload a PDF above or click <strong>🧪 Load Sample Lab Report</strong>, choose your language on the left, and explore your results!</div>', unsafe_allow_html=True)

def run_rag_query(display_title: str, retrieval_query: str, user_prompt: str) -> None:
    with st.spinner(f"Preparing explanation in {selected_lang}..."):
        try:
            client = genai.Client(api_key=api_key)
            retrieved = retrieve_top_chunks(client, st.session_state.faiss_index, st.session_state.chunks, retrieval_query, TOP_K)
            explanation = generate_patient_explanation(client, user_prompt, retrieved, selected_lang)
            st.session_state.qa_history.insert(0, {"title": f"{display_title} ({selected_lang})", "answer": explanation, "sources": retrieved})
        except Exception as exc:
            st.error(f"Error: {exc}")

if st.session_state.faiss_index is not None and api_key:
    st.markdown("### 2. Explore & Understand Your Report")
    col1, col2, col3 = st.columns(3)
    with col1:
        summarize_clicked = st.button("📋 Summarize & Status Table", use_container_width=True, type="primary")
    with col2:
        abnormal_clicked = st.button("🚨 Abnormal Values Alert", use_container_width=True)
    with col3:
        doctor_qs_clicked = st.button("🩺 Questions for My Doctor", use_container_width=True)

    with st.form("custom_question_form", clear_on_submit=False):
        custom_question = st.text_input("Ask any question about your medical report", placeholder="e.g., What does my HbA1c or LDL result mean?")
        ask_submitted = st.form_submit_button("💬 Ask About My Report")

    if summarize_clicked:
        run_rag_query("📋 Summary & Lab Status Table", "Patient summary, lab test names, values, reference ranges, diagnoses", "Summarize key findings and create a Markdown table of tests, values, normal ranges, and status.")
    if abnormal_clicked:
        run_rag_query("🚨 Abnormal & Out-of-Range Values", "Abnormal, high, low, borderline, flagged results", "Identify abnormal values in a table and explain what they mean simply.")
    if doctor_qs_clicked:
        run_rag_query("🩺 Questions for Your Doctor", "Abnormal values, diagnoses, follow-up recommendations", "Generate 5 helpful questions the patient should ask their doctor.")
    if ask_submitted and custom_question.strip():
        run_rag_query(f"💬 {custom_question.strip()}", custom_question.strip(), custom_question.strip())
    voice_data = st.audio_input("🎤 Or Record Your Question by Voice")
    if voice_data and st.button("🗣️ Ask Voice Question"):
        with st.spinner("Listening to your voice..."):
            c = genai.Client(api_key=api_key)
            v_res = c.models.generate_content(
                model=GENERATION_MODEL,
                contents=["Transcribe this medical question clearly in text only:", types.Part.from_bytes(data=voice_data.getvalue(), mime_type="audio/wav")]
            )
            spoken_q = (v_res.text or "").strip()
            if spoken_q:
                run_rag_query(f"🎤 {spoken_q}", spoken_q, spoken_q)
    if st.session_state.qa_history:
           st.markdown("### 3. Patient-Friendly Explanation")
           for entry_idx, entry in enumerate(st.session_state.qa_history):
            with st.container(border=True):
                st.markdown(f"#### {entry['title']}")
                st.markdown(entry["answer"])
                audio_out = text_to_speech(entry["answer"], selected_lang)
                st.audio(audio_out, format="audio/mp3")
                st.download_button("📥 Download Explanation (.txt)", data=f"{entry['title']}\n\n{entry['answer']}", file_name=f"medical_summary_{entry_idx + 1}.txt", mime="text/plain", key=f"dl_{entry_idx}")
                with st.expander(f"🔍 View Retrieved RAG Source Chunks (Top {len(entry['sources'])})", expanded=(entry_idx == 0)):
                    for rank, (chunk_idx, score, chunk_text) in enumerate(entry["sources"], start=1):
                        st.markdown(f"**Source {rank}** — Chunk `#{chunk_idx + 1}` | Cosine Similarity: `{score:.4f}`")
                        st.markdown(f'<div class="chunk-box">{html.escape(chunk_text)}</div>', unsafe_allow_html=True)

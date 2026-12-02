# 🏥 Smart Hospital — Medical Report Explainer (LLM + RAG)

An AI-powered **Retrieval-Augmented Generation (RAG)** web application that translates complex medical lab reports into clear, empathetic, patient-friendly explanations grounded directly in the uploaded document.

🔗 **Live Deployment Link:** [Smart Hospital — Medical Report Explainer](https://streamlit.app)

## ✨ Key Features
- **PDF Ingestion & Chunking:** Extracts multi-page lab report text using `PyPDF` and splits it into overlapping chunks (`700` characters with `100` overlap) to preserve medical context.
- **Dense Vector Embeddings & FAISS Indexing:** Converts chunks into embeddings using `gemini-embedding-001` and indexes them in an in-memory **FAISS** vector store for fast similarity search.
- **Grounded LLM Explanations:** Retrieves the top-3 relevant report sections and uses `gemini-3.5-flash-lite` to generate accurate, jargon-free summaries without hallucination.
- **One-Click Clinical Insights & Custom Q&A:** Includes quick-action buttons (**Summarize Key Findings**, **Highlight Abnormal Values**), a custom patient question box, and expandable **RAG Source Evidence**.

## 🛠️ Tech Stack
- **Frontend & Deployment:** Streamlit, Streamlit Community Cloud
- **LLM & Embeddings:** Google Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Vector Database:** FAISS (`faiss-cpu`)
- **Document Processing:** PyPDF, NumPy
- ## System Architecture Diagram

```mermaid
flowchart LR
    A[Patient Medical PDF] --> B[PyPDF Extraction & 700-Char Chunking]
    B --> C[gemini-embedding-001 Vector Embeddings]
    C --> D[(FAISS Vector Database)]
    E[User Question / Summary Request] --> F[Semantic Similarity Search]
    D --> F
    F --> G[Top-3 Relevant Chunks]
    G --> H[gemini-3.5-flash-lite LLM]
    H --> I[Grounded Explanation + Source Citations]
```

## ⚠️ Medical Disclaimer
This tool uses AI (Retrieval-Augmented Generation) for educational and informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

---
**Developed by:** Sandhya Eluri

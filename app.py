# Tiny Project Post-Mortem (No-DB RAG) — app.py
# ------------------------------------------------
# Streamlit app that ingests a .zip of project files (txt/pdf/docx),
# builds an in-memory TF-IDF index of text chunks, retrieves the top
# chunks for a user question, and asks OpenAI to produce a grounded,
# cited executive summary. Minimal deps, fast to validate.

import io
import os
import re
import zipfile
import tempfile
from pathlib import Path
from typing import List, Dict, Tuple

import streamlit as st

# Simple parsing libs
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PDF / DOCX parsers
import pypdf
from docx import Document

# OpenAI (official SDK)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # handled gracefully below


# --------------------------
# Helpers: file I/O & parsing
# --------------------------

def unzip_to_temp(uploaded_zip: io.BytesIO) -> Path:
    """Unzip uploaded .zip bytes into a temp dir; return its path."""
    tmpdir = Path(tempfile.mkdtemp(prefix="tiny_postmortem_"))
    with zipfile.ZipFile(uploaded_zip) as zf:
        zf.extractall(tmpdir)
    return tmpdir


def read_txt(path: Path) -> str:
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return path.read_text(encoding=enc, errors="ignore")
        except Exception:
            continue
    return ""


def read_pdf(path: Path) -> str:
    """Extract text from PDF using pypdf."""
    try:
        reader = pypdf.PdfReader(str(path))
        parts = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            parts.append(txt)
        return "\n".join(parts)
    except Exception as e:
        raise RuntimeError(f"PDF parse failed for {path.name}: {e}")


def read_docx(path: Path) -> str:
    """Extract text from DOCX using python-docx."""
    try:
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text)
    except Exception as e:
        raise RuntimeError(f"DOCX parse failed for {path.name}: {e}")


def extract_text_for_file(path: Path) -> Tuple[str, Dict]:
    """Route to appropriate extractor (txt/pdf/docx). Return (text, metadata)."""
    ext = path.suffix.lower()
    meta = {"source": path.name, "path": str(path)}

    if ext == ".txt":
        text = read_txt(path)
    elif ext == ".pdf":
        text = read_pdf(path)
    elif ext == ".docx":
        text = read_docx(path)
    else:
        # Skip unsupported types in this tiny MVP
        raise RuntimeError(f"Unsupported type: {path.name} (only .txt / .pdf / .docx)")
    return (text or "").strip(), meta


def iter_supported_files(root: Path) -> List[Path]:
    paths = []
    for p in root.rglob("*"):
        if p.is_file() and not any(part.startswith(".") for part in p.parts):
            if p.suffix.lower() in {".txt", ".pdf", ".docx"}:
                paths.append(p)
    return paths


# --------------------------
# Chunking
# --------------------------

def normalize_whitespace(s: str) -> str:
    return re.sub(r"[ \t]+", " ", s.replace("\r", "")).strip()


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """Simple fixed-size chunking on characters with overlap; whitespace-normalized."""
    text = normalize_whitespace(text)
    chunks = []
    i = 0
    n = len(text)
    if n == 0:
        return []
    while i < n:
        chunk = text[i : i + chunk_size]
        chunks.append(chunk)
        i += max(1, chunk_size - overlap)
    return chunks


# --------------------------
# Retrieval via TF-IDF
# --------------------------

class TfidfRetriever:
    """In-memory TF-IDF retriever over text chunks."""

    def __init__(self, records: List[Dict], ngram: Tuple[int, int] = (1, 2)):
        """
        records: list of {text: str, source: str, path: str}
        """
        self.records = records
        texts = [r["text"] for r in records]
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram, max_df=0.9, min_df=1, stop_words="english"
        )
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, k: int = 6) -> List[Dict]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        idxs = sims.argsort()[::-1][:k]
        out = []
        for i in idxs:
            r = self.records[i].copy()
            r["score"] = float(sims[i])
            out.append(r)
        return out


# --------------------------
# Prompting
# --------------------------

INSTRUCTIONS = """You are an expert project analyst. You will receive CONTEXT from project files.
Write an executive summary that is concise but comprehensive.

Rules:
- Synthesize across sources; avoid repeating the same point.
- Use bullet points and short paragraphs when helpful.
- Cite sources inline using [filename.ext] immediately after each claim.
- If information conflicts, present both sides with citations.
- If something is not supported by the context, say you cannot confirm it.

Return only the final summary (with citations).
"""

def build_prompt(chunks: List[Dict], question: str) -> str:
    ctx_lines = []
    for r in chunks:
        # attach file label so the model can cite
        label = r.get("source", "unknown")
        ctx_lines.append(f"[{label}] {r['text']}")
    context = "\n\n".join(ctx_lines[:12])  # hard cap to keep token usage reasonable

    prompt = (
        f"{INSTRUCTIONS}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        f"CONTEXT (each line prefixed with its source filename):\n{context}\n\n"
        f"Final answer (with inline [filename] citations):"
    )
    return prompt


def call_openai(prompt: str, api_key: str, model: str = "gpt-4o-mini") -> str:
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: uv pip install openai")
    if not api_key:
        raise RuntimeError("OpenAI API key missing. Provide it in the sidebar.")
    client = OpenAI(api_key=api_key)
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": "You are a precise, non-hallucinating analyst."},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"OpenAI API error: {e}")


# --------------------------
# Streamlit UI
# --------------------------

st.set_page_config(page_title="Tiny Project Post-Mortem", page_icon="🧠", layout="wide")
st.title("🧠 Tiny Project Post-Mortem (No-DB RAG)")
st.caption("Upload a .zip of project files (.txt, .pdf, .docx). Get a cited executive summary.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key", type="password")
    model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"], index=0)
    top_k = st.slider("Top-K chunks", 2, 12, 6)
    chunk_size = st.slider("Chunk size (chars)", 500, 3000, 1200, step=100)
    chunk_overlap = st.slider("Overlap (chars)", 50, 400, 200, step=10)

with st.container(border=True):
    st.subheader("1) Upload your project (.zip)")
    zip_file = st.file_uploader("Drop a .zip (txt/pdf/docx inside)", type=["zip"])

with st.container(border=True):
    st.subheader("2) Ask your question")
    default_q = "Summarize the key technical decisions, major risks, and lessons learned."
    user_q = st.text_area("Question", value=default_q, height=100)
    run = st.button("Run Executive Summary", type="primary", use_container_width=True)

    if run:
        if not zip_file:
            st.error("Please upload a .zip first.")
        else:
            # Unzip and parse
            try:
                with st.spinner("Unzipping and parsing files..."):
                    tmpdir = unzip_to_temp(io.BytesIO(zip_file.getvalue()))
                    files = iter_supported_files(tmpdir)
                    records: List[Dict] = []
                    for f in files:
                        try:
                            text, meta = extract_text_for_file(f)
                            if not text.strip():
                                continue
                            # chunk
                            chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
                            for i, c in enumerate(chunks):
                                records.append({"text": c, "source": meta["source"], "path": meta["path"], "chunk": i})
                        except Exception as e:
                            st.warning(f"Skipping {f.name}: {e}")

                    if not records:
                        st.error("No parsable text found in the archive.")
                        st.stop()

                # Build retriever & search
                with st.spinner("Retrieving relevant context..."):
                    retriever = TfidfRetriever(records)
                    hits = retriever.search(user_q, k=top_k)

                # Build prompt & call OpenAI
                prompt = build_prompt(hits, user_q)
                with st.spinner("Asking the model..."):
                    answer = call_openai(prompt, api_key=api_key, model=model_name)

                st.markdown("### Executive Summary")
                st.write(answer)

                # Sources
                st.markdown("---")
                st.markdown("#### Sources & Retrieved Passages")
                for i, h in enumerate(hits, 1):
                    st.markdown(f"**{i}. {h['source']}**")
                    st.caption(h["path"])
                    st.code(h["text"][:2000])

            except Exception as e:
                st.error(str(e))


from dotenv import load_dotenv
load_dotenv()
"""
RAG API — FastAPI + TF-IDF Vector Search + Claude
Ask questions about any document you upload.

Run:  uvicorn main:app --reload
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
import math
import uuid
import os
from collections import Counter

app = FastAPI(
    title="RAG API",
    description="Upload a document, then ask questions about it using AI.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory document store (replace with ChromaDB/pgvector in production) ──
document_store: list[dict] = []   # each entry: {id, text, filename, chunk_index}


# ── Embedding / Retrieval (TF-IDF) ────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """Lowercase, remove punctuation, split into tokens."""
    import re
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).split()


def tfidf_similarity(query: str, documents: list[str]) -> list[tuple[int, float]]:
    """
    Compute TF-IDF cosine similarity between a query and list of documents.
    Returns sorted list of (index, score) — highest score first.

    In production you'd replace this with ChromaDB, pgvector, or Pinecone.
    The concept is identical: embed → store → similarity search → retrieve.
    """
    all_texts = documents + [query]
    vocab     = list({token for text in all_texts for token in tokenize(text)})
    N         = len(all_texts)

    def vec(text: str) -> list[float]:
        tokens = tokenize(text)
        tf     = Counter(tokens)
        result = []
        for word in vocab:
            tf_score = tf.get(word, 0) / (len(tokens) or 1)
            df       = sum(1 for t in all_texts if word in tokenize(t))
            idf      = math.log((N + 1) / (df + 1))
            result.append(tf_score * idf)
        return result

    def cosine(a: list[float], b: list[float]) -> float:
        dot   = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x ** 2 for x in a))
        mag_b = math.sqrt(sum(x ** 2 for x in b))
        return dot / (mag_a * mag_b + 1e-9)

    q_vec  = vec(query)
    scores = [(i, cosine(q_vec, vec(d))) for i, d in enumerate(documents)]
    return sorted(scores, key=lambda x: -x[1])


# ── Text chunking ─────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks.
    Overlap preserves context at chunk boundaries — key RAG concept.
    """
    chunks = []
    start  = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]   # remove empty chunks


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status":    "RAG API is running!",
        "endpoints": {
            "upload": "POST /upload  — upload a .txt document",
            "ask":    "POST /ask    — ask a question about uploaded docs",
            "stats":  "GET  /stats  — see what's in the document store",
            "reset":  "DELETE /reset — clear all documents",
            "docs":   "GET  /docs   — Swagger UI"
        }
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a .txt file.
    Text is split into overlapping chunks and stored for retrieval.
    """
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files supported.")

    content = await file.read()
    text    = content.decode("utf-8")

    if not text.strip():
        raise HTTPException(status_code=400, detail="File is empty.")

    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        document_store.append({
            "id":          str(uuid.uuid4()),
            "text":        chunk,
            "filename":    file.filename,
            "chunk_index": i
        })

    return {
        "message":     f"'{file.filename}' uploaded and chunked successfully.",
        "chunks":      len(chunks),
        "total_docs":  len(document_store)
    }


class QuestionRequest(BaseModel):
    question: str
    top_k:    int = 3


@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """
    RAG Pipeline:
    1. Search document store for most relevant chunks (TF-IDF similarity)
    2. Build a context string from top-k chunks
    3. Send context + question to Claude
    4. Return Claude's grounded answer
    """
    if not document_store:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Use POST /upload first."
        )

    # Step 1 — Retrieve relevant chunks
    all_texts    = [doc["text"] for doc in document_store]
    ranked       = tfidf_similarity(request.question, all_texts)
    top_indices  = [i for i, _ in ranked[:request.top_k]]
    top_chunks   = [document_store[i] for i in top_indices]

    # Step 2 — Build context
    context = "\n\n---\n\n".join(chunk["text"] for chunk in top_chunks)

    # Step 3 — Ask Claude
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context provided.
If the answer is not in the context, say "I couldn't find that in the uploaded document."

CONTEXT:
{context}

QUESTION: {request.question}

ANSWER:"""

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "question":    request.question,
        "answer":      response.content[0].text,
        "sources":     list({c["filename"] for c in top_chunks}),
        "chunks_used": len(top_chunks)
    }


@app.get("/stats")
def stats():
    """See what documents are currently loaded."""
    files = {}
    for doc in document_store:
        files[doc["filename"]] = files.get(doc["filename"], 0) + 1
    return {
        "total_chunks": len(document_store),
        "files":        [{"name": k, "chunks": v} for k, v in files.items()]
    }


@app.delete("/reset")
def reset():
    """Clear all stored documents."""
    document_store.clear()
    return {"message": "Document store cleared."}

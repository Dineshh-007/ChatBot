# main.py
import io, os, uuid, json, re
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "llama-3.1-8b-instant")
STORE_PATH = "store.json"

app = FastAPI(title="Smart PDF Q&A (FastAPI)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple on-disk store for docs and sessions
if os.path.exists(STORE_PATH):
    with open(STORE_PATH, "r", encoding="utf-8") as f:
        STORE = json.load(f)
else:
    STORE = {"docs": {}, "sessions": {}}

def persist_store():
    with open(STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(STORE, f, ensure_ascii=False, indent=2)

# Embedding model (cached)
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

# Helpers
def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    text = ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
    except Exception:
        pass
    return text

def chunk_text(text: str, chunk_size=700, chunk_overlap=150) -> List[str]:
    if not text:
        return []
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i+chunk_size]
        chunks.append(" ".join(chunk_words))
        i += (chunk_size - chunk_overlap)
    return [c.strip() for c in chunks if len(c.strip()) > 40]

def semantic_retrieve(chunks: List[str], query: str, k: int = 5):
    if not chunks: return []
    chunk_emb = EMBEDDER.encode(chunks, show_progress_bar=False)
    q_emb = EMBEDDER.encode([query], show_progress_bar=False)
    sims = cosine_similarity(q_emb, chunk_emb)[0]
    top_indices = np.argsort(sims)[::-1][:k]
    return [{"index": int(i), "similarity": float(sims[i]), "text": chunks[i]} for i in top_indices]

def make_groq_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)

def call_groq_chat(client: Groq, model: str, context: str, question: str, temperature=0.2, max_tokens=600):
    system_msg = (
        "You are an assistant. Answer ONLY using the provided document context. "
        "If the answer is not present in the context, respond: 'I cannot find that in the document.'"
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "system", "content": f"Document context:\n{context}"},
        {"role": "user", "content": question},
    ]
    comp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=float(temperature),
        max_tokens=int(max_tokens)
    )
    return comp.choices[0].message.content.strip()

# Request/response models
class UploadResponse(BaseModel):
    doc_id: str
    chunks_count: int
    title: Optional[str] = None

class AskRequest(BaseModel):
    doc_id: str
    question: str
    top_k: int = 5
    temperature: float = 0.2
    model: str = DEFAULT_MODEL

class AskResponse(BaseModel):
    answer: str
    top_similarity: float

class SummaryRequest(BaseModel):
    doc_id: str
    model: str = DEFAULT_MODEL
    max_tokens: int = 400

class SessionSaveRequest(BaseModel):
    doc_id: str
    session_name: str
    chat_history: List[Dict[str, str]]  # list of {"role":..., "text":...}

# Endpoints
@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...), chunk_size: int = 700, chunk_overlap: int = 150, title: Optional[str] = None):
    pdf_bytes = await file.read()
    text = extract_text_from_pdf_bytes(pdf_bytes)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text. PDF may be scanned (use OCR).")
    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    doc_id = str(uuid.uuid4())
    STORE["docs"][doc_id] = {"text": text, "chunks": chunks, "title": title or "Document", "meta": {}}
    persist_store()
    return UploadResponse(doc_id=doc_id, chunks_count=len(chunks), title=title)

@app.post("/summary")
async def summarize(req: SummaryRequest):
    doc = STORE["docs"].get(req.doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    # Use top chunks for summary
    context = "\n".join(doc["chunks"][:6]) if doc["chunks"] else doc["text"][:6000]
    if len(context) > 6000:
        context = context[:6000]
    try:
        client = make_groq_client(GROQ_API_KEY)
        prompt = f"Provide a concise 3-5 sentence summary of the following document content:\n\n{context}"
        resp = call_groq_chat(client, req.model, context, prompt, temperature=0.1, max_tokens=req.max_tokens)
        return {"summary": resp}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq error: {e}")

@app.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    doc = STORE["docs"].get(req.doc_id)
    if not doc:
        return AskResponse(answer="Document not found or expired.", top_similarity=0.0)
    sem = semantic_retrieve(doc["chunks"], req.question, k=req.top_k)
    top_sim = sem[0]["similarity"] if sem else 0.0
    if top_sim >= 0.25:
        context = "\n".join([r["text"] for r in sem[:3]])
    else:
        # fallback to top chunks (or full doc)
        context = "\n".join([r["text"] for r in sem[:3]]) if sem else doc["text"][:6000]
    if len(context) > 6000:
        context = context[:6000] + "\n[...]"
    try:
        client = make_groq_client(GROQ_API_KEY)
        answer = call_groq_chat(client, req.model, context, req.question, temperature=req.temperature, max_tokens=600)
    except Exception as e:
        answer = f"Error calling Groq: {e}"
    return AskResponse(answer=answer, top_similarity=top_sim)

@app.get("/list_docs")
def list_docs():
    return [{"doc_id": k, "title": v.get("title", "Document"), "chunks": len(v.get("chunks", []))} for k,v in STORE["docs"].items()]

@app.post("/save_session")
def save_session(req: SessionSaveRequest):
    sid = str(uuid.uuid4())
    STORE["sessions"][sid] = {
        "doc_id": req.doc_id,
        "session_name": req.session_name,
        "chat_history": req.chat_history
    }
    persist_store()
    return {"session_id": sid}

@app.get("/load_session/{session_id}")
def load_session(session_id: str):
    s = STORE["sessions"].get(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Session not found")
    return s

@app.get("/list_sessions")
def list_sessions():
    return [{"session_id": k, "doc_id": v.get("doc_id"), "session_name": v.get("session_name")} for k,v in STORE["sessions"].items()]
import os
import re
import requests
import uvicorn
import chromadb
from fastapi import FastAPI, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import SessionLocal, engine, get_db
import model

app = FastAPI(title="AI Model RAG Application")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")

# =============================================================================
# AI SERVICE CONFIGURATION
# Provide your live Ollama endpoint and model names below or via environment variables:
# e.g., set OLLAMA_HOST=http://localhost:11434
# =============================================================================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://72.61.172.76:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")

# Persistent ChromaDB setup (stores embeddings in ./chroma_db)
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("rag_docs")
print(f"[VectorDB] ChromaDB collection 'rag_docs' ready. Indexed chunks: {collection.count()}")

# Ensure relational database tables exist
model.Base.metadata.create_all(bind=engine)


# ---- SCHEMAS ----
class AddDocument(BaseModel):
    id: str
    text: str

class QueryRequest(BaseModel):
    question: str


# =============================================================================
# DUMMY / LOCAL FALLBACK FUNCTIONS (Active only when Ollama service is offline)
# NOTE: No static hardcoded functions are used here.
# When Ollama is online, all responses are generated dynamically by the LLM.
# =============================================================================
STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "for", "is", "give", "me",
    "code", "and", "with", "on", "at", "by", "this", "that", "how",
    "can", "you", "write", "please"
}

def dummy_embed(text: str, dim: int = 512) -> list[float]:
    """
    [DUMMY EMBEDDING FALLBACK]
    Used ONLY when Ollama nomic-embed-text is unreachable.
    Generates a deterministic hash vector so ChromaDB operations do not crash while offline.
    """
    tokens = re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())
    meaningful = [t for t in tokens if t not in STOPWORDS] or tokens

    vec = [0.0] * dim
    for w in meaningful:
        stem = w[:-1] if len(w) > 3 and w.endswith("s") else w
        h = 0
        for ch in stem:
            h = (h * 31 + ord(ch)) & 0xFFFFFFFF
        idx = h % dim
        vec[idx] += 3.0

    norm = sum(x * x for x in vec) ** 0.5
    return [round(x / norm, 5) for x in vec] if norm > 0 else vec


def dummy_generate_answer(prompt: str, context: str = "", question: str = "") -> str:
    """
    [DUMMY LLM GENERATOR FALLBACK]
    Used ONLY when the Ollama LLM service is offline or unreachable.
    Does NOT use static hardcoded functions.
    Shows the retrieved context if available, and explains how to connect the live LLM.
    """
    if context:
        return (
            f"/* [Notice: Ollama LLM Service Offline]\n"
            f" * The backend could not connect to Ollama at: {OLLAMA_HOST}\n"
            f" * \n"
            f" * Context retrieved from uploaded documents for '{question}':\n"
            f" */\n\n"
            f"{context}\n\n"
            f"/* Once your Ollama service is running with '{LLM_MODEL}',\n"
            f" * the answer will be generated dynamically by the LLM model.\n"
            f" */"
        )
    else:
        return (
            f"/* [Notice: Ollama LLM Service Offline]\n"
            f" * Could not connect to LLM at: {OLLAMA_HOST}\n"
            f" * Target Model: {LLM_MODEL}\n"
            f" *\n"
            f" * Question received:\n"
            f" * \"{question}\"\n"
            f" *\n"
            f" * To get real answers generated directly by the LLM:\n"
            f" * 1. Start Ollama: ollama run {LLM_MODEL}\n"
            f" * 2. Set OLLAMA_HOST if using custom port (e.g. set OLLAMA_HOST=http://127.0.0.1:11434)\n"
            f" */"
        )


# =============================================================================
# CORE AI FUNCTIONS (Direct Ollama Integration)
# =============================================================================
def embed(text: str):
    """
    Generates text embedding using the Ollama nomic-embed-text API.
    Falls back to dummy vectorizer only if the server is offline.
    """
    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=(2.0, 10.0)
        )
        if response.status_code == 200:
            embedding = response.json().get("embedding")
            if embedding:
                return embedding
    except Exception as e:
        print(f"[Embedding Error] Ollama unavailable ({e}). Using local fallback vector.")

    # DUMMY FALLBACK: used only when Ollama is offline
    return dummy_embed(text)


def generate_answer(prompt: str, context: str = "", question: str = "") -> str:
    """
    Sends the prompt directly to the Ollama LLM (e.g. llama3.2:3b)
    and returns the generated response.
    """
    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=(2.0, 60.0)
        )
        if response.status_code == 200:
            llm_text = response.json().get("response", "")
            if llm_text:
                return llm_text
    except Exception as e:
        print(f"[LLM Error] Ollama unavailable ({e}).")

    # DUMMY FALLBACK: used only when Ollama is offline
    return dummy_generate_answer(prompt, context=context, question=question)


# =============================================================================
# API ENDPOINTS
# =============================================================================
@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    """Serves the interactive web interface."""
    return templates.TemplateResponse(request=request, name="chatbot.html")


@app.post("/add")
def add_doc(doc: AddDocument):
    """Directly embeds and indexes a text chunk into ChromaDB."""
    vector = embed(doc.text)
    collection.add(
        ids=[doc.id],
        embeddings=[vector],
        documents=[doc.text]
    )
    return {"status": "added", "id": doc.id}


@app.post("/add_document")
def add_document(doc: model.DocumentCreate, db: Session = Depends(get_db)):
    """Stores a new document in the database (MySQL / SQLite)."""
    try:
        new_doc = model.Document(title=doc.title, content=doc.content, sync_content=False)
        db.add(new_doc)
        db.commit()
        db.refresh(new_doc)
        return {"status": "added", "document_id": new_doc.id, "title": new_doc.title}
    except Exception as e:
        print("[Error] Failed to add document:", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/sync_all")
def sync_all(db: Session = Depends(get_db)):
    """Vectorizes unsynced documents from the database and inserts them into ChromaDB."""
    docs = db.query(model.Document).filter(model.Document.sync_content == False).all()

    if not docs:
        return {"status": "nothing_to_sync", "count": 0}

    for doc in docs:
        vector = embed(doc.content)
        collection.add(
            ids=[str(doc.id)],
            embeddings=[vector],
            documents=[doc.content]
        )
        doc.sync_content = True

    db.commit()
    return {"status": "synced_all", "count": len(docs)}


@app.post("/ask")
def ask(req: QueryRequest):
    """
    RAG Query Pipeline:
    1. Generates embedding for the user's question.
    2. Searches ChromaDB for top relevant context (if documents exist).
    3. Builds the prompt:
       - If relevant documents exist: augmented with Context + Question.
       - If no documents exist: passes question directly to the LLM.
    4. Calls the LLM to generate the answer dynamically.
    5. Returns answer and context to the frontend.
    """
    question_embedding = embed(req.question)

    docs = []
    if collection.count() > 0 and question_embedding:
        n = min(3, collection.count())
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=n
        )
        if results and results.get("documents"):
            docs = results["documents"][0]

    # If document context exists, construct RAG prompt; otherwise prompt directly
    if docs:
        context = "\n\n".join(docs)
        prompt = (
            f"You are a helpful coding and technical assistant. Use the following context to answer the user's question:\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {req.question}\n\n"
            f"Answer:"
        )
    else:
        context = ""
        prompt = req.question

    # Generate answer directly from LLM
    answer = generate_answer(prompt, context=context, question=req.question)

    return {
        "answer": answer,
        "context_used": docs
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import chromadb
import requests
import os
from config import settings

app = FastAPI(title="My RAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Config

# ChromaDB setup
client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
collection = client.get_or_create_collection(settings.COLLECTION_NAME)

# Schemas
# Schema for /ask. The question needs to be validated by pydantic for 422 errors
class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    n_results: int = Field(settings.MAX_RESULTS, ge=1, le=20)
    max_distance: float = Field(settings.CONFIDENCE_THRESHOLD, gt=0) 

class SourceChunk(BaseModel):
    text: str
    source: str
    distance: float

class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    confidence: str

class IngestResponse(BaseModel):
    ingested: int
    message: str

class StatsResponse(BaseModel):
    total_documents: int
    model_info: str

class HealthResponse(BaseModel):
    chromadb: str
    ollama: str
    documents: int

# RAG Logic
SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided CONTEXT section.

Rules:
1. Only use information from the CONTEXT section. Never make up or assume information that isn't there.
2. If the context doesn't contain the answer, say so clearly (e.g. "I don't know" or "I don't have enough information to answer that based on the available documents").
3. Always cite your sources, including filename.
4. Keep answers concise, accurate, and under 150 words.
5. If the retrieved context only partially covers the question, do not stitch together a partial answer from it — apply rule 2 instead.
"""

def retrieve(question: str, n_results: int, max_distance: float):
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(n_results, collection.count()),
    )
    
    chunks = []
    for i in range(len(results['documents'][0])):
        dist = results['distances'][0][i]
        if dist <= max_distance:
            chunks.append(SourceChunk(
                text=results['documents'][0][i],
                source=results['metadatas'][0][i].get('source', ''),
                distance=round(dist, 4)
            ))

    return chunks

def get_confidence(chunks):
    if not chunks:
        return "none"
    best = chunks[0].distance
    if best < 0.7: return "high"
    if best < 1.2: return "medium"
    return "low"

def generate(messages):
    try:
        r = requests.post(f"{settings.OLLAMA_URL}/api/chat", json={
            "model": settings.MODEL_NAME, "messages": messages, "stream": False},
            timeout=120
        )
        data = r.json()
        if "message" not in data:
            raise HTTPException(503, f"Ollama error: {data.get('error', 'Unknown')}")
        return data["message"]["content"]
    except requests.exceptions.Timeout:
        raise HTTPException(503, "Ollama request timed out")
    except requests.exceptions.ConnectionError:
        raise HTTPException(503, "Ollama is not running")
    

# --- Endpoints ---

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if collection.count() == 0:
        return AskResponse(
            answer="I don't have any documents ingested yet.",
            sources=[], confidence="none"
        )
    
    chunks = retrieve(req.question, req.n_results, req.max_distance)
    confidence = get_confidence(chunks)

    if not chunks:
        return AskResponse(
            answer="I don't have relevant information to answer that.",
            sources=[], confidence="none"
        )

    context = "\n\n".join(
        f"[Source: {c.source}]\n{c.text}" for c in chunks
    )
    messages = [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}"},
        {"role": "user", "content": req.question}
    ]

    answer = generate(messages)
    return AskResponse(answer=answer, sources=chunks, confidence=confidence)

@app.post("/ingest", response_model=IngestResponse)
def ingest_documents():
    docs_dir = settings.DOCS_DIRECTORY
    if not os.path.exists(docs_dir):
        raise HTTPException(404, "docs/ directory not found")

    chunks, ids, metadatas = [], [], []
    for filename in sorted(os.listdir(docs_dir)):
        if not filename.endswith(('.txt', '.md')):
            continue
        with open(os.path.join(docs_dir, filename), 'r', encoding='utf-8') as f:
            content = f.read()
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        for i, para in enumerate(paragraphs):
            chunks.append(para)
            ids.append(f"{filename}_{i}")
            metadatas.append({"source": filename, "chunk_index": str(i)})

    if chunks:
        collection.upsert(documents=chunks, ids=ids, metadatas=metadatas)

    return IngestResponse(
        ingested=len(chunks),
        message=f"Ingested {len(chunks)} chunks from {docs_dir}/"
    )

@app.get("/stats", response_model=StatsResponse)
def stats():
    return StatsResponse(
        total_documents=collection.count(),
        model_info=settings.MODEL_NAME
    )


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        doc_count = collection.count()
        chromadb_status = "connected"
    except Exception:
        doc_count = 0
        chromadb_status = "unavailable"

    ollama_ok = False
    try:
        r = requests.get(f"{settings.OLLAMA_URL}/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except requests.exceptions.RequestException:
        pass

    return HealthResponse(
        chromadb=chromadb_status,
        ollama="connected" if ollama_ok else "unavailable",
        documents=doc_count
    )

@app.get("/")
def root():
    return {"message": "My RAG API is running"}


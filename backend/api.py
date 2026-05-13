# backend/api.py
import os
import json
import asyncio

import chromadb
import openai
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from pipeline import process_video, CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL
from guardrails import run_input_guardrails, run_output_guardrails
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware

app = FastAPI(
    title="TubeIQ API",
    description="AI Q&A for YouTube videos with RAG + guardrails",
    version="1.0.0",
)

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
embedder = SentenceTransformer(EMBED_MODEL)
openai_client = openai.OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
processing_state: dict = {"status": "idle", "message": ""}


class ProcessRequest(BaseModel):
    url: str


class AskRequest(BaseModel):
    question: str
    n_results: int = 5


class ProcessResponse(BaseModel):
    status: str
    chunks_indexed: int
    message: str


def format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def retrieve_chunks(question: str, n_results: int = 5) -> list:
    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        raise HTTPException(
            status_code=404,
            detail="No video processed yet. POST to /process first.",
        )

    query_embedding = embedder.encode([question]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "start": meta["start"],
            "end": meta["end"],
            "timestamp": format_timestamp(meta["start"]),
            "similarity": round(1 - dist, 3),
        })

    chunks.sort(key=lambda x: x["start"])
    return chunks


def build_system_prompt(chunks: list) -> str:
    context_lines = []
    for chunk in chunks:
        context_lines.append(
            f"[{chunk['timestamp']} / {chunk['start']:.1f}s] {chunk['text']}"
        )

    context = "\n".join(context_lines)

    return f"""You are an AI assistant that answers questions about a YouTube video based ONLY on the provided transcript excerpts.

RULES:
1. Answer ONLY from the context below. Do not use outside knowledge.
2. Cite timestamps for every factual claim using format [MM:SS].
3. If the answer is not in the context, say: "This topic wasn't covered in the video."
4. Be concise but complete. Use bullet points for multi-part answers.

TRANSCRIPT CONTEXT:
{context}

Remember: cite timestamps [MM:SS] for every claim."""


async def stream_answer(question: str, chunks: list):
    system_prompt = build_system_prompt(chunks)

    sources_data = {
        "type": "sources",
        "sources": [
            {
                "timestamp": c["timestamp"],
                "start": c["start"],
                "text": c["text"][:100] + "...",
                "similarity": c["similarity"],
            }
            for c in chunks
        ],
    }
    yield f"data: {json.dumps(sources_data)}\n\n"

    full_answer = ""

    try:
        stream = openai_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            stream=True,
            temperature=0.1,
            max_tokens=1000,
        )

        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                full_answer += content
                token_data = {"type": "token", "content": content}
                yield f"data: {json.dumps(token_data)}\n\n"
                await asyncio.sleep(0)

        # Run output guardrails
        guardrail_result = run_output_guardrails(full_answer, chunks)

        confidence_data = {
            "type": "confidence",
            "score": guardrail_result["grounding_score"],
            "label": guardrail_result["confidence"],
        }
        yield f"data: {json.dumps(confidence_data)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    except openai.APIError as e:
        error_data = {"type": "error", "message": str(e)}
        yield f"data: {json.dumps(error_data)}\n\n"


@app.get("/health")
async def health():
    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
        count = collection.count()
        return {"status": "ok", "chunks_in_db": count, "processing": processing_state}
    except Exception:
        return {"status": "ok", "chunks_in_db": 0, "processing": processing_state}


@app.post("/process", response_model=ProcessResponse)
async def process(request: ProcessRequest, background_tasks: BackgroundTasks):
    global processing_state

    if processing_state["status"] == "processing":
        raise HTTPException(
            status_code=409,
            detail="Already processing a video. Wait for it to finish."
        )

    def run_pipeline(url: str):
        global processing_state
        processing_state = {"status": "processing", "message": "Downloading audio..."}
        try:
            result = process_video(url)
            processing_state = {
                "status": "complete",
                "message": f"Indexed {result['chunks_indexed']} chunks",
                "chunks": result["chunks_indexed"],
            }
        except Exception as e:
            processing_state = {"status": "error", "message": str(e)}

    background_tasks.add_task(run_pipeline, request.url)

    return ProcessResponse(
        status="started",
        chunks_indexed=0,
        message="Processing started. Poll /health for status.",
    )


@app.post("/ask")
@limiter.limit("10/minute")
async def ask(request: Request, body: AskRequest):
    # Input guardrails
    is_safe, reason = run_input_guardrails(body.question)
    if not is_safe:
        raise HTTPException(
            status_code=400,
            detail=f"Blocked by guardrails: {reason}"
        )

    chunks = retrieve_chunks(body.question, n_results=body.n_results)

    return StreamingResponse(
        stream_answer(body.question, chunks),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/transcript")
async def get_transcript():
    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
        results = collection.get(include=["documents", "metadatas"])

        chunks = [
            {
                "text": doc,
                "start": meta["start"],
                "end": meta["end"],
                "timestamp": format_timestamp(meta["start"]),
            }
            for doc, meta in zip(results["documents"], results["metadatas"])
        ]
        chunks.sort(key=lambda x: x["start"])
        return {"chunks": chunks, "total": len(chunks)}

    except Exception:
        raise HTTPException(status_code=404, detail="No video processed yet.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
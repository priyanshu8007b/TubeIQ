import os
import sys
import yt_dlp
import chromadb
from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

AUDIO_PATH = "audio.webm"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "video_qa"
WHISPER_MODEL = "base"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_WINDOW = 3


def download_audio(url: str, output_path: str = AUDIO_PATH) -> str:
    logger.info(f"Downloading audio from: {url}")

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': output_path.replace('.webm', '.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '128',
        }],
        'quiet': False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get('title', 'Unknown')
        duration = info.get('duration', 0)
        logger.info(f"Downloaded: '{title}' ({duration}s)")

    audio_file = output_path.replace('.webm', '.mp3')
    if not Path(audio_file).exists():
        for ext in ['mp3', 'webm', 'm4a', 'wav', 'ogg']:
            candidate = output_path.replace('.webm', f'.{ext}')
            if Path(candidate).exists():
                audio_file = candidate
                break

    logger.info(f"Audio saved to: {audio_file}")
    return audio_file


def transcribe_audio(audio_path: str) -> dict:
    logger.info(f"Loading faster-whisper model: {WHISPER_MODEL}")
    
    # int8 = fastest on CPU, minimal accuracy loss
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

    logger.info(f"Transcribing: {audio_path}")
    segments_gen, info = model.transcribe(
        audio_path,
        language="en",
        beam_size=1,           # faster (default is 5)
        vad_filter=True,       # skip silent parts = faster
    )

    # Convert generator to list with same format as original Whisper
    segments = []
    for seg in segments_gen:
        segments.append({
            "text": seg.text,
            "start": seg.start,
            "end": seg.end,
        })

    full_text = " ".join(s["text"] for s in segments)
    logger.info(f"Transcription complete. Segments: {len(segments)}")
    
    return {"text": full_text, "segments": segments}


def chunk_segments(segments: list, window: int = CHUNK_WINDOW) -> list:
    chunks = []

    for i in range(0, len(segments), window):
        window_segs = segments[i:i + window]
        merged_text = " ".join(s["text"].strip() for s in window_segs)
        start_time = window_segs[0]["start"]
        end_time = window_segs[-1]["end"]

        chunks.append({
            "text": merged_text,
            "start": round(start_time, 2),
            "end": round(end_time, 2),
            "segment_count": len(window_segs),
        })

    logger.info(f"Created {len(chunks)} chunks from {len(segments)} segments")
    return chunks


def embed_and_store(chunks: list, collection_name: str = COLLECTION_NAME) -> chromadb.Collection:
    logger.info(f"Loading embedder: {EMBED_MODEL}")
    embedder = SentenceTransformer(EMBED_MODEL)

    texts = [c["text"] for c in chunks]
    logger.info(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        chroma_client.delete_collection(collection_name)
        logger.info(f"Deleted existing collection: {collection_name}")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]

        collection.add(
            ids=[f"chunk_{i + j}" for j in range(len(batch))],
            documents=[c["text"] for c in batch],
            embeddings=batch_embeddings,
            metadatas=[{
                "start": c["start"],
                "end": c["end"],
                "segment_count": c["segment_count"],
            } for c in batch],
        )

    logger.info(f"Stored {len(chunks)} chunks in ChromaDB")
    return collection


def process_video(url: str) -> dict:
    logger.info("Starting video processing pipeline")

    audio_path = download_audio(url)
    transcript = transcribe_audio(audio_path)
    chunks = chunk_segments(transcript["segments"], window=CHUNK_WINDOW)
    collection = embed_and_store(chunks)

    Path(audio_path).unlink(missing_ok=True)
    logger.info("Cleaned up audio file")

    result = {
        "status": "success",
        "chunks_indexed": len(chunks),
        "full_transcript": transcript["text"],
        "duration_seconds": chunks[-1]["end"] if chunks else 0,
    }

    logger.info(f"Pipeline complete: {result}")
    return result


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    result = process_video(url)
    print(f"\n✅ Done! Indexed {result['chunks_indexed']} chunks")
    print(f"📝 Transcript preview: {result['full_transcript'][:200]}...")
"""
Chunks transcripts, creates embeddings via Azure OpenAI, and stores them in Pinecone.
"""

import json
import hashlib
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from openai import AzureOpenAI
from config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_DIMENSIONS,
    AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
)

_openai = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
)


_pinecone = Pinecone(api_key=PINECONE_API_KEY)


def _get_pinecone_index():
    """Create the Pinecone index if it doesn't exist, then return it."""
    existing = [idx.name for idx in _pinecone.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        _pinecone.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSIONS,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return _pinecone.Index(PINECONE_INDEX_NAME)


def _chunk_text(text, chunk_size=400, overlap=50):
    """
    Split text into overlapping chunks (by word count).
    chunk_size=400 words is ~500 tokens, a safe size for most embedding models.
    """
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def _embed(text):
    """Return embedding vector for a piece of text."""
    response = _openai.embeddings.create(
        input=text,
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    )
    return response.data[0].embedding


def get_indexed_ids():
    """Return set of video IDs that are already indexed in Pinecone.

    Checks by fetching the first chunk ID (chunk 0) for every transcript
    file — one batch Pinecone call instead of one per video.
    """
    from config import TRANSCRIPT_DIR
    index = _get_pinecone_index()

    # Build a map of {first_chunk_id -> video_id} for all transcript files
    candidate = {
        hashlib.md5(f"{f.stem}_0".encode()).hexdigest(): f.stem
        for f in TRANSCRIPT_DIR.glob("*.json")
    }
    if not candidate:
        return set()

    response = index.fetch(ids=list(candidate.keys()))
    return {candidate[vid_id] for vid_id in response.vectors}


def index_transcript(transcript_file):
    """
    Chunk a transcript, embed each chunk, and upsert into Pinecone.

    Args:
        transcript_file: Path to a transcript JSON file

    Returns:
        Number of chunks indexed
    """
    transcript_file = Path(transcript_file)
    data = json.loads(transcript_file.read_text())
    text = data.get("transcript", "").strip()

    if not text:
        return 0

    index = _get_pinecone_index()
    chunks = _chunk_text(text)

    # Use file stem as authoritative video_id so it always matches get_indexed_ids()
    video_id = data.get("id", "") or transcript_file.stem

    vectors = []
    for i, chunk in enumerate(chunks):
        # Stable ID: md5 of video_id + chunk position
        chunk_id = hashlib.md5(f"{video_id}_{i}".encode()).hexdigest()
        vectors.append(
            {
                "id": chunk_id,
                "values": _embed(chunk),
                "metadata": {
                    "text": chunk,
                    "video_id": video_id,
                    "title": data.get("title", "Unknown"),
                    "channel": data.get("channel", "Unknown"),
                    "url": data.get("url", ""),
                    "upload_date": data.get("upload_date", ""),
                    "chunk_index": i,
                },
            }
        )

    # Upsert in batches of 100 (Pinecone limit per call)
    for i in range(0, len(vectors), 100):
        index.upsert(vectors=vectors[i : i + 100])

    return len(chunks)

"""
Answers questions using RAG:
  1. Embed the user's question with Azure OpenAI
  2. Search Pinecone for the most relevant transcript chunks
  3. Send context + question to Azure OpenAI GPT for an answer
"""

from pinecone import Pinecone
from openai import AzureOpenAI
from config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME,
    AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_CHAT_DEPLOYMENT, AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
)

_openai = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
)
_pinecone = Pinecone(api_key=PINECONE_API_KEY)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on YouTube video transcripts.
Use only the provided context to answer. If the answer is not in the context, say so honestly.
Be concise and clear. Do not make up information."""


def _embed(text):
    response = _openai.embeddings.create(
        input=text,
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    )
    return response.data[0].embedding


def answer(question, history):
    """
    Answer a question using RAG.

    Args:
        question: The user's question string
        history:  List of previous {"role": ..., "content": ...} messages

    Returns:
        (answer_text, sources_list)
        sources_list is a list of {"title": ..., "url": ..., "score": ...} dicts
    """
    # 1. Embed the question
    query_vector = _embed(question)

    # 2. Search Pinecone
    index = _pinecone.Index(PINECONE_INDEX_NAME)
    results = index.query(vector=query_vector, top_k=5, include_metadata=True)

    # 3. Build context and deduplicated source list
    context_blocks = []
    sources = []
    seen_urls = set()

    for match in results.matches:
        if match.score < 0.30:   # ignore low-relevance results
            continue
        meta = match.metadata
        context_blocks.append(f"[Video: {meta.get('title', 'Unknown')}]\n{meta.get('text', '')}")

        url = meta.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(
                {
                    "title": meta.get("title", "Unknown"),
                    "url": url,
                    "score": round(float(match.score), 3),
                }
            )

    context = "\n\n---\n\n".join(context_blocks)

    # 4. Build the message list for the chat model
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if context:
        messages.append(
            {
                "role": "system",
                "content": f"Relevant transcript excerpts:\n\n{context}",
            }
        )

    # Include last 6 turns of conversation for multi-turn awareness
    for msg in history[-6:]:
        if msg.get("role") in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": question})

    # 5. Get the answer
    response = _openai.chat.completions.create(
        model=AZURE_OPENAI_CHAT_DEPLOYMENT,
        messages=messages,
        temperature=0.5,
        max_tokens=1000,
    )

    return response.choices[0].message.content, sources

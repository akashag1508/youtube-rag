# YouTube Knowledge Base

Turn YouTube videos into a searchable knowledge base. This Streamlit app downloads audio from channels or playlists, transcribes it with Deepgram, indexes transcript chunks in Pinecone, and uses Azure OpenAI to answer questions with links back to relevant videos.

> **The idea:** instead of searching through hours of video manually, ask a question in natural language and get an answer grounded in the transcripts you have indexed.

## At a glance

- **Ingest:** download recent audio from YouTube channel or playlist URLs with `yt-dlp`.
- **Transcribe:** turn audio into text with Deepgram's `nova-2` model.
- **Index:** split transcripts into overlapping chunks, embed them with Azure OpenAI, and store them in Pinecone.
- **Ask:** retrieve relevant chunks and generate answers with Azure OpenAI Chat Completions, including source-video links.
- **Operate:** manage the pipeline from a four-step Streamlit UI; already downloaded, transcribed, and indexed videos are detected so you can process pending items.

## Architecture

```mermaid
flowchart LR
    YT[YouTube channels / playlists] -->|yt-dlp| A[Audio files + video metadata\n downloads/]
    A -->|Deepgram nova-2| T[Transcript JSON\n transcripts/]
    T -->|400-word chunks\n50-word overlap| E[Azure OpenAI embeddings]
    E -->|vectors + text metadata| P[(Pinecone index)]

    U[Your question] --> Q[Azure OpenAI embeddings]
    Q -->|similarity search: top 5| P
    P -->|relevant transcript excerpts| L[Azure OpenAI chat model]
    H[Recent chat history] --> L
    L --> R[Answer + source video links]
    R --> UI[Streamlit app]
    UI --> U
```

The app is a local Streamlit interface; the managed AI and vector services are called through their APIs. Audio and transcript files live under the project directory, while transcript vectors and their metadata are stored in Pinecone.

## Quick start

### 1. Requirements

- Python 3.9 or newer (use a version supported by the installed provider SDKs).
- API access and credentials for **Deepgram**, **Pinecone**, and **Azure OpenAI**.
- An Azure OpenAI chat deployment and an embedding deployment. The configured embedding model must produce **1536-dimensional** vectors to match this project's index configuration.

### 2. Install and configure

```bash
git clone https://github.com/akashag1508/youtube-rag.git
cd youtube-rag
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a local `.env` from the example and fill in your provider credentials and Azure deployment names:

```bash
# macOS / Linux
cp .env.example .env

# Windows PowerShell
# Copy-Item .env.example .env
```

The app reads these settings in `config.py`:

| Variable | Purpose |
| --- | --- |
| `DEEPGRAM_API_KEY` | Audio transcription API key |
| `PINECONE_API_KEY` | Pinecone API key |
| `PINECONE_INDEX_NAME` | Index name; defaults to `youtube-rag` |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource endpoint |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key |
| `AZURE_OPENAI_API_VERSION` | Azure OpenAI API version; defaults to `2024-02-01` |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | Your chat deployment name; defaults to `gpt-35-turbo` |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Your embedding deployment name; defaults to `text-embedding-ada-002` |

Deployment names must match the deployments in your Azure resource; the defaults are examples, not guarantees that your resource has those deployments. Keep `.env` private and never commit real credentials.

### 3. Launch

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal. Open it in your browser to use the app.

## Using the app

1. **Download:** add one YouTube channel or playlist URL per line, choose the number of videos and date range, then start the download. You can also edit `channels.txt`.
2. **Transcribe:** transcribe pending audio files. Results are saved as JSON in `transcripts/`.
3. **Index:** embed pending transcript chunks and upsert them to Pinecone. If the index does not exist, the application creates a cosine-similarity index with dimension 1536 in AWS `us-east-1`.
4. **Chat:** ask a question about the indexed videos. The retriever searches the top five matches, ignores results below a relevance score of `0.30`, and displays source links when available.

Each step can incur provider usage or cloud charges. Download and process only content you are authorized to use, and follow applicable YouTube terms, copyright rules, and provider policies.

## Project layout

```text
.
├── app.py             # Streamlit UI and pipeline orchestration
├── downloader.py      # yt-dlp download and video metadata handling
├── transcriber.py     # Deepgram transcription and transcript persistence
├── vectorizer.py      # Transcript chunking, Azure embeddings, Pinecone indexing
├── chatbot.py         # Retrieval-augmented question answering
├── config.py          # Environment variables and local data paths
├── channels.txt       # Default YouTube channel / playlist URLs
├── downloads/         # Downloaded audio and metadata (created at runtime, not in git)
├── transcripts/       # Transcript JSON files (created at runtime, not in git)
├── .env.example       # Environment variable template
└── requirements.txt   # Python dependencies
```

## Notes for running and contributing

- **Pinecone compatibility:** the index is created with 1536 dimensions and cosine similarity. If you configure a different embedding model, verify its output dimension and use a compatible Pinecone index.
- **Generated and sensitive data:** `.env`, `downloads/` and `transcripts/` are ignored by Git. Audio, video metadata and transcripts are created on your machine when you run the pipeline and may contain copyrighted material, so they are never committed. A fresh clone starts with an empty knowledge base.
- **Costs and limits:** transcription, embedding, chat, and Pinecone usage may be billable. Start with a small number of videos and check provider quotas and pricing.
- **Tests:** no automated test suite is included yet. Validate provider credentials and a small end-to-end run in your own environment.
- **License:** no license is currently declared. Until one is added, do not assume others have permission to reuse or redistribute this project's code.

## Implementation details

- Transcript chunks are split by word count (400 words, with a 50-word overlap).
- Embeddings are stored with text, video ID, title, channel, URL, upload date, and chunk index as metadata.
- The chat prompt instructs the model to answer from the retrieved context and say when the context does not contain an answer. The most recent six history messages are included for conversational context.
- Local directories are initialized by `config.py` when the app starts.

## Built with

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

Python · Streamlit · yt-dlp · Deepgram · Azure OpenAI · Pinecone

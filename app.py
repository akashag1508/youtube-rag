"""
YouTube Knowledge Base
======================
A Streamlit app that lets you:
  1. Download audio from YouTube channels
  2. Transcribe it with Deepgram
  3. Index it in Pinecone
  4. Chat with all your videos using Azure OpenAI
"""

import streamlit as st
import streamlit.components.v1 as components

import downloader
import transcriber
import vectorizer
import chatbot
from config import DOWNLOAD_DIR, TRANSCRIPT_DIR, CHANNELS_FILE

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Knowledge Base",
    page_icon="🎥",
    layout="wide",
)

st.title("🎥 YouTube Knowledge Base")
st.caption("Download → Transcribe → Index → Chat")

# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    max_videos = st.number_input(
        "Max videos per channel",
        min_value=1,
        max_value=200,
        value=20,
        help="How many of the most recent videos to download",
    )

    date_options = {
        "All time": None,
        "Last 3 months": 90,
        "Last 6 months": 180,
        "Last year": 365,
        "Last 3 years": 1095,
    }
    date_choice = st.selectbox("Date range", list(date_options.keys()))
    days_back = date_options[date_choice]

    st.divider()
    st.header("📖 Quick Setup Guide")
    with st.expander("First time? Click here"):
        st.markdown(
            """
**Step 1 — Install dependencies**
Open a terminal in the `youtube-rag` folder and run:
```
pip install -r requirements.txt
```

**Step 2 — Add your API keys**
- Copy `.env.example` → `.env`
- Fill in your Deepgram, Pinecone, and Azure OpenAI keys

**Step 3 — Add channels**
- Edit the text box in the **Download** tab
- Paste your YouTube channel URLs

**Step 4 — Run the pipeline**
Click the buttons in order:
Download → Transcribe → Index → Chat
"""
        )

# ── Tabs ───────────────────────────────────────────────────
tab_dl, tab_tr, tab_idx, tab_chat = st.tabs(
    ["📥 1. Download", "📝 2. Transcribe", "🗄️ 3. Index", "💬 4. Chat"]
)


# ══════════════════════════════════════════════════════════
# TAB 1 — DOWNLOAD
# ══════════════════════════════════════════════════════════
with tab_dl:
    st.header("Download Audio from YouTube")
    st.info(
        "Edit the channel list below, then click **Start Download**. "
        "Audio files land in the `downloads/` folder."
    )

    # Load existing channels.txt
    default_text = CHANNELS_FILE.read_text() if CHANNELS_FILE.exists() else ""
    channels_input = st.text_area(
        "YouTube Channels (one URL per line, # = comment)",
        value=default_text,
        height=180,
    )

    # Dragger to select number of videos to download per channel (1-100, default 5)
    num_videos = st.slider(
        "Videos per channel to download",
        min_value=1,
        max_value=100,
        value=5,
        help="Number of videos to download per channel for transcription",
    )

    col1, _ = st.columns([1, 4])
    with col1:
        save_clicked = st.button("💾 Save channels.txt")
    if save_clicked:
        CHANNELS_FILE.write_text(channels_input)
        st.success("Saved!")

    st.divider()

    if st.button("🚀 Start Download", type="primary"):
        urls = [
            line.strip()
            for line in channels_input.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

        if not urls:
            st.error("No URLs found. Add at least one YouTube URL above.")
        else:
            total_downloaded = []
            prog = st.progress(0)
            status = st.empty()

            for idx, url in enumerate(urls):
                status.info(f"Channel {idx + 1}/{len(urls)}: {url}")
                try:
                    videos = downloader.download_channel(
                        url,
                        max_videos=num_videos,
                        days_back=days_back,
                        progress_callback=lambda m: status.info(m),
                    )
                    total_downloaded.extend(videos)
                except Exception as e:
                    st.error(f"Error with {url}: {e}")
                prog.progress((idx + 1) / len(urls))

            st.success(f"✅ Done! {len(total_downloaded)} video(s) downloaded.")

    # ── Show already-downloaded videos ──
    st.divider()
    st.subheader("Downloaded Videos")
    videos = downloader.get_downloaded_videos()

    # Button to backfill missing metadata for existing audio files
    if st.button("🔁 Backfill missing metadata"):
        with st.spinner("Fetching metadata for files missing .json..."):
            result = downloader.backfill_metadata(progress_callback=lambda m: st.info(m))
        fixed = result.get("fixed", [])
        failed = result.get("failed", [])
        if fixed:
            st.success(f"Fixed metadata for {len(fixed)} file(s).")
        if failed:
            st.error(f"Failed to fetch metadata for {len(failed)} file(s). See details below.")
            for vid, err in failed:
                st.write(f"- {vid}: {err}")
        # Refresh to show newly-created metadata
        # Refresh to show newly-created metadata: prefer experimental_rerun, fallback to JS reload
        try:
            st.experimental_rerun()
        except Exception:
            try:
                # Use a small delayed client-side reload so the success message is visible
                components.html("<script>setTimeout(()=>location.reload(), 800);</script>", height=0)
            except Exception:
                st.info("Metadata updated. Please refresh the page to see changes.")

    if videos:
        for v in videos:
            audio = downloader.find_audio_file(v.get("id", ""))
            icon = "🎵" if audio else "⚠️"
            title = v.get('title', v.get('id', 'Unknown'))
            url = v.get('url', '')
            meta_info = f"*{v.get('channel', 'Unknown')}*  ({v.get('upload_date', '')})"
            if url:
                st.write(f"{icon} [{title}]({url})  —  {meta_info}")
            else:
                st.write(f"{icon} {title}  —  {meta_info}")
    else:
        st.info("No videos downloaded yet.")


# ══════════════════════════════════════════════════════════
# TAB 2 — TRANSCRIBE
# ══════════════════════════════════════════════════════════
with tab_tr:
    st.header("Transcribe Audio Files")
    st.info("Sends each audio file to Deepgram and saves the text to `transcripts/`.")

    # Find all audio files
    audio_files = (
        list(DOWNLOAD_DIR.glob("*.m4a"))
        + list(DOWNLOAD_DIR.glob("*.webm"))
        + list(DOWNLOAD_DIR.glob("*.mp3"))
        + list(DOWNLOAD_DIR.glob("*.opus"))
        + list(DOWNLOAD_DIR.glob("*.ogg"))
    )

    if not audio_files:
        st.warning("No audio files found. Complete the **Download** step first.")
    else:
        done_ids = transcriber.get_transcribed_ids()
        pending = [f for f in audio_files if f.stem not in done_ids]

        col1, col2, col3 = st.columns(3)
        col1.metric("Total audio files", len(audio_files))
        col2.metric("Already transcribed", len(done_ids))
        col3.metric("Pending", len(pending))

        st.divider()

        if not pending:
            st.success("✅ All audio files have been transcribed!")
        else:
            if st.button("📝 Transcribe All Pending", type="primary"):
                prog = st.progress(0)
                status = st.empty()
                errors = []

                for i, audio_file in enumerate(pending):
                    status.info(
                        f"Transcribing {i + 1}/{len(pending)}: {audio_file.name}"
                    )
                    try:
                        transcriber.transcribe_audio(audio_file)
                    except Exception as e:
                        errors.append(f"{audio_file.name}: {e}")
                    prog.progress((i + 1) / len(pending))

                if errors:
                    for err in errors:
                        st.error(err)
                else:
                    st.success("✅ All files transcribed successfully!")

        # Show completed transcripts
        st.divider()
        st.subheader("Completed Transcripts")
        for t in transcriber.get_transcripts():
            with st.expander(f"📄 {t.get('title', t.get('id', 'Unknown'))}"):
                preview = t.get("transcript", "")[:500]
                st.write(preview + ("…" if len(t.get("transcript", "")) > 500 else ""))


# ══════════════════════════════════════════════════════════
# TAB 3 — INDEX
# ══════════════════════════════════════════════════════════
with tab_idx:
    st.header("Index Transcripts to Pinecone")
    st.info(
        "Splits each transcript into chunks, creates embeddings with Azure OpenAI, "
        "and stores them in your Pinecone index."
    )

    transcript_files = list(TRANSCRIPT_DIR.glob("*.json"))

    if not transcript_files:
        st.warning("No transcripts found. Complete the **Transcribe** step first.")
    else:
        indexed_ids = vectorizer.get_indexed_ids()
        pending_files = [tf for tf in transcript_files if tf.stem not in indexed_ids]

        col1, col2, col3 = st.columns(3)
        col1.metric("Total transcripts", len(transcript_files))
        col2.metric("Already indexed", len(indexed_ids))
        col3.metric("Pending", len(pending_files))

        st.divider()

        if not pending_files:
            st.success("✅ All transcripts are already indexed!")
        else:
            if st.button("🗄️ Index Pending to Pinecone", type="primary"):
                prog = st.progress(0)
                status = st.empty()
                total_chunks = 0
                errors = []

                for i, tf in enumerate(pending_files):
                    status.info(f"Indexing {i + 1}/{len(pending_files)}: {tf.stem}")
                    try:
                        chunks = vectorizer.index_transcript(tf)
                        total_chunks += chunks
                    except Exception as e:
                        errors.append(f"{tf.name}: {e}")
                    prog.progress((i + 1) / len(pending_files))

                if errors:
                    for err in errors:
                        st.error(err)
                else:
                    st.success(
                        f"✅ Done! Indexed **{total_chunks}** chunks from "
                        f"**{len(pending_files)}** transcript(s)."
                    )


# ══════════════════════════════════════════════════════════
# TAB 4 — CHAT
# ══════════════════════════════════════════════════════════
with tab_chat:
    st.header("💬 Chat with Your Videos")
    st.info(
        "Ask any question. The app searches your indexed transcripts and "
        "uses Azure OpenAI to compose an answer, with links to the source videos."
    )

    # Initialise chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Clear chat button
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

    # Render existing messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Source videos"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"- [{src['title']}]({src['url']})  "
                            f"*(relevance: {src['score']})*"
                        )

    # Chat input
    if prompt := st.chat_input("Ask anything about your videos…"):
        # Show user message immediately
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get and show assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching transcripts and generating answer…"):
                try:
                    reply, sources = chatbot.answer(
                        prompt, st.session_state.messages[:-1]
                    )
                    st.markdown(reply)
                    if sources:
                        with st.expander("📚 Source videos"):
                            for src in sources:
                                st.markdown(
                                    f"- [{src['title']}]({src['url']})  "
                                    f"*(relevance: {src['score']})*"
                                )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": reply, "sources": sources}
                    )
                except Exception as e:
                    err_msg = f"Error: {e}"
                    st.error(err_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg, "sources": []}
                    )

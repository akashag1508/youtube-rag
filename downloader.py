"""
Downloads audio from YouTube channels or playlists using yt-dlp.
Audio is saved to the downloads/ folder. Metadata is saved as .json alongside each file.
"""

import yt_dlp
import json
import datetime
from pathlib import Path
from config import DOWNLOAD_DIR


def download_channel(channel_url, max_videos=20, days_back=None, progress_callback=None):
    """
    Download audio from a YouTube channel or playlist.

    Args:
        channel_url:       YouTube channel or playlist URL
        max_videos:        Maximum number of videos to download (most recent first)
        days_back:         Only download videos uploaded within this many days (None = all time)
        progress_callback: Optional function(message) called with status updates

    Returns:
        List of metadata dicts for all downloaded videos
    """

    def _log(msg):
        if progress_callback:
            progress_callback(msg)

    # Build date filter string for yt-dlp (format: YYYYMMDD)
    dateafter = None
    if days_back:
        cutoff = datetime.date.today() - datetime.timedelta(days=days_back)
        dateafter = cutoff.strftime("%Y%m%d")

    newly_downloaded = set()

    def _on_progress(d):
        if d["status"] == "downloading":
            pct = d.get("_percent_str", "").strip()
            name = Path(d.get("filename", "")).name
            _log(f"Downloading: {name}  {pct}")
        elif d["status"] == "finished":
            filename = d.get("filename", "")
            stem = Path(filename).stem
            newly_downloaded.add(stem)

            # Save metadata immediately when a file finishes downloading.
            # yt-dlp provides an 'info_dict' in the progress hook containing
            # video metadata. Writing metadata here ensures a .json exists
            # even if the outer extraction loop is interrupted.
            info = d.get("info_dict") or {}
            meta = {
                "id": info.get("id", stem),
                "title": info.get("title", stem),
                "channel": info.get("channel") or info.get("uploader") or "Unknown",
                "upload_date": info.get("upload_date", ""),
                "url": info.get("webpage_url") or f"https://www.youtube.com/watch?v={info.get('id', stem)}",
                "duration": info.get("duration", 0),
            }
            try:
                meta_path = DOWNLOAD_DIR / f"{meta['id']}.json"
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
            except Exception:
                pass

            _log(f"Saved: {Path(filename).name}")

    ydl_opts = {
        # Prefer m4a, fall back to webm, then any best audio — no FFmpeg needed
        "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
        "outtmpl": str(DOWNLOAD_DIR / "%(id)s.%(ext)s"),
        "download_archive": str(DOWNLOAD_DIR / "archive.txt"),  # skip already-downloaded
        "playlistend": max_videos,
        "ignoreerrors": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_on_progress],
    }

    if dateafter:
        ydl_opts["dateafter"] = dateafter

    _log(f"Connecting to: {channel_url}")

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=True)

    if not info:
        _log("No videos found or channel is unavailable.")
        return []

    # Collect entries (playlist) or single video
    entries = info.get("entries", [info])

    downloaded = []
    for entry in entries:
        if not entry:
            continue

        video_id = entry.get("id", "")
        if not video_id:
            continue

        meta = {
            "id": video_id,
            "title": entry.get("title", "Unknown"),
            "channel": entry.get("channel") or entry.get("uploader", "Unknown"),
            "upload_date": entry.get("upload_date", ""),
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "duration": entry.get("duration", 0),
        }

        # Always write/refresh metadata JSON
        meta_path = DOWNLOAD_DIR / f"{video_id}.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        # Only count videos that were actually downloaded this run
        if video_id in newly_downloaded:
            downloaded.append(meta)

    skipped = len(entries) - len(downloaded) if entries else 0
    _log(f"Done. {len(downloaded)} new, {skipped} already existed.")
    return downloaded


def get_downloaded_videos():
    """Return list of all downloaded video metadata dicts.

    If a metadata JSON is missing for an audio file, synthesize a minimal
    metadata dict so the UI shows all audio files present in the downloads/
    folder.
    """
    videos = []
    seen_ids = set()

    # Load existing metadata JSON files first
    for meta_file in sorted(DOWNLOAD_DIR.glob("*.json")):
        try:
            meta = json.loads(meta_file.read_text())
            videos.append(meta)
            if meta.get("id"):
                seen_ids.add(meta.get("id"))
        except Exception:
            pass

    # Include audio files that don't have a metadata JSON
    for ext in ["m4a", "webm", "mp3", "opus", "ogg"]:
        for audio_file in sorted(DOWNLOAD_DIR.glob(f"*.{ext}")):
            stem = audio_file.stem
            if stem in seen_ids:
                continue
            videos.append(
                {
                    "id": stem,
                    "title": stem,
                    "channel": "Unknown",
                    "upload_date": "",
                    "url": "",
                    "duration": 0,
                }
            )
            seen_ids.add(stem)

    return videos


def find_audio_file(video_id):
    """Return Path to audio file for a given video_id, or None if not found."""
    for ext in ["m4a", "webm", "mp3", "opus", "ogg"]:
        path = DOWNLOAD_DIR / f"{video_id}.{ext}"
        if path.exists():
            return path
    return None


def backfill_metadata(progress_callback=None):
    """
    For audio files that are missing a metadata JSON, attempt to fetch
    video metadata using yt-dlp (extract_info with download=False) and
    write a minimal {id}.json alongside the audio file.

    Args:
        progress_callback: optional callable(message) for progress updates

    Returns:
        dict with 'fixed': [ids], 'failed': [(id, error_str)]
    """
    ydl_opts = {"quiet": True, "no_warnings": True}

    # Collect audio stems that are missing metadata
    audio_stems = []
    for ext in ["m4a", "webm", "mp3", "opus", "ogg"]:
        for f in sorted(DOWNLOAD_DIR.glob(f"*.{ext}")):
            stem = f.stem
            if not (DOWNLOAD_DIR / f"{stem}.json").exists():
                audio_stems.append(stem)

    total = len(audio_stems)
    if total == 0:
        if progress_callback:
            progress_callback("No missing metadata files found.")
        return {"fixed": [], "failed": []}

    fixed = []
    failed = []

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for i, video_id in enumerate(audio_stems):
            try:
                if progress_callback:
                    progress_callback(f"Fetching metadata for {video_id} ({i+1}/{total})")

                url = f"https://www.youtube.com/watch?v={video_id}"
                info = ydl.extract_info(url, download=False)

                meta = {
                    "id": info.get("id", video_id),
                    "title": info.get("title", video_id),
                    "channel": info.get("channel") or info.get("uploader") or "Unknown",
                    "upload_date": info.get("upload_date", ""),
                    "url": info.get("webpage_url") or url,
                    "duration": info.get("duration", 0),
                }

                meta_path = DOWNLOAD_DIR / f"{meta['id']}.json"
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
                fixed.append(video_id)
            except Exception as e:
                failed.append((video_id, str(e)))

    return {"fixed": fixed, "failed": failed}

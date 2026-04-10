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

    def _on_progress(d):
        if d["status"] == "downloading":
            pct = d.get("_percent_str", "").strip()
            name = Path(d.get("filename", "")).name
            _log(f"Downloading: {name}  {pct}")
        elif d["status"] == "finished":
            _log(f"Saved: {Path(d.get('filename', '')).name}")

    ydl_opts = {
        # Prefer m4a, fall back to webm, then any best audio — no FFmpeg needed
        "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
        "outtmpl": str(DOWNLOAD_DIR / "%(id)s.%(ext)s"),
        "playlistend": max_videos,   # stop after this many videos
        "ignoreerrors": True,        # skip unavailable videos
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

        # Save metadata as JSON next to the audio file
        meta_path = DOWNLOAD_DIR / f"{video_id}.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        downloaded.append(meta)

    _log(f"Done. {len(downloaded)} video(s) processed.")
    return downloaded


def get_downloaded_videos():
    """Return list of all downloaded video metadata dicts."""
    videos = []
    for meta_file in sorted(DOWNLOAD_DIR.glob("*.json")):
        try:
            videos.append(json.loads(meta_file.read_text()))
        except Exception:
            pass
    return videos


def find_audio_file(video_id):
    """Return Path to audio file for a given video_id, or None if not found."""
    for ext in ["m4a", "webm", "mp3", "opus", "ogg"]:
        path = DOWNLOAD_DIR / f"{video_id}.{ext}"
        if path.exists():
            return path
    return None

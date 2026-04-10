"""
Transcribes audio files using the Deepgram API (nova-2 model).
Transcripts are saved as JSON files in the transcripts/ folder.
"""

import json
from pathlib import Path
from deepgram import DeepgramClient, PrerecordedOptions
from config import DEEPGRAM_API_KEY, DOWNLOAD_DIR, TRANSCRIPT_DIR


def transcribe_audio(audio_file):
    """
    Transcribe a single audio file and save the result.

    Args:
        audio_file: Path object pointing to the audio file

    Returns:
        Dict with transcript text and video metadata
    """
    audio_file = Path(audio_file)

    # Load metadata saved during download
    meta_file = DOWNLOAD_DIR / f"{audio_file.stem}.json"
    meta = {}
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())

    # Call Deepgram
    client = DeepgramClient(DEEPGRAM_API_KEY)

    with open(audio_file, "rb") as f:
        audio_bytes = f.read()

    options = PrerecordedOptions(
        model="nova-2",
        language="en",
        smart_format=True,   # adds punctuation, capitalisation, etc.
        punctuate=True,
        paragraphs=True,
    )

    response = client.listen.prerecorded.v("1").transcribe_file(
        {"buffer": audio_bytes},
        options,
    )

    transcript_text = response.results.channels[0].alternatives[0].transcript

    # Build result dict
    result = {
        **meta,
        "transcript": transcript_text,
    }

    # Save to transcripts/ folder
    out_path = TRANSCRIPT_DIR / f"{audio_file.stem}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    return result


def get_transcribed_ids():
    """Return a set of video IDs that have already been transcribed."""
    return {f.stem for f in TRANSCRIPT_DIR.glob("*.json")}


def get_transcripts():
    """Return list of all saved transcript dicts."""
    transcripts = []
    for f in sorted(TRANSCRIPT_DIR.glob("*.json")):
        try:
            transcripts.append(json.loads(f.read_text()))
        except Exception:
            pass
    return transcripts

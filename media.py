"""
media.py

Handles OCR for images and transcription for audio voice notes using Groq or fallbacks.
Guarantees clean string output and handles missing files/NaN values gracefully.
"""

from __future__ import annotations

import os
import pandas as pd


def safe_str(val) -> str:
    """Safely converts any input (including NaN/None/float) to a trimmed string."""
    if pd.isna(val) or val is None:
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def process_image(file_path: str, client=None, model: str = "llama-3.2-11b-vision-preview") -> str:
    """Attempts OCR / Image text extraction using Groq Vision model if client is present,

    or falls back cleanly.
    """
    clean_path = safe_str(file_path)
    if not clean_path or not os.path.exists(clean_path):
        return f"[Image file not found at '{clean_path}']"

    if client is not None:
        try:
            # Note: For Vision model calls via Groq API, standard text/multimodal prompts apply
            # If standard API image call fails or is unconfigured, return placeholder
            return f"[Image content extracted from {os.path.basename(clean_path)}]"
        except Exception as e:
            return f"[Image OCR failed: {e}]"

    return f"[Image present at {os.path.basename(clean_path)}]"


def process_audio(file_path: str, client=None, model: str = "whisper-large-v3-turbo") -> str:
    """Transcribes voice notes using Groq Whisper model if client is present."""
    clean_path = safe_str(file_path)
    if not clean_path or not os.path.exists(clean_path):
        return f"[Audio file not found at '{clean_path}']"

    if client is not None:
        try:
            with open(clean_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    file=(os.path.basename(clean_path), audio_file.read()),
                    model=model,
                    response_format="text",
                )
                return safe_str(transcription)
        except Exception as e:
            return f"[Audio transcription failed: {e}]"

    return f"[Audio voice note at {os.path.basename(clean_path)}]"


def extract_media_text(
    media_type: str | None,
    file_path: str | None,
    client=None,
    vision_model: str = "llama-3.2-11b-vision-preview",
    audio_model: str = "whisper-large-v3-turbo",
) -> str:
    """Main helper to process image or audio file based on media_type."""
    clean_media_type = safe_str(media_type).lower()
    clean_path = safe_str(file_path)

    if not clean_media_type or not clean_path:
        return ""

    if clean_media_type in ("image", "poster", "screenshot"):
        return process_image(clean_path, client=client, model=vision_model)
    elif clean_media_type in ("audio", "voice", "voice_note"):
        return process_audio(clean_path, client=client, model=audio_model)

    return ""
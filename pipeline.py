"""
pipeline.py

Orchestrates data loading, media resolution, heuristic rules, and final routing
decision via llm_router.
"""

from __future__ import annotations

import os
import pandas as pd

from llm_router import build_user_prompt, call_router
from media import extract_media_text, safe_str


def resolve_media_text(ds, msg, client, vision_model, audio_model):
    """Safely retrieves media context or message text from incoming message row."""
    # 1. Safe extraction of string fields
    media_type = safe_str(msg.get("media_type") if hasattr(msg, "get") else msg["media_type"])
    message_text = safe_str(msg.get("message_text") if hasattr(msg, "get") else msg["message_text"])
    msg_id = safe_str(msg.get("message_id") if hasattr(msg, "get") else msg["message_id"])

    is_media = False
    media_kind = None
    text_for_analysis = message_text

    # 2. Check if this is an image or audio message requiring lookup
    if media_type in ("image", "poster", "screenshot", "audio", "voice", "voice_note"):
        is_media = True
        media_kind = media_type
        
        # Locate file path from datasets if present
        media_file_path = ""
        if isinstance(ds, dict):
            if media_type in ("image", "poster", "screenshot") and "images" in ds:
                images_df = ds["images"]
                match = images_df[images_df["message_id"] == msg_id]
                if not match.empty:
                    media_file_path = safe_str(match.iloc[0].get("file_path"))
            elif media_type in ("audio", "voice", "voice_note") and "voice_notes" in ds:
                audio_df = ds["voice_notes"]
                match = audio_df[audio_df["message_id"] == msg_id]
                if not match.empty:
                    media_file_path = safe_str(match.iloc[0].get("file_path"))

        # Extract text from media file
        extracted = extract_media_text(
            media_type,
            media_file_path,
            client=client,
            vision_model=vision_model,
            audio_model=audio_model,
        )
        if extracted:
            text_for_analysis = extracted

    return text_for_analysis, is_media, media_kind


def process_message(ds, msg, client, text_model: str, vision_model: str, audio_model: str) -> dict:
    """Processes a single message row and returns the decision dictionary."""
    # 1. Resolve media content safely
    text_for_analysis, is_media, media_kind = resolve_media_text(
        ds, msg, client, vision_model, audio_model
    )

    # 2. Extract metadata safely
    conversation_type = safe_str(msg.get("conversation_type")) or "direct"
    forwarded_count = safe_str(msg.get("forwarded_count")) or "0"

    # Context blocks (defaults if optional context builders are omitted)
    user_block = safe_str(msg.get("user_block")) or "User Profile: Standard activity."
    sender_block = safe_str(msg.get("sender_block")) or "Sender Info: Standard contacts."
    quiet_hours_note = safe_str(msg.get("quiet_hours_note")) or "Quiet Hours: Active mode."
    evidence_block = safe_str(msg.get("evidence_block")) or "Evidence Candidates: none"
    daily_load_note = safe_str(msg.get("daily_load_note")) or "Daily Notification Load: Normal"

    # 3. Build Prompt
    user_prompt = build_user_prompt(
        message_text_or_media_text=text_for_analysis,
        is_media=is_media,
        media_kind=media_kind,
        conversation_type=conversation_type,
        forwarded_count=forwarded_count,
        user_block=user_block,
        sender_block=sender_block,
        quiet_hours_note=quiet_hours_note,
        evidence_block=evidence_block,
        daily_load_note=daily_load_note,
    )

    # 4. Call LLM Router
    decision = call_router(client, text_model, user_prompt)
    return decision
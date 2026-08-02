"""
llm_router.py

The final decision step, using Groq's chat completions API (OpenAI-compatible).
Builds a single structured prompt containing all gathered context and asks the
model to return one strict JSON object matching the required output schema.
"""

from __future__ import annotations

import json
import re
import time

ALLOWED_ACTIONS = {"notify", "digest", "mute"}
ALLOWED_TYPES = {
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown",
}

SYSTEM_PROMPT = """You are the decision engine of a WhatsApp message notification router. \
For each message you are given full context about the receiving user, the sender/group/business, \
the user's historical behavior, and retrieved similar past messages with how the user reacted to them.

Decide one of three actions:
- notify: important enough to interrupt the user right now
- digest: safe and useful but not urgent, can wait and be shown later
- mute: repetitive, unwanted, low-value, suspicious, scam-like, or unsafe for this user

Also assign the best-fit message_type from exactly this list: \
personal, urgent, event, payment, business_update, promotion, greeting, forward, spam, scam, unknown.

Rules of judgement:
- Personalize using the user's actual behavior and relationship with the sender/business, not generic assumptions.
- A muted group or ignored sender can still contain something urgent (e.g. a direct @mention, a genuine emergency) that should notify.
- Clear scam or safety risk must be muted regardless of how engaged the user usually is.
- Forwarded messages with a high forwarded_count and generic/alarming content are more likely spam/forward/scam than personal.
- Use only the evidence_message_ids that were given to you as candidates. If none are genuinely relevant, use "none".
- confidence is a calibrated number from 0 to 1 reflecting how sure you are given the evidence.
- reason must be one short, specific sentence (not generic) referencing the actual signal that drove the decision.

Respond with ONLY a single JSON object, no markdown fences, no extra text, in exactly this shape:
{"action": "...", "message_type": "...", "reason": "...", "confidence": 0.0, "evidence_message_ids": "id1;id2" or "none"}
"""


def build_user_prompt(
    message_text_or_media_text: str,
    is_media: bool,
    media_kind: str | None,
    conversation_type: str,
    forwarded_count: str,
    user_block: str,
    sender_block: str,
    quiet_hours_note: str,
    evidence_block: str,
    daily_load_note: str,
) -> str:
    media_note = ""
    if is_media:
        media_note = f"\nThis message's content was extracted from a {media_kind}: \"{message_text_or_media_text}\""
        content_line = "(no direct text; see extracted content above)"
    else:
        content_line = message_text_or_media_text or "(empty message)"

    return f"""Incoming message to route:
conversation_type: {conversation_type}
forwarded_count: {forwarded_count}
message_text: {content_line}{media_note}

{user_block}

{sender_block}

{quiet_hours_note}

{daily_load_note}

{evidence_block}

Return the JSON decision now."""


def parse_llm_json(raw_text: str) -> dict:
    text = raw_text.strip()
    
    # 1. Remove reasoning / thinking tags if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    
    # 2. Strip code block backticks
    if "```" in text:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            text = match.group(1)

    # 3. Safely locate first '{' and last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        text = text[start : end + 1]

    return json.loads(text)


def validate_and_clean(decision: dict) -> dict:
    action = str(decision.get("action", "")).strip().lower()
    message_type = str(decision.get("message_type", "")).strip().lower()
    reason = str(decision.get("reason", "")).strip()
    
    try:
        confidence = float(decision.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    evidence = decision.get("evidence_message_ids", "none")
    if isinstance(evidence, list):
        evidence = ";".join(evidence) if evidence else "none"
    evidence = str(evidence).strip() or "none"

    if action not in ALLOWED_ACTIONS:
        action = "digest"
    if message_type not in ALLOWED_TYPES:
        message_type = "unknown"
    if not reason:
        reason = "No specific reason returned by the model; defaulted to a low-confidence digest."
        confidence = min(confidence, 0.4)

    return {
        "action": action,
        "message_type": message_type,
        "reason": reason,
        "confidence": round(confidence, 2),
        "evidence_message_ids": evidence,
    }


def _with_retry(fn, max_retries: int = 4, base_delay: float = 2.0):
    """Retry wrapper for Groq rate limits (429s)."""
    last_err = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e).lower()
            if "429" in msg or "rate" in msg or "limit" in msg:
                time.sleep(base_delay * (attempt + 1))
                continue
            raise
    raise last_err


def call_router(client, model: str, user_prompt: str) -> dict:
    if client is None:
        return validate_and_clean({
            "action": "digest",
            "message_type": "unknown",
            "reason": "No GROQ_API_KEY configured; unable to call the LLM decision step.",
            "confidence": 0.0,
            "evidence_message_ids": "none",
        })

    def _call():
        return client.chat.completions.create(
            model=model,
            max_tokens=400,
            temperature=0.0,  # Deterministic JSON outputs
            response_format={"type": "json_object"},  # Force Groq JSON mode
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

    try:
        resp = _with_retry(_call)
        raw = resp.choices[0].message.content or ""
        decision = parse_llm_json(raw)
    except Exception as e:
        # Fallback if parsing fails or an unhandled exception occurs
        decision = {
            "action": "digest",
            "message_type": "unknown",
            "reason": f"LLM call/parse failed: {e}",
            "confidence": 0.0,
            "evidence_message_ids": "none",
        }
        
    return validate_and_clean(decision)
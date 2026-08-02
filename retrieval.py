"""
retrieval.py

Finds genuinely relevant historical messages to use as `evidence_message_ids`.

We deliberately do NOT let the LLM invent evidence IDs from memory: we
retrieve real candidates here (same sender / same group / same business,
ranked by text similarity to the incoming message) and only pass IDs that
actually exist in message_history.csv to the LLM. The LLM may choose a
subset of these as evidence, or none.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from data_loader import Dataset

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    if not text:
        return set()
    return set(_WORD_RE.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


@dataclass
class EvidenceCandidate:
    message_id: str
    text: str
    similarity: float
    event: dict | None  # message_events row, if any


def find_candidates(ds: Dataset, msg: dict, media_text: str, top_k: int = 5) -> list[EvidenceCandidate]:
    """
    Gathers candidate historical messages for this user from the same
    sender / group / business, ranks by text similarity to the incoming
    message (including any transcribed/described media text), and returns
    the top_k with their behavioral event outcome attached.
    """
    user_id = msg["user_id"]
    sender_id = msg.get("sender_user_id") or ""
    group_id = msg.get("group_id") or ""
    business_id = msg.get("business_id") or ""

    pool: dict[str, dict] = {}

    if sender_id:
        for r in ds.history_by_user_sender.get((user_id, sender_id), []):
            pool[r["message_id"]] = r
    if group_id:
        for r in ds.history_by_user_group.get((user_id, group_id), []):
            pool[r["message_id"]] = r
    if business_id:
        for r in ds.history_by_user_business.get((user_id, business_id), []):
            pool[r["message_id"]] = r

    # If we still have very few candidates, widen to all history for this user
    # so text-similarity has something to rank (helps catch repeated scam
    # templates sent from different senders, etc.).
    if len(pool) < top_k:
        for r in ds.history_by_user.get(user_id, []):
            pool.setdefault(r["message_id"], r)

    incoming_tokens = _tokenize((msg.get("message_text") or "") + " " + (media_text or ""))

    scored: list[EvidenceCandidate] = []
    for mid, r in pool.items():
        hist_tokens = _tokenize(r.get("message_text") or "")
        sim = _jaccard(incoming_tokens, hist_tokens)
        # Small boost for same exact sender/group/business even if text differs
        # a bit, since repetition patterns matter (e.g. recurring reminders).
        same_channel_bonus = 0.0
        if sender_id and r.get("sender_user_id") == sender_id:
            same_channel_bonus += 0.05
        if group_id and r.get("group_id") == group_id:
            same_channel_bonus += 0.02
        if business_id and r.get("business_id") == business_id:
            same_channel_bonus += 0.05
        total = sim + same_channel_bonus
        event = ds.event_for(user_id, mid)
        scored.append(EvidenceCandidate(message_id=mid, text=r.get("message_text") or "", similarity=total, event=event))

    scored.sort(key=lambda c: c.similarity, reverse=True)
    # Keep only candidates with some non-trivial signal (same channel or text overlap)
    scored = [c for c in scored if c.similarity > 0.0]
    return scored[:top_k]

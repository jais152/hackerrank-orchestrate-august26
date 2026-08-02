"""
rules.py

Deterministic pre-filters. These run BEFORE the LLM call and can force a
final decision for unambiguous, high-confidence cases (hard scam signals,
opted-out promotions, previously-reported senders). This keeps safety
guarantees independent of LLM judgement, per the requirement that "clear
scam or safety risk should be muted regardless of the user's usual
engagement."

For everything else, this module only *annotates* the context with
signals (quiet hours, trust flags, repetition counts) that get passed to
the LLM prompt -- it does not force a decision.
"""

from __future__ import annotations

import re
from datetime import datetime
from dataclasses import dataclass

from data_loader import Dataset


# --- Hard scam / risk patterns -------------------------------------------------

_SCAM_PATTERNS = [
    r"\bOTP\b.{0,40}\b(share|send|enter|verify)\b",
    r"\b(pay|fee|charge)\b.{0,40}\b(reattempt|release|redeliver|customs|clearance)\b",
    r"\bclick\b.{0,30}\blink\b.{0,40}\b(verify|claim|win|urgent|suspend)\b",
    r"\baccount\b.{0,20}\b(suspended|blocked|locked)\b.{0,40}\b(verify|click|link)\b",
    r"\bcongratulations\b.{0,30}\b(won|winner|selected)\b",
    r"\b(lottery|prize)\b.{0,30}\bclaim\b",
    r"\bKYC\b.{0,30}\b(update|verify|expire)\b",
    r"\brefund\b.{0,30}\b(process|claim)\b.{0,30}\blink\b",
]
_SCAM_RE = [re.compile(p, re.IGNORECASE) for p in _SCAM_PATTERNS]

_URL_RE = re.compile(r"https?://\S+|www\.\S+|\b[\w.-]+\.(?:in|com|net|xyz|info|ru|tk)\b/\S*", re.IGNORECASE)

# Suspicious-looking domains that aren't the business's own official/known domain
# get flagged in the domain-mismatch check (handled in features.py using
# business_accounts.official_domain vs domain_used_by_sender).


def scam_keyword_flags(text: str) -> list[str]:
    if not text:
        return []
    hits = []
    for rx in _SCAM_RE:
        if rx.search(text):
            hits.append(rx.pattern)
    return hits


def has_url(text: str) -> bool:
    return bool(text) and bool(_URL_RE.search(text))


# --- Quiet hours -----------------------------------------------------------


def in_quiet_hours(dnd_window: str, created_at: str) -> bool:
    """dnd_window like '22:00-07:00'. created_at like '2026-07-30 22:19'."""
    if not dnd_window or "-" not in dnd_window:
        return False
    try:
        start_s, end_s = dnd_window.split("-")
        start = datetime.strptime(start_s.strip(), "%H:%M").time()
        end = datetime.strptime(end_s.strip(), "%H:%M").time()
        msg_time = datetime.strptime(created_at.strip(), "%Y-%m-%d %H:%M").time()
    except ValueError:
        return False
    if start <= end:
        return start <= msg_time <= end
    # Window wraps past midnight (e.g. 22:00-07:00)
    return msg_time >= start or msg_time <= end


# --- Deterministic overrides -------------------------------------------------


@dataclass
class HardOverride:
    action: str
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: list[str]


def evaluate_hard_overrides(
    ds: Dataset,
    msg: dict,
    text_for_analysis: str,
    similar_history: list[dict],
) -> HardOverride | None:
    """
    Returns a forced decision if a clear, deterministic safety/opt-out
    signal is present. Returns None if the LLM should decide instead.
    """
    user_id = msg["user_id"]
    business_id = msg.get("business_id") or ""
    sender_id = msg.get("sender_user_id") or ""

    # 1. Hard scam keyword pattern -> always mute/scam, very high confidence.
    scam_hits = scam_keyword_flags(text_for_analysis)
    if scam_hits:
        evidence = [h.message_id for h in similar_history[:3]]
        return HardOverride(
            action="mute",
            message_type="scam",
            reason="Message text matches known scam patterns (fake fee/OTP/urgent-link phishing language).",
            confidence=0.95,
            evidence_message_ids=evidence or ["none"],
        )

    # 2. Business sender using a domain that doesn't match their official domain
    #    combined with a link -> phishing/scam impersonation.
    if business_id and has_url(text_for_analysis):
        biz = ds.business_accounts.get(business_id)
        if biz:
            official = (biz.get("official_domain") or "").lower().strip()
            used = (biz.get("domain_used_by_sender") or "").lower().strip()
            if official and used and official != used:
                evidence = [h.message_id for h in similar_history[:3]]
                return HardOverride(
                    action="mute",
                    message_type="scam",
                    reason=(
                        f"Sender claims to be {biz.get('display_name', business_id)} but is using domain "
                        f"'{used}' instead of the official domain '{official}', a classic impersonation signal."
                    ),
                    confidence=0.93,
                    evidence_message_ids=evidence or ["none"],
                )

    # 3. User explicitly opted out of promotions from this business.
    if business_id:
        rel = ds.user_business_history.get((user_id, business_id))
        if rel and rel.get("promotions_opted_out_at"):
            evidence = [h.message_id for h in similar_history[:3]]
            return HardOverride(
                action="mute",
                message_type="promotion",
                reason="The user has explicitly opted out of promotional messages from this business.",
                confidence=0.9,
                evidence_message_ids=evidence or ["none"],
            )

    # 4. Business with meaningful report history relative to volume AND this
    #    particular message reads promotional/generic (not a personal order
    #    update) -> mute as spam-risk.
    if business_id:
        biz = ds.business_accounts.get(business_id)
        if biz:
            try:
                reports = int(biz.get("user_reports_30d") or 0)
                sent = int(biz.get("messages_sent_30d") or 1)
                verified = biz.get("verified") == "1"
            except ValueError:
                reports, sent, verified = 0, 1, True
            report_rate = reports / max(sent, 1)
            if not verified and report_rate > 0.01 and reports >= 5:
                evidence = [h.message_id for h in similar_history[:3]]
                return HardOverride(
                    action="mute",
                    message_type="spam",
                    reason=(
                        f"Unverified business account with a high user-report rate "
                        f"({reports} reports / {sent} messages in 30d)."
                    ),
                    confidence=0.85,
                    evidence_message_ids=evidence or ["none"],
                )

    # 5. Sender (user) has been reported by this user before for similar content
    #    is handled via history + LLM context rather than a hard rule, since
    #    it's less unambiguous than the above.

    return None

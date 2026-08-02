"""
context.py

Assembles a compact, structured text block describing everything relevant
to one incoming message: the user's notification behavior, the sender's
trust signals (group role / business verification & relationship), quiet
hours, and retrieved historical evidence with how the user reacted to it
last time. This is what gets handed to the LLM so its judgement is
grounded in real data rather than guesswork.
"""

from __future__ import annotations

from data_loader import Dataset
from retrieval import EvidenceCandidate
from rules import in_quiet_hours


def _fmt_bool(v: str | None) -> str:
    return "yes" if v in ("1", "true", "True") else "no"


def build_user_block(ds: Dataset, user_id: str) -> str:
    u = ds.users.get(user_id, {})
    dnd = u.get("do_not_disturb_window", "unknown")
    return (
        f"User {user_id} notification behavior (last 30d): "
        f"opened={u.get('messages_opened_30d', '?')}, replied={u.get('messages_replied_30d', '?')}, "
        f"dismissed={u.get('notifications_dismissed_30d', '?')}, reported={u.get('messages_reported_30d', '?')}. "
        f"Do-not-disturb window: {dnd}."
    )


def build_sender_block(ds: Dataset, msg: dict) -> str:
    conv_type = msg.get("conversation_type")
    user_id = msg["user_id"]
    parts = []

    if conv_type == "group":
        gid = msg.get("group_id") or ""
        g = ds.groups.get(gid, {})
        member = ds.group_members.get((gid, user_id), {})
        parts.append(
            f"Group '{g.get('group_name', gid)}' (type={g.get('group_type', '?')}, "
            f"members={g.get('member_count', '?')}, admins={g.get('admin_count', '?')}, "
            f"messages_30d={g.get('messages_30d', '?')})."
        )
        parts.append(
            f"This user's membership: role={member.get('role', '?')}, "
            f"muted_by_user={_fmt_bool(member.get('group_muted_by_user'))}, "
            f"reads_30d={member.get('messages_read_30d', '?')}, "
            f"replies_30d={member.get('replies_sent_30d', '?')}, "
            f"dismissed_30d={member.get('notifications_dismissed_30d', '?')}."
        )
        sender_id = msg.get("sender_user_id") or ""
        sender_member = ds.group_members.get((gid, sender_id), {}) if sender_id else {}
        if sender_member:
            parts.append(f"Sender's role in this group: {sender_member.get('role', '?')}.")

    elif conv_type == "business":
        bid = msg.get("business_id") or ""
        b = ds.business_accounts.get(bid, {})
        parts.append(
            f"Business '{b.get('display_name', bid)}' (brand={b.get('brand_name', '?')}, "
            f"category={b.get('category', '?')}, verified={_fmt_bool(b.get('verified'))}, "
            f"official_domain={b.get('official_domain', '?')}, "
            f"domain_used_by_sender={b.get('domain_used_by_sender', '?')}, "
            f"account_age_days={b.get('account_age_days', '?')}, "
            f"user_reports_30d={b.get('user_reports_30d', '?')} / "
            f"messages_sent_30d={b.get('messages_sent_30d', '?')})."
        )
        rel = ds.user_business_history.get((user_id, bid), {})
        if rel:
            parts.append(
                f"This user's relationship with the business: known_via={rel.get('why_user_knows_account', '?')}, "
                f"allows_promotions={_fmt_bool(rel.get('allows_promotions'))}, "
                f"opted_out_at={rel.get('promotions_opted_out_at') or 'never'}, "
                f"activity_180d={rel.get('activity_count_180d', '?')}, "
                f"opened_30d={rel.get('messages_opened_30d', '?')}, "
                f"dismissed_30d={rel.get('messages_dismissed_30d', '?')}, "
                f"replied_30d={rel.get('messages_replied_30d', '?')}."
            )
        else:
            parts.append("This user has no recorded prior relationship with this business.")

    elif conv_type == "personal":
        parts.append(f"Direct personal message from sender_user_id={msg.get('sender_user_id', '?')}.")

    return " ".join(parts)


def build_quiet_hours_note(ds: Dataset, msg: dict) -> str:
    u = ds.users.get(msg["user_id"], {})
    dnd = u.get("do_not_disturb_window", "")
    quiet = in_quiet_hours(dnd, msg.get("created_at", ""))
    return f"Message was sent at {msg.get('created_at')}, which is {'INSIDE' if quiet else 'outside'} the user's do-not-disturb window ({dnd})."


def build_evidence_block(candidates: list[EvidenceCandidate]) -> str:
    if not candidates:
        return "No relevant historical messages found for this user/sender/group/business."
    lines = ["Candidate historical messages (use only these IDs if you cite evidence):"]
    for c in candidates:
        ev = c.event or {}
        outcome_bits = []
        if ev.get("message_opened") == "1":
            outcome_bits.append("opened")
        if ev.get("message_replied") == "1":
            outcome_bits.append("replied")
        if ev.get("notification_dismissed") == "1":
            outcome_bits.append("dismissed")
        if ev.get("muted_after_message") == "1":
            outcome_bits.append("user muted after this")
        if ev.get("message_reported") == "1":
            outcome_bits.append("reported")
        outcome = ", ".join(outcome_bits) if outcome_bits else "no recorded reaction"
        text_preview = (c.text or "").replace("\n", " ")[:140]
        lines.append(f"- {c.message_id} (similarity={c.similarity:.2f}, outcome={outcome}): \"{text_preview}\"")
    return "\n".join(lines)


def build_daily_load_note(ds: Dataset, user_id: str) -> str:
    rows = ds.daily_summary_by_user.get(user_id, [])
    if not rows:
        return ""
    recent = rows[-3:]
    parts = [f"{r['date']}: sent={r.get('notifications_sent', '?')}, dismissed={r.get('notifications_dismissed', '?')}" for r in recent]
    return "Recent daily notification load: " + "; ".join(parts) + "."

"""
data_loader.py

Loads every dataset/*.csv file and builds fast lookup indices so that,
for any incoming message row, we can pull all relevant context in O(1)
instead of re-scanning large CSVs per message.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@dataclass
class Dataset:
    dataset_dir: str

    users: dict[str, dict] = field(default_factory=dict)
    groups: dict[str, dict] = field(default_factory=dict)
    # (group_id, user_id) -> membership row
    group_members: dict[tuple[str, str], dict] = field(default_factory=dict)
    business_accounts: dict[str, dict] = field(default_factory=dict)
    # (user_id, business_id) -> relationship row
    user_business_history: dict[tuple[str, str], dict] = field(default_factory=dict)

    # message_id -> row
    message_history: dict[str, dict] = field(default_factory=dict)
    # (user_id, sender_user_id) -> list[message rows], sorted by created_at
    history_by_user_sender: dict[tuple[str, str], list[dict]] = field(default_factory=lambda: defaultdict(list))
    # (user_id, group_id) -> list[message rows]
    history_by_user_group: dict[tuple[str, str], list[dict]] = field(default_factory=lambda: defaultdict(list))
    # (user_id, business_id) -> list[message rows]
    history_by_user_business: dict[tuple[str, str], list[dict]] = field(default_factory=lambda: defaultdict(list))
    # user_id -> list[message rows] (all history for that user, any conversation type)
    history_by_user: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))

    # (user_id, message_id) -> event row
    message_events: dict[tuple[str, str], dict] = field(default_factory=dict)

    images: dict[str, dict] = field(default_factory=dict)
    voice_notes: dict[str, dict] = field(default_factory=dict)

    # user_id -> list[daily summary rows]
    daily_summary_by_user: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))

    incoming_messages: list[dict] = field(default_factory=list)

    def event_for(self, user_id: str, message_id: str) -> dict | None:
        return self.message_events.get((user_id, message_id))

    def media_path(self, media_type: str, media_id: str) -> str | None:
        if not media_id:
            return None
        row = None
        if media_type == "image":
            row = self.images.get(media_id)
        elif media_type == "voice":
            row = self.voice_notes.get(media_id)
        if not row:
            return None
        rel_path = row.get("file_path")
        if not rel_path:
            return None
        return os.path.join(self.dataset_dir, rel_path)


def load_dataset(dataset_dir: str) -> Dataset:
    ds = Dataset(dataset_dir=dataset_dir)

    def p(name: str) -> str:
        return os.path.join(dataset_dir, name)

    ds.users = {r["user_id"]: r for r in _read_csv(p("users.csv"))}
    ds.groups = {r["group_id"]: r for r in _read_csv(p("groups.csv"))}

    for r in _read_csv(p("group_members.csv")):
        ds.group_members[(r["group_id"], r["user_id"])] = r

    ds.business_accounts = {r["business_id"]: r for r in _read_csv(p("business_accounts.csv"))}

    for r in _read_csv(p("user_business_history.csv")):
        ds.user_business_history[(r["user_id"], r["business_id"])] = r

    hist_rows = _read_csv(p("message_history.csv"))
    hist_rows.sort(key=lambda r: r.get("created_at", ""))
    for r in hist_rows:
        ds.message_history[r["message_id"]] = r
        uid = r["user_id"]
        ds.history_by_user[uid].append(r)
        sender = r.get("sender_user_id") or ""
        if sender:
            ds.history_by_user_sender[(uid, sender)].append(r)
        gid = r.get("group_id") or ""
        if gid:
            ds.history_by_user_group[(uid, gid)].append(r)
        bid = r.get("business_id") or ""
        if bid:
            ds.history_by_user_business[(uid, bid)].append(r)

    for r in _read_csv(p("message_events.csv")):
        ds.message_events[(r["user_id"], r["message_id"])] = r

    ds.images = {r["image_id"]: r for r in _read_csv(p("images.csv"))}
    ds.voice_notes = {r["voice_note_id"]: r for r in _read_csv(p("voice_notes.csv"))}

    for r in _read_csv(p("daily_notification_summary.csv")):
        ds.daily_summary_by_user[r["user_id"]].append(r)

    ds.incoming_messages = _read_csv(p("messages.csv"))

    return ds

# Add at the bottom of data_loader.py
load_all_datasets = load_dataset
"""Concurrent usage accounting with per-writer journals and a compatible shared log."""

import contextlib
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path


@contextlib.contextmanager
def _process_lock(path):
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class UsageLedger:
    def __init__(self, root):
        self.directory = Path(root) / "runs"
        self.writer_id = uuid.uuid4().hex
        self.process_id = os.getpid()
        self.thread_lock = threading.Lock()

    def record(self, record):
        if self.process_id != os.getpid():
            raise RuntimeError("Create a separate usage writer after forking a process")
        event = {**record, "time": time.time(), "event_id": uuid.uuid4().hex,
                 "writer_id": self.writer_id, "process_id": self.process_id}
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with self.thread_lock:
            journals = self.directory / "api-usage-events"
            journals.mkdir(parents=True, exist_ok=True)
            journal = journals / f"{self.process_id}-{self.writer_id}.jsonl"
            # This file has exactly one process writer; old frozen code cannot race it.
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(line)
            try:
                with _process_lock(self.directory / ".api-usage.lock"):
                    with (self.directory / "api-usage.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(line)
            except OSError as error:
                # A usable provider response remains usable if the compatibility log is busy.
                # Its complete usage event was already persisted in the writer's journal.
                with journal.with_suffix(".append-errors.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"event_id": event["event_id"], "error": type(error).__name__}) + "\n")
        return event["event_id"]


def read_usage_ledger(root, *, start_line=0, since=None, until=None):
    """Keep legacy line offsets and merge exact journal events without double counting."""
    if start_line and since is None:
        raise ValueError("A legacy line offset needs a timestamp boundary for journal records")
    directory = Path(root) / "runs"
    records, event_indices, damaged, conflicts = [], {}, [], []
    global_ids, journal_ids = set(), set()
    legacy_lines = 0

    def read(path, is_journal):
        nonlocal legacy_lines
        if not path.exists():
            return
        lines = path.read_bytes().splitlines()
        if not is_journal:
            legacy_lines = len(lines)
        for number, raw in enumerate(lines, 1):
            if not is_journal and number <= start_line:
                continue
            try:
                row = json.loads(raw)
                if not isinstance(row, dict) or not isinstance(row.get("time"), (int, float)) or "kind" not in row:
                    raise ValueError("Incomplete usage record")
            except (ValueError, UnicodeError):
                damaged.append({"file": str(path.relative_to(directory)), "line": number,
                                "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
                continue
            if (since is not None and row["time"] < since) or (until is not None and row["time"] > until):
                continue
            identifier = row.get("event_id")
            if is_journal and not identifier:
                raise ValueError("Journal events require stable event IDs")
            if identifier:
                (journal_ids if is_journal else global_ids).add(identifier)
                if identifier in event_indices:
                    index = event_indices[identifier]
                    if records[index] != row:
                        conflicts.append({"event_id": identifier, "file": str(path.relative_to(directory)),
                                          "line": number})
                        if is_journal:
                            records[index] = row
                    continue
                event_indices[identifier] = len(records)
            records.append(row)

    read(directory / "api-usage.jsonl", False)
    for path in sorted((directory / "api-usage-events").glob("*.jsonl")):
        if not path.name.endswith(".append-errors.jsonl"):
            read(path, True)
    return records, {
        "legacy_physical_lines": legacy_lines, "legacy_start_line": start_line,
        "since": since, "until": until, "records": len(records), "damaged_records": damaged,
        "event_conflicts": conflicts, "journal_events_missing_from_shared_log": len(journal_ids - global_ids),
        "boundary": "Only complete records count. Journal/shared copies deduplicate by event ID. "
                    "Damaged pre-journal records cannot be reconstructed from fragments; totals may undercount. "
                    "Provider-reported tokens are not a billing statement or a complete transport-attempt count.",
    }

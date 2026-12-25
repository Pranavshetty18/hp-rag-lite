"""SHA-256 hash-chained audit log.

Each entry stores the hash of the previous entry, so editing or deleting
any earlier entry breaks every hash after it -- tampering is detectable
with `verify()`. This mirrors the audit-log idea in the capstone HP-RAG,
without claiming to be a production WORM store.
"""

import hashlib
import json
import threading
from datetime import datetime, timezone

GENESIS_HASH = "0" * 64


def _entry_hash(prev_hash: str, payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}:{canonical}".encode()).hexdigest()


class AuditLog:
    def __init__(self) -> None:
        self.entries: list[dict] = []
        self._lock = threading.Lock()

    def append(self, event: str, details: dict) -> dict:
        with self._lock:
            prev_hash = self.entries[-1]["hash"] if self.entries else GENESIS_HASH
            payload = {
                "index": len(self.entries),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "details": details,
                "prev_hash": prev_hash,
            }
            entry = {**payload, "hash": _entry_hash(prev_hash, payload)}
            self.entries.append(entry)
            return entry

    def verify(self) -> bool:
        """Recompute the whole chain; False if any entry was altered."""
        prev_hash = GENESIS_HASH
        for expected_index, entry in enumerate(self.entries):
            payload = {k: entry[k] for k in ("index", "timestamp", "event", "details", "prev_hash")}
            if entry["index"] != expected_index or entry["prev_hash"] != prev_hash:
                return False
            if _entry_hash(prev_hash, payload) != entry["hash"]:
                return False
            prev_hash = entry["hash"]
        return True

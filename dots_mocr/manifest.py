"""Append-only, per-page manifest for a PDF parsing run.

The manifest is the durable record of a run: one JSON object per line, written
and fsynced as soon as each page finishes.  It is intentionally append-only so
that a crashed or interrupted run leaves a readable prefix, and so that a later
run of the same document does not destroy the previous run's record.

Layout:

    {"type":"run",     "v":1, "run_id":..., "started_at":..., ...}
    {"type":"page",    "v":1, "run_id":..., "page_no":0, "status":"ok", ...}
    {"type":"page",    "v":1, "run_id":..., "page_no":1, "status":"error", ...}
    ...
    {"type":"run_end", "v":1, "run_id":..., "status":"complete", ...}

A run without a matching "run_end" did not finish.  A future resume pass can
read the last run header and the page records that follow it; nothing in this
module assumes that a manifest contains only one run.
"""

import json
import os
import threading
import uuid
from datetime import datetime, timezone


SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ManifestWriter:
    """Append run/page records to a JSONL manifest, flushing after every line."""

    def __init__(self, path: str, run_meta: dict):
        self.path = path
        self.run_id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._closed = False
        self._counts = {"ok": 0, "degraded": 0, "error": 0}
        self._error_pages = []
        self._fh = open(path, "a", encoding="utf-8")
        record = dict(run_meta)
        record.update({
            "type": "run",
            "v": SCHEMA_VERSION,
            "run_id": self.run_id,
            "started_at": _utc_now(),
        })
        self._write(record)

    def _write(self, record: dict) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def page(self, record: dict) -> None:
        """Append one per-page record.  The caller owns its schema."""
        with self._lock:
            if self._closed:
                raise RuntimeError("manifest is already closed")
            rec = dict(record)
            rec.update({"type": "page", "v": SCHEMA_VERSION, "run_id": self.run_id})
            status = rec.get("status", "error")
            self._counts[status] = self._counts.get(status, 0) + 1
            if status == "error" and "page_no" in rec:
                self._error_pages.append(rec["page_no"])
            self._write(rec)

    def close(self, status: str = "complete", error: dict | None = None) -> None:
        """Write the run_end record (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            rec = {
                "type": "run_end",
                "v": SCHEMA_VERSION,
                "run_id": self.run_id,
                "finished_at": _utc_now(),
                "status": status,
                "pages_total": sum(self._counts.values()),
                "pages_ok": self._counts.get("ok", 0),
                "pages_degraded": self._counts.get("degraded", 0),
                "pages_error": self._counts.get("error", 0),
                "error_pages": sorted(self._error_pages),
            }
            if error:
                rec["error"] = error
            self._write(rec)
            self._fh.close()

def load_latest_run(doc_dir: str):
    """Return (run, pages, complete, manifest_path) for the last run in doc_dir."""
    manifest_path = os.path.join(doc_dir, "manifest.jsonl")
    if not os.path.isfile(manifest_path):
        raise SystemExit(f"{manifest_path}: not found")

    records = []
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{manifest_path}:{line_no}: malformed record: {exc}")

    run_positions = [i for i, rec in enumerate(records) if rec.get("type") == "run"]
    if not run_positions:
        raise SystemExit(f"{manifest_path}: no run header found")

    run = records[run_positions[-1]]
    pages = {}
    complete = False
    for rec in records[run_positions[-1] + 1:]:
        if rec.get("type") == "run":
            break
        if rec.get("type") == "page" and "page_no" in rec:
            pages[rec["page_no"]] = rec
        elif rec.get("type") == "run_end" and rec.get("run_id") == run.get("run_id"):
            complete = True

    return run, [pages[k] for k in sorted(pages)], complete, manifest_path

"""Durable job queue on SQLite (WAL), shared by the API and separate worker processes.

* ``enqueue`` is idempotent: the same ``idempotency_key`` returns the existing job.
* Workers claim jobs atomically (``BEGIN IMMEDIATE`` + conditional UPDATE), per pool
  (``cpu`` for classical work, ``quantum`` for hardware / long gate-model jobs), and
  record a heartbeat; jobs of a dead worker are re-queued after ``stale_after_s``.
* Every state change is a row update; nothing lives only in memory, so an API restart
  loses no job.

Redis + Celery (proposal section 13.1) is the scale-out option; this store keeps the
same semantics with no extra service, which is what the staging stack and the
Windows set-up need.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    idem_key TEXT UNIQUE,
    kind TEXT NOT NULL,
    pool TEXT NOT NULL,
    status TEXT NOT NULL,
    payload TEXT NOT NULL,
    result TEXT,
    error TEXT,
    created REAL NOT NULL,
    started REAL,
    finished REAL,
    heartbeat REAL,
    worker TEXT,
    attempts INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs (status, pool, created);
"""
TERMINAL = ("done", "failed", "rejected")


@dataclass
class Job:
    id: str
    kind: str
    pool: str
    status: str
    payload: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    created: float
    started: float | None
    finished: float | None
    worker: str | None
    attempts: int

    def public(self) -> dict[str, Any]:
        out: dict[str, Any] = {"job_id": self.id, "kind": self.kind, "status": self.status, "pool": self.pool,
                               "created": self.created, "started": self.started, "finished": self.finished}
        if self.result is not None:
            out["result"] = self.result
        if self.error:
            out["error"] = self.error
        return out


class JobStore:
    def __init__(self, path: str | Path, stale_after_s: float = 600.0) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.stale_after_s = stale_after_s
        self._local = threading.local()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _connection(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.row_factory = sqlite3.Row
            self._local.con = con
        return con

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        yield self._connection()

    @staticmethod
    def _row(r: sqlite3.Row) -> Job:
        return Job(r["id"], r["kind"], r["pool"], r["status"], json.loads(r["payload"]),
                   json.loads(r["result"]) if r["result"] else None, r["error"], r["created"], r["started"],
                   r["finished"], r["worker"], r["attempts"])

    # ------------------------------------------------------------------ API side
    def enqueue(self, kind: str, payload: dict[str, Any], pool: str = "cpu",
                idempotency_key: str | None = None, status: str = "queued") -> tuple[Job, bool]:
        """Returns (job, created). An existing job with the same idempotency key is returned unchanged."""
        con = self._connection()
        if idempotency_key:
            r = con.execute("SELECT * FROM jobs WHERE idem_key = ?", (idempotency_key,)).fetchone()
            if r is not None:
                return self._row(r), False
        jid = "j_" + uuid.uuid4().hex[:12]
        try:
            con.execute("INSERT INTO jobs (id, idem_key, kind, pool, status, payload, created) VALUES (?,?,?,?,?,?,?)",
                        (jid, idempotency_key, kind, pool, status, json.dumps(payload), time.time()))
        except sqlite3.IntegrityError:  # concurrent duplicate idempotency key
            r = con.execute("SELECT * FROM jobs WHERE idem_key = ?", (idempotency_key,)).fetchone()
            return self._row(r), False
        job = self.get(jid)
        assert job is not None
        return job, True

    def get(self, job_id: str) -> Job | None:
        r = self._connection().execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row(r) if r else None

    def counts(self) -> dict[str, int]:
        rows = self._connection().execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    def recent(self, limit: int = 50, kind: str | None = None) -> list[Job]:
        q = "SELECT * FROM jobs" + (" WHERE kind = ?" if kind else "") + " ORDER BY created DESC LIMIT ?"
        args: tuple = (kind, limit) if kind else (limit,)
        return [self._row(r) for r in self._connection().execute(q, args).fetchall()]

    # ------------------------------------------------------------------ worker side
    def claim(self, pool: str, worker: str) -> Job | None:
        con = self._connection()
        now = time.time()
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute("UPDATE jobs SET status='queued', worker=NULL WHERE status='running' AND pool=? AND "
                        "heartbeat < ?", (pool, now - self.stale_after_s))
            r = con.execute("SELECT id FROM jobs WHERE status='queued' AND pool=? ORDER BY created LIMIT 1",
                            (pool,)).fetchone()
            if r is None:
                con.execute("COMMIT")
                return None
            con.execute("UPDATE jobs SET status='running', started=?, heartbeat=?, worker=?, attempts=attempts+1 "
                        "WHERE id=?", (now, now, worker, r["id"]))
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        return self.get(r["id"])

    def start_inline(self, job_id: str, worker: str) -> None:
        now = time.time()
        self._connection().execute("UPDATE jobs SET status='running', started=?, heartbeat=?, worker=?, "
                                   "attempts=attempts+1 WHERE id=?", (now, now, worker, job_id))

    def heartbeat(self, job_id: str) -> None:
        self._connection().execute("UPDATE jobs SET heartbeat=? WHERE id=?", (time.time(), job_id))

    def finish(self, job_id: str, status: str, result: dict[str, Any] | None = None, error: str | None = None) -> None:
        assert status in TERMINAL
        self._connection().execute("UPDATE jobs SET status=?, result=?, error=?, finished=? WHERE id=?",
                                   (status, json.dumps(result) if result is not None else None, error, time.time(),
                                    job_id))


def run_worker(store: JobStore, pool: str, handler: Callable[[Job], tuple[str, dict | None, str | None]],
               name: str | None = None, poll_s: float = 0.05, stop: threading.Event | None = None,
               max_jobs: int | None = None) -> int:
    """Claim and execute jobs until ``stop`` is set (or ``max_jobs`` are done). Returns the number processed."""
    name = name or f"{pool}-{uuid.uuid4().hex[:6]}"
    done = 0
    while not (stop and stop.is_set()) and (max_jobs is None or done < max_jobs):
        job = store.claim(pool, name)
        if job is None:
            time.sleep(poll_s)
            continue
        try:
            status, result, error = handler(job)
        except Exception as e:  # pragma: no cover - handler errors are recorded, never fatal
            status, result, error = "failed", None, f"{type(e).__name__}: {e}"
        store.finish(job.id, status, result, error)
        done += 1
    return done

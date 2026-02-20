from __future__ import annotations

import os
import sqlite3
import time
from typing import Optional

FINAL_STATUSES = {
    "auto_processed",
    "needs_review",
    "hard_stop",
    "skipped_autoresponder",
    "follow_up",
    "ignored",
    "processing_error",
}


class ProcessingStore:
    """
    Persistent per-message claim/status store.

    Backed by SQLite so poller restarts do not reprocess already-handled messages.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS message_processing (
                    message_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    lease_until REAL,
                    error TEXT,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_message_processing_status
                ON message_processing(status)
                """
            )
            conn.commit()

    def claim(self, message_id: str, lease_seconds: int) -> bool:
        """
        Try to claim a message for processing.
        Returns False when already finalized or currently leased by another worker.
        """
        if not message_id:
            return False

        now = time.time()
        lease_until = now + max(1, int(lease_seconds))

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, lease_until FROM message_processing WHERE message_id = ?",
                (message_id,),
            ).fetchone()

            if row is None:
                conn.execute(
                    """
                    INSERT INTO message_processing (message_id, status, lease_until, error, updated_at)
                    VALUES (?, 'processing', ?, NULL, ?)
                    """,
                    (message_id, lease_until, now),
                )
                conn.commit()
                return True

            status = str(row["status"])
            current_lease = float(row["lease_until"] or 0.0)
            if status in FINAL_STATUSES:
                conn.commit()
                return False

            if status == "processing" and current_lease > now:
                conn.commit()
                return False

            conn.execute(
                """
                UPDATE message_processing
                SET status='processing', lease_until=?, error=NULL, updated_at=?
                WHERE message_id=?
                """,
                (lease_until, now, message_id),
            )
            conn.commit()
            return True

    def mark_status(self, message_id: str, status: str, error: Optional[str] = None) -> None:
        if not message_id:
            return
        now = time.time()
        lease_until = None if status in FINAL_STATUSES else now + 60

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO message_processing (message_id, status, lease_until, error, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(message_id)
                DO UPDATE SET
                    status=excluded.status,
                    lease_until=excluded.lease_until,
                    error=excluded.error,
                    updated_at=excluded.updated_at
                """,
                (message_id, status, lease_until, error, now),
            )
            conn.commit()

"""Persistence for replay runs, voided attempts, the late-sample queue, and group routing.

All tables live in the same SQLite WAL database as the policy vault and journal,
so a replay run, its candidate publish, and the resulting per-group assignments
share one durable transaction boundary per write.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from archery_range_rank.wal_store import WalDatabase

from .contracts import LATE_STATUS_QUEUED


class ReplayRolloutStore:
    """SQLite-backed audit trail and cohort routing registry for replay rollouts."""

    def __init__(self, db: WalDatabase) -> None:
        self.db = db
        self._init_schema()

    def _init_schema(self) -> None:
        conn = self.db.connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS replay_runs (
                    run_id TEXT PRIMARY KEY,
                    replay_id TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    finished_at_utc TEXT NOT NULL,
                    cutoff_utc TEXT,
                    status TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 1,
                    baseline_version INTEGER,
                    candidate_version INTEGER,
                    history_digest TEXT NOT NULL DEFAULT '',
                    receipt_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS replay_attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    baseline_version INTEGER,
                    candidate_version INTEGER,
                    observed_active_version INTEGER,
                    detail_json TEXT NOT NULL DEFAULT '{}',
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS replay_late_samples (
                    sample_id TEXT PRIMARY KEY,
                    group_key TEXT NOT NULL,
                    arrived_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    first_seen_run_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    first_queued_run_id TEXT NOT NULL,
                    admitted_run_id TEXT,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS group_rollout_assignments (
                    group_key TEXT PRIMARY KEY,
                    policy_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    routing TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                );
                """
            )
        finally:
            conn.close()

    # -- runs / attempts ---------------------------------------------------

    def save_run(self, receipt: dict[str, Any], *, finished_at_utc: str) -> None:
        with self.db.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO replay_runs (
                    run_id, replay_id, started_at_utc, finished_at_utc, cutoff_utc,
                    status, attempt_count, baseline_version, candidate_version,
                    history_digest, receipt_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    finished_at_utc=excluded.finished_at_utc,
                    status=excluded.status,
                    attempt_count=excluded.attempt_count,
                    baseline_version=excluded.baseline_version,
                    candidate_version=excluded.candidate_version,
                    receipt_json=excluded.receipt_json;
                """,
                (
                    receipt["run_id"],
                    receipt["replay_id"],
                    receipt["generated_at_utc"],
                    finished_at_utc,
                    receipt["evaluation_cutoff_utc"],
                    receipt["status"],
                    int(receipt.get("attempt_count", 1)),
                    receipt["baseline_edition"].get("version"),
                    receipt["candidate_edition"].get("version"),
                    receipt.get("history_digest", ""),
                    json.dumps(receipt, ensure_ascii=False, sort_keys=True),
                ),
            )

    def record_attempt(
        self,
        *,
        run_id: str,
        attempt_no: int,
        outcome: str,
        created_at_utc: str,
        baseline_version: int | None = None,
        candidate_version: int | None = None,
        observed_active_version: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self.db.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO replay_attempts (
                    run_id, attempt_no, outcome, baseline_version, candidate_version,
                    observed_active_version, detail_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    attempt_no,
                    outcome,
                    baseline_version,
                    candidate_version,
                    observed_active_version,
                    json.dumps(detail or {}, ensure_ascii=False, sort_keys=True),
                    created_at_utc,
                ),
            )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT run_id, replay_id, finished_at_utc, cutoff_utc, status, "
                "baseline_version, candidate_version FROM replay_runs "
                "ORDER BY rowid DESC LIMIT ?;",
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def latest_receipt(self) -> dict[str, Any] | None:
        with self.db.read_session() as conn:
            row = conn.execute(
                "SELECT receipt_json FROM replay_runs ORDER BY rowid DESC LIMIT 1;"
            ).fetchone()
        if row is None:
            return None
        return json.loads(str(row["receipt_json"]))

    # -- late sample queue --------------------------------------------------

    def upsert_late_sample(
        self,
        *,
        sample_id: str,
        group_key: str,
        arrived_at_utc: str,
        payload: dict[str, Any],
        run_id: str,
        updated_at_utc: str,
    ) -> None:
        """Insert a late sample into the queue; preserve an already-admitted row."""
        with self.db.immediate_transaction() as conn:
            existing = conn.execute(
                "SELECT status FROM replay_late_samples WHERE sample_id = ?;",
                (sample_id,),
            ).fetchone()
            if existing is not None and str(existing["status"]) != LATE_STATUS_QUEUED:
                return
            conn.execute(
                """
                INSERT INTO replay_late_samples (
                    sample_id, group_key, arrived_at_utc, payload_json,
                    first_seen_run_id, status, first_queued_run_id,
                    admitted_run_id, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                ON CONFLICT(sample_id) DO UPDATE SET
                    group_key=excluded.group_key,
                    arrived_at_utc=excluded.arrived_at_utc,
                    payload_json=excluded.payload_json,
                    status=excluded.status,
                    updated_at_utc=excluded.updated_at_utc;
                """,
                (
                    sample_id,
                    group_key,
                    arrived_at_utc,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    run_id,
                    LATE_STATUS_QUEUED,
                    run_id,
                    updated_at_utc,
                ),
            )

    def list_queued_late_samples(self) -> list[dict[str, Any]]:
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT * FROM replay_late_samples WHERE status = ? "
                "ORDER BY arrived_at_utc ASC, sample_id ASC;",
                (LATE_STATUS_QUEUED,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(str(row["payload_json"]))
            result.append(item)
        return result

    def mark_late_admitted(self, sample_ids: Sequence[str], *, run_id: str, at_utc: str) -> None:
        if not sample_ids:
            return
        with self.db.immediate_transaction() as conn:
            conn.executemany(
                """
                UPDATE replay_late_samples
                   SET status = 'ADMITTED', admitted_run_id = ?, updated_at_utc = ?
                 WHERE sample_id = ? AND status = 'QUEUED';
                """,
                [(run_id, at_utc, sid) for sid in sample_ids],
            )

    def list_late_samples(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT sample_id, group_key, arrived_at_utc, status, "
                "first_queued_run_id, admitted_run_id, updated_at_utc "
                "FROM replay_late_samples ORDER BY rowid DESC LIMIT ?;",
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- group routing assignments -----------------------------------------

    def upsert_assignment(
        self,
        *,
        group_key: str,
        policy_version: int,
        config_hash: str,
        decision: str,
        routing: str,
        run_id: str,
        updated_at_utc: str,
        note: str = "",
    ) -> None:
        with self.db.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO group_rollout_assignments (
                    group_key, policy_version, config_hash, decision, routing,
                    run_id, updated_at_utc, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(group_key) DO UPDATE SET
                    policy_version=excluded.policy_version,
                    config_hash=excluded.config_hash,
                    decision=excluded.decision,
                    routing=excluded.routing,
                    run_id=excluded.run_id,
                    updated_at_utc=excluded.updated_at_utc,
                    note=excluded.note;
                """,
                (group_key, policy_version, config_hash, decision, routing, run_id, updated_at_utc, note),
            )

    def get_assignment(self, group_key: str) -> dict[str, Any] | None:
        with self.db.read_session() as conn:
            row = conn.execute(
                "SELECT * FROM group_rollout_assignments WHERE group_key = ?;",
                (group_key,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_assignments(self) -> list[dict[str, Any]]:
        with self.db.read_session() as conn:
            rows = conn.execute(
                "SELECT * FROM group_rollout_assignments ORDER BY group_key ASC;"
            ).fetchall()
        return [dict(r) for r in rows]

"""Replay-rollout orchestration.

Flow per run:

1. Load the historical feed and split samples at the evaluation cutoff; samples
   arriving after the cutoff are persisted to the late-sample queue and carried
   into the next replay. Previously queued samples whose arrival is now within
   the cutoff are admitted.
2. Snapshot the current online policy edition as the comparison baseline and
   publish the candidate through the *existing* policy publish interface
   (``ArcheryRankingPipeline.publish_policy`` -> vault ``publish_policy`` with
   BEGIN IMMEDIATE optimistic lock and downstream cache broadcast).
3. Replay every admitted sample under both editions through the real pipeline
   and compare old/new rankings (NDCG with embedded relevance, Kendall tau,
   top-k overlap, and banned-bow safety scan).
4. If a concurrent publish moved the online baseline while the comparison was
   running, the old comparison is voided and the paired evaluation is rerun
   against the currently active edition.
5. Decide each group independently from its own evidence and hard safety gate;
   persist per-group routing assignments and the auditable receipt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid
from typing import Any, Callable, Sequence

from archery_range_rank.range_policy_vault import PolicyEdition, StalePolicyVersionError
from archery_range_rank.range_ranking_eval import RangeRankingEvalService
from archery_range_rank.target_maint_rerank.service import parse_utc_iso

from .comparison import build_ranking_snapshot, compare_sample
from .contracts import (
    ATTEMPT_COMPLETED,
    ATTEMPT_RE_EVALUATED,
    ATTEMPT_STALE_LOCK_RETRY,
    ATTEMPT_VOIDED_BASELINE_CHANGED,
    DECISION_BLOCKED_BANNED_BOW,
    LATE_STATUS_QUEUED,
    REASON_BASELINE_DRIFT,
    RECEIPT_COMPLETED,
    RECEIPT_RE_EVALUATED,
    LateSampleInfo,
    ReplayHistoryDataset,
    ReplayReceipt,
    ReplaySample,
    RolloutDecisionConfig,
    SampleComparison,
)
from .decisions import build_group_evidence, rank_switch_order
from .dataset import load_history, load_policy_payload, write_receipt_atomic
from .store import ReplayRolloutStore


def utc_now_iso() -> str:
    """Return current UTC instant as a compact ISO-8601 ``Z`` string."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ReplayBaselineConflict(RuntimeError):
    """Raised when the online baseline keeps changing across the retry budget."""

    def __init__(self, run_id: str, attempts: int) -> None:
        self.code = "REPLAY_BASELINE_UNSTABLE"
        self.run_id = run_id
        self.attempts = attempts
        super().__init__(
            f"{self.code}: baseline changed on every one of {attempts} replay attempts (run {run_id})"
        )


@dataclass
class _EvaluationBundle:
    comparisons: list[SampleComparison]

    def pooled_summary(self) -> dict[str, Any]:
        deltas = [c.ndcg_delta for c in self.comparisons if c.ndcg_delta is not None]
        olds = [c.old.ndcg_at_k for c in self.comparisons if c.old.ndcg_at_k is not None]
        news = [c.new.ndcg_at_k for c in self.comparisons if c.new.ndcg_at_k is not None]
        banned = sum(len(c.new.banned_bow_hits) for c in self.comparisons)
        wins = sum(1 for d in deltas if d > 1e-9)
        losses = sum(1 for d in deltas if d < -1e-9)
        return {
            "admitted_samples": len(self.comparisons),
            "mean_ndcg_old": round(sum(olds) / len(olds), 6) if olds else None,
            "mean_ndcg_new": round(sum(news) / len(news), 6) if news else None,
            "mean_ndcg_delta": round(sum(deltas) / len(deltas), 6) if deltas else None,
            "win_count": wins,
            "loss_count": losses,
            "tie_count": len(deltas) - wins - losses,
            "win_rate": round(wins / len(deltas), 6) if deltas else None,
            "banned_bow_violations_new": banned,
        }


# Signature of the optional post-evaluation hook (used by tests/operators to
# observe or deterministically inject a concurrent publish between phases).
EvaluationHook = Callable[[dict[str, Any]], None]


class ReplayRolloutService:
    """Runs historical replay, evidence-based per-group decisions, and rollout receipts."""

    def __init__(
        self,
        pipeline: Any,
        store: ReplayRolloutStore | None = None,
        decision_config: RolloutDecisionConfig | None = None,
        eval_service: RangeRankingEvalService | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.db = pipeline.db
        self.store = store or ReplayRolloutStore(self.db)
        self.config = decision_config or RolloutDecisionConfig()
        self.eval_service = eval_service or pipeline.eval_service
        self.lane_allowed_bows: dict[str, tuple[str, ...]] = {
            lane.lane_id: tuple(lane.allowed_bows) for lane in pipeline.lanes
        }

    # ------------------------------------------------------------------
    # Cutoff / late-sample queue
    # ------------------------------------------------------------------

    def _partition_samples(
        self,
        dataset: ReplayHistoryDataset,
        cutoff_dt: datetime,
        run_id: str,
        at_utc: str,
    ) -> tuple[list[ReplaySample], list[ReplaySample], list[str]]:
        """Split feed at cutoff and reconcile the persistent late-sample queue.

        Returns ``(admitted, newly_deferred, carried_from_queue_ids)``.
        """
        admitted: list[ReplaySample] = []
        deferred: list[ReplaySample] = []
        for sample in dataset.samples:
            arrived = parse_utc_iso(sample.arrived_at_utc)
            if arrived <= cutoff_dt:
                admitted.append(sample)
            else:
                deferred.append(sample)

        admitted_ids = {s.sample_id for s in admitted}
        carried_ids: list[str] = []
        queued_rows = self.store.list_queued_late_samples()
        due_queue_ids: list[str] = []
        for row in queued_rows:
            arrived = parse_utc_iso(str(row["arrived_at_utc"]))
            if arrived > cutoff_dt:
                continue  # still late for this cutoff; stays queued for the next replay
            due_queue_ids.append(str(row["sample_id"]))
            if str(row["sample_id"]) not in admitted_ids:
                payload = dict(row["payload"])
                carried = ReplaySample(
                    sample_id=str(row["sample_id"]),
                    group=str(row["group_key"]),
                    arrived_at_utc=str(row["arrived_at_utc"]),
                    request=dict(payload.get("request", payload)),
                    relevance=payload.get("relevance"),
                    carried_from_queue=True,
                )
                admitted.append(carried)
                admitted_ids.add(carried.sample_id)
                carried_ids.append(carried.sample_id)

        # Newly late samples join the queue; due queue rows are marked admitted.
        for sample in deferred:
            self.store.upsert_late_sample(
                sample_id=sample.sample_id,
                group_key=sample.group,
                arrived_at_utc=sample.arrived_at_utc,
                payload=sample.to_dict(),
                run_id=run_id,
                updated_at_utc=at_utc,
            )
        self.store.mark_late_admitted(due_queue_ids, run_id=run_id, at_utc=at_utc)
        return admitted, deferred, carried_ids

    # ------------------------------------------------------------------
    # Paired replay
    # ------------------------------------------------------------------

    def _evaluate_pair(
        self,
        baseline: PolicyEdition,
        candidate: PolicyEdition,
        samples: Sequence[ReplaySample],
        cutoff_k: int,
    ) -> _EvaluationBundle:
        comparisons: list[SampleComparison] = []
        for sample in samples:
            old_result = self.pipeline.rank_request_for_edition(
                sample.request, baseline, use_cache=False, record_journal=True
            )
            new_result = self.pipeline.rank_request_for_edition(
                sample.request, candidate, use_cache=False, record_journal=True
            )
            old_snapshot = build_ranking_snapshot(
                sample=sample,
                policy_version=baseline.version,
                config_hash=baseline.config_hash,
                rank_result=old_result,
                eval_service=self.eval_service,
                cutoff_k=cutoff_k,
                lane_allowed_bows=self.lane_allowed_bows,
            )
            new_snapshot = build_ranking_snapshot(
                sample=sample,
                policy_version=candidate.version,
                config_hash=candidate.config_hash,
                rank_result=new_result,
                eval_service=self.eval_service,
                cutoff_k=cutoff_k,
                lane_allowed_bows=self.lane_allowed_bows,
            )
            comparisons.append(compare_sample(sample, old_snapshot, new_snapshot, self.config))
        return _EvaluationBundle(comparisons=comparisons)

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------

    def run(
        self,
        *,
        history: str | Path | dict[str, Any] | ReplayHistoryDataset,
        candidate_policy: str | Path | dict[str, Any],
        cutoff_utc: str | None = None,
        receipt_path: str | Path | None = None,
        replay_id: str | None = None,
        run_id: str | None = None,
        author: str = "replay-rollout",
        note: str | None = None,
        apply_assignments: bool = True,
        max_attempts: int = 3,
        after_evaluate: EvaluationHook | None = None,
    ) -> ReplayReceipt:
        """Execute one replay-rollout decision run and return its receipt."""
        if isinstance(history, ReplayHistoryDataset):
            dataset = history
            history_digest = dataset.source_digest or hashlib.sha256(
                json.dumps(
                    [s.to_dict() for s in dataset.samples],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()[:16]
        else:
            dataset, history_digest = load_history(history)
        policy_payload = load_policy_payload(candidate_policy)

        cutoff_str = cutoff_utc or dataset.cutoff_utc
        if not cutoff_str:
            raise ValueError(
                "Evaluation cutoff is required: provide --cutoff-utc or eval_cutoff_utc in the history file"
            )
        cutoff_dt = parse_utc_iso(cutoff_str)
        cutoff_display = cutoff_dt.isoformat().replace("+00:00", "Z")

        run_id = run_id or f"RPL-{uuid.uuid4().hex[:12].upper()}"
        replay_id = replay_id or dataset.replay_id or f"REPLAY-{run_id}"
        started_at = utc_now_iso()

        admitted, deferred, carried_ids = self._partition_samples(
            dataset, cutoff_dt, run_id, started_at
        )

        baseline = self.pipeline.policy_vault.get_active_edition()
        candidate: PolicyEdition | None = None
        publish_receipt_dict: dict[str, Any] | None = None
        voided_attempts: list[dict[str, Any]] = []
        final_bundle: _EvaluationBundle | None = None
        final_baseline: PolicyEdition | None = None
        final_candidate: PolicyEdition | None = None
        status = RECEIPT_COMPLETED
        attempt_no_used = 0

        for attempt_no in range(1, max_attempts + 1):
            attempt_no_used = attempt_no
            try:
                published_here = False
                if candidate is None:
                    candidate_edition, publish_receipt = self.pipeline.publish_policy(
                        policy_payload,
                        expected_version=baseline.version,
                        author=author,
                        note=note or f"Replay candidate for {replay_id}",
                    )
                    candidate = candidate_edition
                    publish_receipt_dict = publish_receipt.to_dict()
                    published_here = True

                bundle = self._evaluate_pair(
                    baseline, candidate, admitted, self.config.cutoff_k
                )

                if after_evaluate is not None:
                    after_evaluate(
                        {
                            "run_id": run_id,
                            "attempt_no": attempt_no,
                            "baseline": baseline,
                            "candidate": candidate,
                            "bundle": bundle,
                        }
                    )

                live = self.pipeline.policy_vault.get_active_edition()
                # Our own publish activates the candidate; a stable comparison
                # means active is still exactly the edition we evaluated against.
                stable = (
                    live.version == candidate.version
                    if published_here
                    else live.version == baseline.version
                )

                if stable:
                    final_bundle = bundle
                    final_baseline = baseline
                    final_candidate = candidate
                    outcome = (
                        ATTEMPT_RE_EVALUATED
                        if status == RECEIPT_RE_EVALUATED
                        else ATTEMPT_COMPLETED
                    )
                    self.store.record_attempt(
                        run_id=run_id,
                        attempt_no=attempt_no,
                        outcome=outcome,
                        created_at_utc=utc_now_iso(),
                        baseline_version=baseline.version,
                        candidate_version=candidate.version,
                        observed_active_version=live.version,
                        detail={"summary": bundle.pooled_summary()},
                    )
                    break

                # Concurrent publish moved the online baseline mid-evaluation:
                # the old comparison is void and must be redone against live.
                void_entry = {
                    "attempt_no": attempt_no,
                    "reason_code": REASON_BASELINE_DRIFT,
                    "message": (
                        f"Concurrent publish changed active baseline from v{baseline.version} "
                        f"to v{live.version}; comparison against candidate v{candidate.version} is void."
                    ),
                    "baseline_version": baseline.version,
                    "candidate_version": candidate.version,
                    "observed_active_version": live.version,
                    "comparison_summary": bundle.pooled_summary(),
                    "voided_at_utc": utc_now_iso(),
                }
                voided_attempts.append(void_entry)
                self.store.record_attempt(
                    run_id=run_id,
                    attempt_no=attempt_no,
                    outcome=ATTEMPT_VOIDED_BASELINE_CHANGED,
                    created_at_utc=utc_now_iso(),
                    baseline_version=baseline.version,
                    candidate_version=candidate.version,
                    observed_active_version=live.version,
                    detail=void_entry,
                )
                status = RECEIPT_RE_EVALUATED
                baseline = live
            except StalePolicyVersionError as exc:
                # Our candidate publish lost the optimistic lock to a concurrent
                # publish before any edition was created: re-snapshot and retry.
                self.store.record_attempt(
                    run_id=run_id,
                    attempt_no=attempt_no,
                    outcome=ATTEMPT_STALE_LOCK_RETRY,
                    created_at_utc=utc_now_iso(),
                    baseline_version=exc.expected_version,
                    observed_active_version=exc.actual_version,
                    detail={"error": str(exc), "code": exc.code},
                )
                baseline = self.pipeline.policy_vault.get_active_edition()
                candidate = None
                publish_receipt_dict = None
                continue
        else:
            raise ReplayBaselineConflict(run_id, max_attempts)

        assert final_bundle is not None and final_baseline is not None and final_candidate is not None

        # ------------------------------------------------------------------
        # Per-group evidence decisions (independent switches, no global barrier)
        # ------------------------------------------------------------------
        deferred_by_group: dict[str, int] = {}
        for sample in deferred:
            deferred_by_group[sample.group] = deferred_by_group.get(sample.group, 0) + 1

        group_evidence: list[Any] = []
        # Groups are derived from the admitted set so samples carried in from
        # the late-sample queue (which may belong to a group absent from this
        # run's incremental feed) still receive an evidence decision.
        group_keys: list[str] = []
        for sample in admitted:
            if sample.group not in group_keys:
                group_keys.append(sample.group)
        for group_key in group_keys:
            comparisons = [c for c in final_bundle.comparisons if c.group == group_key]
            group_config = self.config.for_group(dataset.group_thresholds.get(group_key))
            group_evidence.append(
                build_group_evidence(
                    group=group_key,
                    label=dataset.group_labels.get(group_key, group_key),
                    comparisons=comparisons,
                    late_deferred_count=deferred_by_group.get(group_key, 0),
                    config=group_config,
                    baseline_version=final_baseline.version,
                    baseline_hash=final_baseline.config_hash,
                    candidate_version=final_candidate.version,
                    candidate_hash=final_candidate.config_hash,
                )
            )

        switch_order = rank_switch_order(group_evidence)
        switched_groups = [g.group for g in group_evidence if g.decision == "SWITCH"]
        blocked_groups = [
            g.group for g in group_evidence if g.decision == DECISION_BLOCKED_BANNED_BOW
        ]
        held_groups = [
            g.group
            for g in group_evidence
            if g.decision in ("HOLD_INSUFFICIENT_EVIDENCE", "HOLD_NO_POSITIVE_EVIDENCE")
        ]

        assignments: list[dict[str, Any]] = []
        at_utc = utc_now_iso()
        for evidence in group_evidence:
            assignment = {
                "group": evidence.group,
                "policy_version": evidence.serving_version,
                "config_hash": evidence.serving_config_hash,
                "decision": evidence.decision,
                "routing": evidence.routing,
                "run_id": run_id,
                "updated_at_utc": at_utc,
                "rationale": evidence.rationale,
            }
            assignments.append(assignment)
            if apply_assignments:
                self.store.upsert_assignment(
                    group_key=evidence.group,
                    policy_version=evidence.serving_version,
                    config_hash=evidence.serving_config_hash,
                    decision=evidence.decision,
                    routing=evidence.routing,
                    run_id=run_id,
                    updated_at_utc=at_utc,
                    note=evidence.rationale,
                )

        queued_after = self.store.list_queued_late_samples()
        late_in_receipt = [
            LateSampleInfo(
                sample_id=str(row["sample_id"]),
                group=str(row["group_key"]),
                arrived_at_utc=str(row["arrived_at_utc"]),
                status=LATE_STATUS_QUEUED,
            )
            for row in queued_after
        ]

        overall = final_bundle.pooled_summary()
        overall["cutoff_utc"] = cutoff_display
        overall["groups_total"] = len(group_evidence)
        overall["groups_switched"] = len(switched_groups)
        overall["groups_held"] = len(held_groups)
        overall["groups_blocked"] = len(blocked_groups)
        overall["late_samples_deferred_this_run"] = len(deferred)
        overall["samples_carried_from_queue"] = len(carried_ids)

        receipt = ReplayReceipt(
            run_id=run_id,
            replay_id=replay_id,
            generated_at_utc=at_utc,
            cutoff_utc=cutoff_display,
            status=status,
            attempt_count=attempt_no_used,
            baseline={
                "version": final_baseline.version,
                "config_hash": final_baseline.config_hash,
                "policy_name": final_baseline.policy_name,
                "author": final_baseline.author,
                "note": final_baseline.note,
            },
            candidate={
                "version": final_candidate.version,
                "config_hash": final_candidate.config_hash,
                "policy_name": final_candidate.policy_name,
                "author": final_candidate.author,
                "note": final_candidate.note,
            },
            decision_config=self.config.to_dict(),
            overall=overall,
            groups=group_evidence,
            comparisons=final_bundle.comparisons,
            switch_order=switch_order,
            switched_groups=switched_groups,
            held_groups=held_groups,
            blocked_groups=blocked_groups,
            late_samples=late_in_receipt,
            carried_from_queue=carried_ids,
            voided_attempts=voided_attempts,
            publish_receipt=publish_receipt_dict,
            assignments_applied=bool(apply_assignments),
            assignments=assignments,
            history_digest=history_digest,
        )

        receipt_dict = receipt.to_dict()
        digest_material = {k: v for k, v in receipt_dict.items() if k != "receipt_sha256"}
        receipt_hash = hashlib.sha256(
            json.dumps(digest_material, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        receipt.receipt_sha256 = receipt_hash
        receipt_dict["receipt_sha256"] = receipt_hash

        self.store.save_run(receipt_dict, finished_at_utc=utc_now_iso())
        if receipt_path is not None:
            write_receipt_atomic(receipt_dict, receipt_path)
            receipt_dict["receipt_path"] = str(Path(receipt_path).resolve())

        # Return the object whose to_dict() carries the finalized hash/path.
        return receipt

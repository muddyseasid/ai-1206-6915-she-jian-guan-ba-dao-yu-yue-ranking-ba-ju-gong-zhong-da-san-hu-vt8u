"""Contracts for historical-request replay, per-group evidence rollout, and the receipt.

The feature implements evidence-driven progressive rollout of a published policy
edition: historical bookings are replayed under the current online baseline and
the candidate edition through the *existing* policy publish interface; each
cohort (group) is then switched independently based on its own sample evidence
and a hard bow-compatibility safety gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from archery_range_rank.range_ranking_eval.contracts import RankedItemSample

# ---------------------------------------------------------------------------
# Decision and status vocabulary (also surfaced as stable receipt codes)
# ---------------------------------------------------------------------------

DECISION_SWITCH = "SWITCH"
"""Group has enough reliable samples and positive paired evidence: route it to candidate."""

DECISION_HOLD_INSUFFICIENT_EVIDENCE = "HOLD_INSUFFICIENT_EVIDENCE"
"""Group has fewer than the required reliable samples: keep it on the baseline."""

DECISION_HOLD_NO_POSITIVE_EVIDENCE = "HOLD_NO_POSITIVE_EVIDENCE"
"""Group has enough samples but the candidate does not show a qualifying gain."""

DECISION_BLOCKED_BANNED_BOW = "BLOCKED_BANNED_BOW_LANE"
"""Hard safety veto: candidate replay pushes a lane that bans the request bow."""

ALL_DECISIONS: tuple[str, ...] = (
    DECISION_SWITCH,
    DECISION_HOLD_INSUFFICIENT_EVIDENCE,
    DECISION_HOLD_NO_POSITIVE_EVIDENCE,
    DECISION_BLOCKED_BANNED_BOW,
)

ROUTING_CANDIDATE = "CANDIDATE_VERSION"
"""Group is routed to the candidate edition (the group switched first)."""

ROUTING_BASELINE_PINNED = "BASELINE_VERSION_PINNED"
"""Group stays pinned to the evaluated baseline edition."""

RECEIPT_COMPLETED = "COMPLETED"
RECEIPT_RE_EVALUATED = "RE_EVALUATED_AFTER_BASELINE_CHANGE"
RECEIPT_FAILED = "FAILED"

ATTEMPT_COMPLETED = "COMPLETED"
ATTEMPT_VOIDED_BASELINE_CHANGED = "VOIDED_BASELINE_CHANGED_CONCURRENT_PUBLISH"
ATTEMPT_STALE_LOCK_RETRY = "STALE_PUBLISH_LOCK_RETRY"
ATTEMPT_RE_EVALUATED = "RE_EVALUATED_AGAINST_CURRENT_ACTIVE"

LATE_STATUS_QUEUED = "QUEUED"
LATE_STATUS_ADMITTED = "ADMITTED"

# Diagnostic / reason codes written into the receipt
REASON_MIN_SAMPLES = "EVIDENCE_MIN_SAMPLES_NOT_MET"
REASON_MEAN_DELTA_NON_POSITIVE = "EVIDENCE_MEAN_DELTA_NOT_POSITIVE"
REASON_WIN_RATE_LOW = "EVIDENCE_WIN_RATE_BELOW_THRESHOLD"
REASON_SAFETY_BANNED_BOW = "SAFETY_BANNED_BOW_LANE_PUSHED"
REASON_BASELINE_DRIFT = "BASELINE_CHANGED_CONCURRENT_PUBLISH"
REASON_LATE_DEFERRED = "LATE_SAMPLES_DEFERRED_TO_NEXT_REPLAY"


@dataclass(frozen=True)
class ReplaySample:
    """One historical booking sample belonging to a rollout group."""

    sample_id: str
    group: str
    arrived_at_utc: str  # ISO-8601 UTC instant when the sample entered the replay feed
    request: dict[str, Any]
    relevance: dict[str, float] | None = None
    carried_from_queue: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "group": self.group,
            "arrived_at_utc": self.arrived_at_utc,
            "request": self.request,
            "relevance": self.relevance,
            "carried_from_queue": self.carried_from_queue,
        }


@dataclass(frozen=True)
class ReplayHistoryDataset:
    """Parsed historical replay feed with an evaluation cutoff and group metadata."""

    replay_id: str
    cutoff_utc: str | None
    samples: tuple[ReplaySample, ...]
    group_labels: dict[str, str] = field(default_factory=dict)
    group_thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    source_digest: str = ""

    def group_keys(self) -> tuple[str, ...]:
        seen: list[str] = []
        for sample in self.samples:
            if sample.group not in seen:
                seen.append(sample.group)
        return tuple(seen)


@dataclass(frozen=True)
class BannedBowHit:
    """A candidate/baseline served lane whose allowed_bows excludes the request bow."""

    sample_id: str
    group: str
    lane_id: str
    request_bow: str
    allowed_bows: tuple[str, ...]
    rank_position: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "group": self.group,
            "lane_id": self.lane_id,
            "request_bow": self.request_bow,
            "allowed_bows": list(self.allowed_bows),
            "rank_position": self.rank_position,
        }


@dataclass(frozen=True)
class RankingSnapshot:
    """The served ranking produced for one sample under one policy edition."""

    policy_version: int
    config_hash: str
    served_lane_ids: tuple[str, ...]
    served_items: tuple[RankedItemSample, ...]
    ndcg_at_k: float | None
    mrr_at_k: float | None
    eval_status: str
    is_ood: bool
    ood_reason: str
    banned_bow_hits: tuple[BannedBowHit, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "served_lane_ids": list(self.served_lane_ids),
            "served_items": [
                {"lane_id": i.lane_id, "distance_m": i.distance_m, "bow_type": i.bow_type}
                for i in self.served_items
            ],
            "ndcg_at_k": None if self.ndcg_at_k is None else round(self.ndcg_at_k, 6),
            "mrr_at_k": None if self.mrr_at_k is None else round(self.mrr_at_k, 6),
            "eval_status": self.eval_status,
            "is_ood": self.is_ood,
            "ood_reason": self.ood_reason,
            "banned_bow_hits": [h.to_dict() for h in self.banned_bow_hits],
        }


@dataclass(frozen=True)
class SampleComparison:
    """Paired old-vs-new comparison for a single historical sample."""

    sample_id: str
    group: str
    arrived_at_utc: str
    carried_from_queue: bool
    old: RankingSnapshot
    new: RankingSnapshot
    ndcg_delta: float | None
    top_k_overlap: float
    kendall_tau: float
    order_changed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "group": self.group,
            "arrived_at_utc": self.arrived_at_utc,
            "carried_from_queue": self.carried_from_queue,
            "old": self.old.to_dict(),
            "new": self.new.to_dict(),
            "ndcg_delta": None if self.ndcg_delta is None else round(self.ndcg_delta, 6),
            "top_k_overlap": round(self.top_k_overlap, 6),
            "kendall_tau": round(self.kendall_tau, 6),
            "order_changed": self.order_changed,
        }


@dataclass(frozen=True)
class RolloutDecisionConfig:
    """Evidence thresholds used to decide per-group switches."""

    min_samples: int = 5
    cutoff_k: int = 5
    min_mean_ndcg_delta: float = 0.0
    min_win_rate: float = 0.5
    overlap_k: int = 6
    tau_tie_epsilon: float = 1e-12

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_samples": self.min_samples,
            "cutoff_k": self.cutoff_k,
            "min_mean_ndcg_delta": self.min_mean_ndcg_delta,
            "min_win_rate": self.min_win_rate,
            "overlap_k": self.overlap_k,
        }

    def for_group(self, overrides: dict[str, Any] | None) -> "RolloutDecisionConfig":
        """Return a copy with per-group threshold overrides applied."""
        if not overrides:
            return self
        return RolloutDecisionConfig(
            min_samples=int(overrides.get("min_samples", self.min_samples)),
            cutoff_k=int(overrides.get("cutoff_k", self.cutoff_k)),
            min_mean_ndcg_delta=float(
                overrides.get("min_mean_ndcg_delta", self.min_mean_ndcg_delta)
            ),
            min_win_rate=float(overrides.get("min_win_rate", self.min_win_rate)),
            overlap_k=int(overrides.get("overlap_k", self.overlap_k)),
            tau_tie_epsilon=float(overrides.get("tau_tie_epsilon", self.tau_tie_epsilon)),
        )


@dataclass
class GroupEvidence:
    """Per-group evidence summary, decision, and the version actually serving it."""

    group: str
    label: str
    admitted_samples: int
    evaluable_samples: int
    min_samples_required: int
    late_samples_deferred: int
    mean_ndcg_old: float | None
    mean_ndcg_new: float | None
    mean_ndcg_delta: float | None
    win_count: int
    loss_count: int
    tie_count: int
    win_rate: float
    mean_kendall_tau: float
    order_change_rate: float
    banned_bow_violations: int
    banned_bow_details: list[dict[str, Any]]
    evidence_score: float
    decision: str
    reason_codes: list[str]
    rationale: str
    switch_order: int | None
    baseline_version: int
    candidate_version: int
    serving_version: int
    serving_config_hash: str
    routing: str
    thresholds: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "label": self.label,
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
            "rationale": self.rationale,
            "switch_order": self.switch_order,
            "evidence": {
                "admitted_samples": self.admitted_samples,
                "evaluable_samples": self.evaluable_samples,
                "min_samples_required": self.min_samples_required,
                "late_samples_deferred": self.late_samples_deferred,
                "mean_ndcg_old": None if self.mean_ndcg_old is None else round(self.mean_ndcg_old, 6),
                "mean_ndcg_new": None if self.mean_ndcg_new is None else round(self.mean_ndcg_new, 6),
                "mean_ndcg_delta": None if self.mean_ndcg_delta is None else round(self.mean_ndcg_delta, 6),
                "win_count": self.win_count,
                "loss_count": self.loss_count,
                "tie_count": self.tie_count,
                "win_rate": round(self.win_rate, 6),
                "mean_kendall_tau": round(self.mean_kendall_tau, 6),
                "order_change_rate": round(self.order_change_rate, 6),
                "banned_bow_violations": self.banned_bow_violations,
                "banned_bow_details": self.banned_bow_details,
                "evidence_score": round(self.evidence_score, 6),
            },
            "versions": {
                "baseline_version": self.baseline_version,
                "candidate_version": self.candidate_version,
                "serving_version": self.serving_version,
                "serving_config_hash": self.serving_config_hash,
                "routing": self.routing,
            },
            "thresholds": dict(self.thresholds),
        }


@dataclass
class LateSampleInfo:
    """A sample excluded by the cutoff and deferred to the next replay."""

    sample_id: str
    group: str
    arrived_at_utc: str
    status: str
    reason: str = REASON_LATE_DEFERRED

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "group": self.group,
            "arrived_at_utc": self.arrived_at_utc,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass
class ReplayReceipt:
    """Audit receipt for one replay-rollout run; the authoritative per-group version ledger."""

    run_id: str
    replay_id: str
    generated_at_utc: str
    cutoff_utc: str
    status: str
    attempt_count: int
    baseline: dict[str, Any]
    candidate: dict[str, Any]
    decision_config: dict[str, Any]
    overall: dict[str, Any]
    groups: list[GroupEvidence]
    comparisons: list[SampleComparison]
    switch_order: list[str]
    switched_groups: list[str]
    held_groups: list[str]
    blocked_groups: list[str]
    late_samples: list[LateSampleInfo]
    carried_from_queue: list[str]
    voided_attempts: list[dict[str, Any]]
    publish_receipt: dict[str, Any] | None
    assignments_applied: bool
    assignments: list[dict[str, Any]]
    history_digest: str = ""
    receipt_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_type": "archery_replay_rollout_receipt",
            "schema_version": "1.0",
            "run_id": self.run_id,
            "replay_id": self.replay_id,
            "generated_at_utc": self.generated_at_utc,
            "evaluation_cutoff_utc": self.cutoff_utc,
            "status": self.status,
            "attempt_count": self.attempt_count,
            "baseline_edition": self.baseline,
            "candidate_edition": self.candidate,
            "decision_config": self.decision_config,
            "overall": self.overall,
            "groups": [g.to_dict() for g in self.groups],
            "sample_comparisons": [c.to_dict() for c in self.comparisons],
            "switch_order": list(self.switch_order),
            "switched_groups": list(self.switched_groups),
            "held_groups": list(self.held_groups),
            "blocked_groups": list(self.blocked_groups),
            "late_samples_deferred": [s.to_dict() for s in self.late_samples],
            "samples_carried_from_previous_queue": list(self.carried_from_queue),
            "voided_comparisons": list(self.voided_attempts),
            "candidate_publish_receipt": self.publish_receipt,
            "assignments_applied": self.assignments_applied,
            "group_versions_online": [
                {
                    "group": a["group"],
                    "decision": a["decision"],
                    "serving_version": a["policy_version"],
                    "config_hash": a["config_hash"],
                    "routing": a.get("routing", ""),
                }
                for a in self.assignments
            ],
            "history_digest": self.history_digest,
            "receipt_sha256": self.receipt_sha256,
        }

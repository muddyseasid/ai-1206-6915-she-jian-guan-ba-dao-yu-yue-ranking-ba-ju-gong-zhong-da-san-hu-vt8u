"""Historical-request replay and evidence-driven per-group policy rollout.

Public entrypoints:

- :class:`ReplayRolloutService` — run a replay-rollout decision cycle.
- :class:`ReplayRolloutStore` — SQLite queue, run audit, and group assignment store.
- :class:`RolloutDecisionConfig` — evidence thresholds.
- :class:`ReplayReceipt`, :class:`GroupEvidence`, :class:`SampleComparison` — contracts.
- Decision/status constants for stable receipt codes.
"""

from .contracts import (
    ALL_DECISIONS,
    DECISION_BLOCKED_BANNED_BOW,
    DECISION_HOLD_INSUFFICIENT_EVIDENCE,
    DECISION_HOLD_NO_POSITIVE_EVIDENCE,
    DECISION_SWITCH,
    RECEIPT_COMPLETED,
    RECEIPT_RE_EVALUATED,
    ROUTING_BASELINE_PINNED,
    ROUTING_CANDIDATE,
    BannedBowHit,
    GroupEvidence,
    LateSampleInfo,
    ReplayHistoryDataset,
    ReplayReceipt,
    ReplaySample,
    RolloutDecisionConfig,
    SampleComparison,
    RankingSnapshot,
)
from .decisions import build_group_evidence, rank_switch_order
from .engine import ReplayBaselineConflict, ReplayRolloutService, utc_now_iso
from .store import ReplayRolloutStore

__all__ = [
    "ReplayRolloutService",
    "ReplayRolloutStore",
    "ReplayBaselineConflict",
    "RolloutDecisionConfig",
    "ReplayReceipt",
    "GroupEvidence",
    "SampleComparison",
    "RankingSnapshot",
    "ReplaySample",
    "ReplayHistoryDataset",
    "LateSampleInfo",
    "BannedBowHit",
    "build_group_evidence",
    "rank_switch_order",
    "utc_now_iso",
    "ALL_DECISIONS",
    "DECISION_SWITCH",
    "DECISION_HOLD_INSUFFICIENT_EVIDENCE",
    "DECISION_HOLD_NO_POSITIVE_EVIDENCE",
    "DECISION_BLOCKED_BANNED_BOW",
    "ROUTING_CANDIDATE",
    "ROUTING_BASELINE_PINNED",
    "RECEIPT_COMPLETED",
    "RECEIPT_RE_EVALUATED",
]

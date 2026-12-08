"""Evidence-driven per-group rollout decisions.

The decision is made independently for every group from its own paired replay
evidence.  There is no global "wait for the whole hall" barrier: a group with
enough reliable samples and a qualifying gain switches first; under-sampled or
non-improving groups stay on the baseline; any group whose candidate replay
pushes a lane that bans the request bow is hard-blocked.
"""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    DECISION_BLOCKED_BANNED_BOW,
    DECISION_HOLD_INSUFFICIENT_EVIDENCE,
    DECISION_HOLD_NO_POSITIVE_EVIDENCE,
    DECISION_SWITCH,
    REASON_MEAN_DELTA_NON_POSITIVE,
    REASON_MIN_SAMPLES,
    REASON_SAFETY_BANNED_BOW,
    REASON_WIN_RATE_LOW,
    ROUTING_BASELINE_PINNED,
    ROUTING_CANDIDATE,
    GroupEvidence,
    RolloutDecisionConfig,
    SampleComparison,
)

_DELTA_EPS = 1e-9


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_group_evidence(
    *,
    group: str,
    label: str,
    comparisons: Sequence[SampleComparison],
    late_deferred_count: int,
    config: RolloutDecisionConfig,
    baseline_version: int,
    baseline_hash: str,
    candidate_version: int,
    candidate_hash: str,
) -> GroupEvidence:
    """Aggregate paired comparisons for one group and derive its decision."""
    admitted = len(comparisons)
    deltas = [c.ndcg_delta for c in comparisons if c.ndcg_delta is not None]
    evaluable = len(deltas)
    mean_delta = _mean(deltas)
    mean_old = _mean([c.old.ndcg_at_k for c in comparisons if c.old.ndcg_at_k is not None])
    mean_new = _mean([c.new.ndcg_at_k for c in comparisons if c.new.ndcg_at_k is not None])

    win_count = sum(1 for d in deltas if d > _DELTA_EPS)
    loss_count = sum(1 for d in deltas if d < -_DELTA_EPS)
    tie_count = evaluable - win_count - loss_count
    # Win rate is measured over decisive pairs only; unchanged rankings are ties.
    decisive = win_count + loss_count
    win_rate = (win_count / decisive) if decisive else 0.0

    mean_tau = _mean([c.kendall_tau for c in comparisons]) or 0.0
    order_change_rate = (
        sum(1 for c in comparisons if c.order_changed) / admitted if admitted else 0.0
    )

    banned_details: list[dict] = []
    banned_total = 0
    for comp in comparisons:
        for hit in comp.new.banned_bow_hits:
            banned_total += 1
            banned_details.append(hit.to_dict())

    # Evidence strength scales the observed gain by the volume of supporting samples.
    evidence_score = 0.0
    if mean_delta is not None and evaluable > 0:
        evidence_score = mean_delta * math.sqrt(evaluable) + 0.01 * win_rate

    reason_codes: list[str] = []
    decision = DECISION_HOLD_NO_POSITIVE_EVIDENCE
    routing = ROUTING_BASELINE_PINNED
    serving_version = baseline_version
    serving_hash = baseline_hash
    rationale = ""

    # 1) Hard safety veto is absolute and evaluated on the NEW version's replay.
    if banned_total > 0:
        decision = DECISION_BLOCKED_BANNED_BOW
        reason_codes.append(REASON_SAFETY_BANNED_BOW)
        routing = ROUTING_BASELINE_PINNED
        serving_version = baseline_version
        serving_hash = baseline_hash
        unique_lanes = sorted({d["lane_id"] for d in banned_details})
        rationale = (
            f"新版候选 v{candidate_version} 在 {banned_total} 个样本的终排中把请求推到"
            f"禁用对应弓种的靶道（{', '.join(unique_lanes)}），安全闸门否决，本组保持线上 v{baseline_version}。"
        )
    # 2) Reliable-sample gate: the novice group may still lack enough evidence.
    elif admitted < config.min_samples:
        decision = DECISION_HOLD_INSUFFICIENT_EVIDENCE
        reason_codes.append(REASON_MIN_SAMPLES)
        routing = ROUTING_BASELINE_PINNED
        serving_version = baseline_version
        serving_hash = baseline_hash
        rationale = (
            f"本组截止前仅 {admitted} 个可靠样本（要求 ≥{config.min_samples}），"
            f"证据不足以支持切换，保持线上 v{baseline_version}；晚到样本留待下次重放。"
        )
    else:
        gain_ok = mean_delta is not None and mean_delta > config.min_mean_ndcg_delta
        win_ok = win_rate >= config.min_win_rate
        if not gain_ok:
            reason_codes.append(REASON_MEAN_DELTA_NON_POSITIVE)
            rationale = (
                f"本组 {admitted} 个样本的新旧 NDCG 均值差为 "
                f"{None if mean_delta is None else round(mean_delta, 6)}，"
                f"未超过阈值 {config.min_mean_ndcg_delta}，暂不切换，保持 v{baseline_version}。"
            )
        if not win_ok:
            reason_codes.append(REASON_WIN_RATE_LOW)
            rationale = (
                rationale
                + f" 正收益样本占比 {win_rate:.2%} 低于阈值 {config.min_win_rate:.0%}。"
            )
        if gain_ok and win_ok:
            decision = DECISION_SWITCH
            routing = ROUTING_CANDIDATE
            serving_version = candidate_version
            serving_hash = candidate_hash
            rationale = (
                f"本组 {admitted} 个样本证据充分：平均 NDCG 由 "
                f"{round(mean_old or 0.0, 4)} 提升至 {round(mean_new or 0.0, 4)}"
                f"（Δ={round(mean_delta or 0.0, 6)}），正收益占比 {win_rate:.2%}，"
                f"按证据优先切换到候选 v{candidate_version}。"
            )
        else:
            decision = DECISION_HOLD_NO_POSITIVE_EVIDENCE
            routing = ROUTING_BASELINE_PINNED
            serving_version = baseline_version
            serving_hash = baseline_hash

    return GroupEvidence(
        group=group,
        label=label or group,
        admitted_samples=admitted,
        evaluable_samples=evaluable,
        min_samples_required=config.min_samples,
        late_samples_deferred=late_deferred_count,
        mean_ndcg_old=mean_old,
        mean_ndcg_new=mean_new,
        mean_ndcg_delta=mean_delta,
        win_count=win_count,
        loss_count=loss_count,
        tie_count=tie_count,
        win_rate=win_rate,
        mean_kendall_tau=mean_tau,
        order_change_rate=order_change_rate,
        banned_bow_violations=banned_total,
        banned_bow_details=banned_details,
        evidence_score=evidence_score,
        decision=decision,
        reason_codes=reason_codes,
        rationale=rationale,
        switch_order=None,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        serving_version=serving_version,
        serving_config_hash=serving_hash,
        routing=routing,
        thresholds=config.to_dict(),
    )


def rank_switch_order(groups: Sequence[GroupEvidence]) -> list[str]:
    """Order switching groups by evidence strength (strongest first).

    Tie-breaks are deterministic: larger mean delta, more samples, then group key.
    """
    switched = [g for g in groups if g.decision == DECISION_SWITCH]
    ordered = sorted(
        switched,
        key=lambda g: (
            -(g.evidence_score),
            -(g.mean_ndcg_delta if g.mean_ndcg_delta is not None else -math.inf),
            -g.admitted_samples,
            g.group,
        ),
    )
    for order, group in enumerate(ordered, start=1):
        group.switch_order = order  # GroupEvidence is a mutable audit record
    return [g.group for g in ordered]

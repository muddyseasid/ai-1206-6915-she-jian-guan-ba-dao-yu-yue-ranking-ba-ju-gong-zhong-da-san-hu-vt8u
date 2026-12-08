"""Paired old-vs-new ranking comparison: Kendall tau, top-k overlap, and NDCG snapshots."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from archery_range_rank.range_ranking_eval.contracts import EvalQueryInput, RankedItemSample
from archery_range_rank.range_ranking_eval.service import RangeRankingEvalService

from .contracts import (
    BannedBowHit,
    ReplaySample,
    RolloutDecisionConfig,
    SampleComparison,
    RankingSnapshot,
)


def kendall_tau_order(order_a: Sequence[str], order_b: Sequence[str]) -> float:
    """Kendall tau concordance over the shared lane ids of two ordered lists.

    Returns 1.0 for two identical sequences (including both empty). Pairs that
    only appear on one side are ignored; rank positions are the list indices.
    """
    if list(order_a) == list(order_b):
        return 1.0
    pos_b = {lane_id: idx for idx, lane_id in enumerate(order_b)}
    shared = [lane_id for lane_id in order_a if lane_id in pos_b]
    n = len(shared)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            a_i, a_j = i, j  # order_a positions among shared preserve original order
            b_i = pos_b[shared[i]]
            b_j = pos_b[shared[j]]
            if (b_i - b_j) * (a_i - a_j) > 0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return 0.0
    return (concordant - discordant) / total


def top_k_overlap(order_a: Sequence[str], order_b: Sequence[str], k: int) -> float:
    """Fraction of the first-k slots shared by the two rankings."""
    if k <= 0:
        return 0.0
    head_a = list(order_a)[:k]
    head_b = list(order_b)[:k]
    if not head_a and not head_b:
        return 1.0
    denom = max(1, min(k, len(head_a), len(head_b)))
    shared = len(set(head_a) & set(head_b))
    return shared / denom


def detect_banned_bow_hits(
    *,
    sample_id: str,
    group: str,
    served_items: Sequence[Mapping[str, Any]],
    sanitized_request: Mapping[str, Any],
    lane_allowed_bows: Mapping[str, Sequence[str]],
) -> tuple[BannedBowHit, ...]:
    """Return every served lane whose allowed_bows excludes the request's bow.

    Only recognized canonical bow types are enforced; OOD/unknown bows are
    rejected upstream and carry no servable ranking.
    """
    bow = str(sanitized_request.get("bow_type", ""))
    recognized = bool(sanitized_request.get("is_recognized_bow", False))
    if not recognized or bow not in ("recurve", "compound", "barebow"):
        return ()
    hits: list[BannedBowHit] = []
    for position, item in enumerate(served_items, start=1):
        lane_id = str(item["lane_id"])
        allowed = tuple(str(b) for b in lane_allowed_bows.get(lane_id, ()))
        if allowed and bow not in allowed:
            hits.append(
                BannedBowHit(
                    sample_id=sample_id,
                    group=group,
                    lane_id=lane_id,
                    request_bow=bow,
                    allowed_bows=allowed,
                    rank_position=position,
                )
            )
    return tuple(hits)


def build_ranking_snapshot(
    *,
    sample: ReplaySample,
    policy_version: int,
    config_hash: str,
    rank_result: Mapping[str, Any],
    eval_service: RangeRankingEvalService,
    cutoff_k: int,
    lane_allowed_bows: Mapping[str, Sequence[str]],
) -> RankingSnapshot:
    """Build an immutable comparison snapshot from one pipeline rank result."""
    sanitized = rank_result.get("sanitized_request", {})
    rerank = rank_result.get("maintenance_rerank", {})
    served_raw = list(rerank.get("available_lanes", []))
    served_ids = tuple(str(item["lane_id"]) for item in served_raw)
    served_items = tuple(
        RankedItemSample(
            lane_id=str(item["lane_id"]),
            distance_m=int(item.get("distance_m", 0)),
            bow_type=str(item.get("bow_type", "")),
        )
        for item in served_raw
    )

    banned_hits = detect_banned_bow_hits(
        sample_id=sample.sample_id,
        group=sample.group,
        served_items=served_raw,
        sanitized_request=sanitized,
        lane_allowed_bows=lane_allowed_bows,
    )

    relevance = sample.relevance
    ndcg: float | None = None
    mrr: float | None = None
    eval_status = "NO_RELEVANCE_LABELS"
    if relevance:
        query = EvalQueryInput(
            query_id=sample.sample_id,
            ranked_lanes=tuple(served_items[:cutoff_k]),
            relevance={str(k): float(v) for k, v in relevance.items()},
        )
        metrics = eval_service.evaluate_query(query, cutoff_k=cutoff_k)
        ndcg = metrics.ndcg_at_k
        mrr = metrics.mrr_at_k
        eval_status = metrics.status_code

    ranking = rank_result.get("ranking", {})
    return RankingSnapshot(
        policy_version=policy_version,
        config_hash=config_hash,
        served_lane_ids=served_ids,
        served_items=served_items,
        ndcg_at_k=ndcg,
        mrr_at_k=mrr,
        eval_status=eval_status,
        is_ood=bool(ranking.get("is_ood", False)),
        ood_reason=str(ranking.get("rejection_reason", "") or ""),
        banned_bow_hits=banned_hits,
    )


def compare_sample(
    sample: ReplaySample,
    old: RankingSnapshot,
    new: RankingSnapshot,
    config: RolloutDecisionConfig,
) -> SampleComparison:
    """Pair two snapshots of the same historical sample under baseline/candidate."""
    ndcg_delta: float | None = None
    if old.ndcg_at_k is not None and new.ndcg_at_k is not None:
        ndcg_delta = new.ndcg_at_k - old.ndcg_at_k
    tau = kendall_tau_order(old.served_lane_ids, new.served_lane_ids)
    overlap = top_k_overlap(old.served_lane_ids, new.served_lane_ids, config.overlap_k)
    return SampleComparison(
        sample_id=sample.sample_id,
        group=sample.group,
        arrived_at_utc=sample.arrived_at_utc,
        carried_from_queue=sample.carried_from_queue,
        old=old,
        new=new,
        ndcg_delta=ndcg_delta,
        top_k_overlap=overlap,
        kendall_tau=tau,
        order_changed=old.served_lane_ids != new.served_lane_ids,
    )

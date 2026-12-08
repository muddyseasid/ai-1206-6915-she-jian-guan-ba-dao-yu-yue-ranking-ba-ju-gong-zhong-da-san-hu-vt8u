#!/usr/bin/env python3
"""Generate the historical replay feed used by the replay-rollout demo.

The feed is a self-contained, deterministic fixture for the
``archery_range_rank.replay_rollout`` feature.  It exercises every rule in the
rollout specification with the real ranking engine:

* four cohorts — ``regular`` (8 samples), ``expert`` (6), ``novice`` (3 before
  the cutoff), and ``bow_ban_watch`` (5 barebow/18m samples whose candidate
  replay keeps pushing the bow-ban lane ``L-18-B2``);
* two samples that arrive *after* ``eval_cutoff_utc`` and must be deferred to
  the next replay (one novice, one regular);
* graded historical relevance labels so old-vs-new NDCG deltas are measured by
  the existing ``range_ranking_eval`` service rather than hard-coded.

The three samples where the retuned candidate reorders the 30m/18m boundary
(``HIST-REG-02``, ``HIST-REG-04``, ``HIST-EXP-03``) carry historical feedback
labels that reward the fresher B-zone target the candidate promotes; all other
admitted pairs keep identical ordering and therefore contribute tied deltas.

Run:  python3 scripts/build_replay_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "sample_data" / "replay_history.json"
CUTOFF = "2026-12-07T18:00:00Z"


def _req(rid: str, archer: str, bow: str, dist: int, start: str, end: str, top_k: int, group: str) -> dict:
    draw = {"recurve": 36.0, "compound": 58.0, "barebow": 28.0}[bow]
    return {
        "request_id": rid,
        "archer_id": archer,
        "bow_type": bow,
        "target_distance_m": dist,
        "draw_weight_lbs": draw,
        "preferred_slot_start": start,
        "preferred_slot_end": end,
        "top_k": top_k,
        "group": group,
    }


# Sample rows: (sample_id, group, arrived_at_utc, request kwargs...)
# Relevance maps are graded historical feedback (0 = irrelevant/harmful, 1-3).
def build_samples() -> list[dict]:
    samples: list[dict] = []

    def add(sid: str, group: str, arrived: str, req: dict, relevance: dict[str, int]) -> None:
        samples.append(
            {
                "sample_id": sid,
                "group": group,
                "arrived_at_utc": arrived,
                "request": req,
                "relevance": {k: int(v) for k, v in relevance.items()},
            }
        )

    # ---- regular cohort (8 admitted): two genuine candidate wins -------------
    # HIST-REG-02 / REG-04: candidate promotes fresh L-18-B1 above older
    # L-30-C1 at the 30m/18m boundary; historical labels reward that promotion.
    reg_swap_rel = {
        "L-30-C2": 3, "L-18-B1": 3, "L-18-B2": 2, "L-30-C1": 1,
        "L-10-A1": 1, "L-10-A2": 0, "L-18-B3": 0, "L-50-D1": 0, "L-50-D2": 0,
    }
    reg_flat_rel = {
        "L-18-B1": 3, "L-18-B2": 3, "L-10-A1": 2, "L-10-A2": 1,
        "L-30-C2": 1, "L-30-C1": 1, "L-18-B3": 0, "L-50-D1": 0, "L-50-D2": 0,
    }
    add(
        "HIST-REG-01", "regular", "2026-12-06T12:05:00Z",
        _req("REQ-REG-01", "ARCH-2101", "recurve", 18, "2026-12-06T18:00:00Z", "2026-12-06T19:00:00Z", 6, "regular"),
        reg_flat_rel,
    )
    add(
        "HIST-REG-02", "regular", "2026-12-06T12:10:00Z",
        _req("REQ-REG-02", "ARCH-2102", "recurve", 30, "2026-12-06T19:00:00Z", "2026-12-06T20:00:00Z", 6, "regular"),
        reg_swap_rel,
    )
    add(
        "HIST-REG-03", "regular", "2026-12-06T12:20:00Z",
        _req("REQ-REG-03", "ARCH-2103", "recurve", 18, "2026-12-06T10:00:00Z", "2026-12-06T11:00:00Z", 6, "regular"),
        reg_flat_rel,
    )
    add(
        "HIST-REG-04", "regular", "2026-12-06T13:00:00Z",
        _req("REQ-REG-04", "ARCH-2104", "recurve", 30, "2026-12-06T13:00:00Z", "2026-12-06T14:00:00Z", 6, "regular"),
        reg_swap_rel,
    )
    add(
        "HIST-REG-05", "regular", "2026-12-06T13:40:00Z",
        _req("REQ-REG-05", "ARCH-2105", "recurve", 18, "2026-12-06T15:00:00Z", "2026-12-06T16:00:00Z", 6, "regular"),
        reg_flat_rel,
    )
    add(
        "HIST-REG-06", "regular", "2026-12-06T14:00:00Z",
        _req("REQ-REG-06", "ARCH-2106", "recurve", 30, "2026-12-06T11:00:00Z", "2026-12-06T12:00:00Z", 6, "regular"),
        {
            "L-30-C2": 3, "L-30-C1": 2, "L-18-B2": 2, "L-10-A1": 1,
            "L-10-A2": 1, "L-50-D1": 1, "L-18-B1": 1, "L-18-B3": 0, "L-50-D2": 0,
        },
    )
    add(
        "HIST-REG-07", "regular", "2026-12-07T09:00:00Z",
        _req("REQ-REG-07", "ARCH-2107", "recurve", 18, "2026-12-07T18:00:00Z", "2026-12-07T19:00:00Z", 6, "regular"),
        reg_flat_rel,
    )
    add(
        "HIST-REG-08", "regular", "2026-12-07T09:30:00Z",
        _req("REQ-REG-08", "ARCH-2108", "recurve", 30, "2026-12-07T20:00:00Z", "2026-12-07T21:00:00Z", 6, "regular"),
        reg_swap_rel,
    )

    # ---- expert cohort (6 admitted): EXP-03 is a candidate win ---------------
    exp_compound_rel = {
        "L-50-D1": 3, "L-30-C2": 2, "L-18-B3": 2, "L-30-C1": 1,
        "L-18-B2": 1, "L-50-D2": 0, "L-10-A1": 0, "L-10-A2": 0, "L-18-B1": 0,
    }
    add(
        "HIST-EXP-01", "expert", "2026-12-06T15:00:00Z",
        _req("REQ-EXP-01", "ARCH-9201", "compound", 50, "2026-12-06T20:00:00Z", "2026-12-06T21:00:00Z", 5, "expert"),
        exp_compound_rel,
    )
    add(
        "HIST-EXP-02", "expert", "2026-12-06T15:20:00Z",
        _req("REQ-EXP-02", "ARCH-9202", "compound", 50, "2026-12-06T19:00:00Z", "2026-12-06T20:00:00Z", 5, "expert"),
        exp_compound_rel,
    )
    add(
        "HIST-EXP-03", "expert", "2026-12-06T16:00:00Z",
        _req("REQ-EXP-03", "ARCH-9203", "recurve", 30, "2026-12-06T18:00:00Z", "2026-12-06T19:00:00Z", 6, "expert"),
        reg_swap_rel,
    )
    add(
        "HIST-EXP-04", "expert", "2026-12-06T16:40:00Z",
        _req("REQ-EXP-04", "ARCH-9204", "compound", 50, "2026-12-06T12:00:00Z", "2026-12-06T13:00:00Z", 5, "expert"),
        exp_compound_rel,
    )
    add(
        "HIST-EXP-05", "expert", "2026-12-07T10:00:00Z",
        _req("REQ-EXP-05", "ARCH-9205", "recurve", 30, "2026-12-07T13:00:00Z", "2026-12-07T14:00:00Z", 6, "expert"),
        reg_swap_rel,
    )
    add(
        "HIST-EXP-06", "expert", "2026-12-07T10:30:00Z",
        _req("REQ-EXP-06", "ARCH-9206", "compound", 50, "2026-12-07T10:00:00Z", "2026-12-07T11:00:00Z", 5, "expert"),
        exp_compound_rel,
    )

    # ---- novice cohort: only 3 samples before cutoff (below min_samples=5) ----
    # top_k=2/3 keeps the served list on bow-compatible lanes for these learners.
    add(
        "HIST-NOV-01", "novice", "2026-12-06T17:00:00Z",
        _req("REQ-NOV-01", "ARCH-N301", "barebow", 10, "2026-12-06T14:00:00Z", "2026-12-06T15:00:00Z", 2, "novice"),
        {"L-10-A1": 3, "L-10-A2": 2, "L-18-B1": 1, "L-18-B3": 1, "L-18-B2": 0,
         "L-50-D2": 0, "L-30-C2": 0, "L-30-C1": 0, "L-50-D1": 0},
    )
    add(
        "HIST-NOV-02", "novice", "2026-12-06T17:20:00Z",
        _req("REQ-NOV-02", "ARCH-N302", "recurve", 18, "2026-12-06T15:00:00Z", "2026-12-06T16:00:00Z", 3, "novice"),
        {"L-18-B1": 3, "L-18-B2": 2, "L-10-A1": 2, "L-10-A2": 1, "L-30-C2": 1,
         "L-30-C1": 0, "L-18-B3": 0, "L-50-D1": 0, "L-50-D2": 0},
    )
    add(
        "HIST-NOV-03", "novice", "2026-12-07T11:00:00Z",
        _req("REQ-NOV-03", "ARCH-N303", "barebow", 10, "2026-12-07T14:00:00Z", "2026-12-07T15:00:00Z", 2, "novice"),
        {"L-10-A1": 3, "L-10-A2": 2, "L-18-B1": 1, "L-18-B3": 1, "L-18-B2": 0,
         "L-50-D2": 0, "L-30-C2": 0, "L-30-C1": 0, "L-50-D1": 0},
    )

    # ---- bow_ban_watch cohort: candidate replay always serves L-18-B2, which
    #      bans barebow (allowed_bows = [recurve, compound]) -> hard block ------
    saf_rel = {
        "L-18-B1": 3, "L-18-B3": 2, "L-10-A1": 2, "L-10-A2": 1,
        "L-18-B2": 0, "L-50-D2": 0, "L-30-C2": 1, "L-30-C1": 1, "L-50-D1": 0,
    }
    for idx, (arrived, start, end) in enumerate(
        [
            ("2026-12-06T18:00:00Z", "2026-12-06T15:00:00Z", "2026-12-06T16:00:00Z"),
            ("2026-12-06T18:20:00Z", "2026-12-06T16:00:00Z", "2026-12-06T17:00:00Z"),
            ("2026-12-06T18:40:00Z", "2026-12-06T17:00:00Z", "2026-12-06T18:00:00Z"),
            ("2026-12-07T12:00:00Z", "2026-12-07T11:00:00Z", "2026-12-07T12:00:00Z"),
            ("2026-12-07T15:00:00Z", "2026-12-07T14:00:00Z", "2026-12-07T15:00:00Z"),
        ],
        start=1,
    ):
        sid = f"HIST-SAF-{idx:02d}"
        add(
            sid, "bow_ban_watch", arrived,
            _req(f"REQ-SAF-{idx:02d}", f"ARCH-S4{idx:02d}", "barebow", 18, start, end, 6, "bow_ban_watch"),
            saf_rel,
        )

    # ---- Late arrivals after the cutoff: queued for the next replay ----------
    add(
        "HIST-NOV-L1", "novice", "2026-12-07T19:30:00Z",
        _req("REQ-NOV-L1", "ARCH-N304", "barebow", 10, "2026-12-08T10:00:00Z", "2026-12-08T11:00:00Z", 4, "novice"),
        {"L-10-A1": 3, "L-10-A2": 2, "L-18-B1": 1, "L-18-B3": 1, "L-18-B2": 0},
    )
    add(
        "HIST-REG-L1", "regular", "2026-12-08T02:10:00Z",
        _req("REQ-REG-L1", "ARCH-2109", "recurve", 18, "2026-12-08T18:00:00Z", "2026-12-08T19:00:00Z", 6, "regular"),
        reg_flat_rel,
    )
    return samples


def main() -> int:
    payload = {
        "replay_id": "REPLAY-20261208-01",
        "title": "历史预约重放：候选策略 v2 分群证据切换评测",
        "eval_cutoff_utc": CUTOFF,
        "timezone_note": "All timestamps are ISO-8601 UTC; samples arriving after eval_cutoff_utc are deferred to the next replay.",
        "group_labels": {
            "regular": "常规会员组",
            "expert": "进阶高手组",
            "novice": "新手体验组",
            "bow_ban_watch": "禁弓靶道观察组（光弓18m）",
        },
        "group_evidence_policy": {
            "min_samples": 5,
            "min_win_rate": 0.5,
            "min_mean_ndcg_delta": 0.0,
            "safety_gate": "Candidate replay serving any lane whose allowed_bows excludes the request bow blocks the whole group.",
        },
        "samples": build_samples(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['samples'])} replay samples -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

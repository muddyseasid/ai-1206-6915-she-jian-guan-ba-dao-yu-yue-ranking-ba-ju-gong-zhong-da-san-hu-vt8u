"""Tests for historical replay, evidence-based per-group rollout, receipts, and guards."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from archery_range_rank.cli import main as cli_main
from archery_range_rank.http_server import ArcheryHttpServer
from archery_range_rank.ranker_flow import ArcheryRankingPipeline
from archery_range_rank.replay_rollout import (
    DECISION_BLOCKED_BANNED_BOW,
    DECISION_HOLD_INSUFFICIENT_EVIDENCE,
    DECISION_SWITCH,
    ReplayRolloutService,
    RolloutDecisionConfig,
)
from archery_range_rank.replay_rollout.comparison import kendall_tau_order, top_k_overlap
from archery_range_rank.replay_rollout.contracts import (
    BannedBowHit,
    RankingSnapshot,
    SampleComparison,
)
from archery_range_rank.replay_rollout.decisions import build_group_evidence, rank_switch_order

REPO_ROOT = Path(__file__).resolve().parents[1]
HISTORY_FILE = REPO_ROOT / "sample_data" / "replay_history.json"
CANDIDATE_FILE = REPO_ROOT / "configs" / "replay_candidate_policy.json"


def make_snapshot(
    version: int = 1,
    ids: tuple[str, ...] = ("L-18-B1", "L-18-B2"),
    ndcg: float | None = 0.9,
    banned: tuple[BannedBowHit, ...] = (),
) -> RankingSnapshot:
    return RankingSnapshot(
        policy_version=version,
        config_hash=f"hash-v{version}",
        served_lane_ids=ids,
        served_items=(),
        ndcg_at_k=ndcg,
        mrr_at_k=ndcg,
        eval_status="OK" if ndcg is not None else "NO_RELEVANCE_LABELS",
        is_ood=False,
        ood_reason="",
        banned_bow_hits=banned,
    )


def make_comparison(
    sample_id: str = "S1",
    group: str = "g",
    delta: float | None = 0.01,
    old_ids: tuple[str, ...] = ("A", "B", "C"),
    new_ids: tuple[str, ...] = ("A", "C", "B"),
    new_banned: tuple[BannedBowHit, ...] = (),
) -> SampleComparison:
    old = make_snapshot(version=1, ids=old_ids, ndcg=0.8)
    new = make_snapshot(version=2, ids=new_ids, ndcg=(0.8 + delta if delta is not None else None),
                       banned=new_banned)
    return SampleComparison(
        sample_id=sample_id,
        group=group,
        arrived_at_utc="2026-12-06T10:00:00Z",
        carried_from_queue=False,
        old=old,
        new=new,
        ndcg_delta=delta,
        top_k_overlap=top_k_overlap(old_ids, new_ids, 6),
        kendall_tau=kendall_tau_order(old_ids, new_ids),
        order_changed=old_ids != new_ids,
    )


class TestRankingComparisonMetrics(unittest.TestCase):
    def test_kendall_tau_identical_and_reversed(self) -> None:
        self.assertEqual(kendall_tau_order(("a", "b", "c"), ("a", "b", "c")), 1.0)
        self.assertEqual(kendall_tau_order((), ()), 1.0)
        self.assertAlmostEqual(kendall_tau_order(("a", "b", "c"), ("c", "b", "a")), -1.0)

    def test_top_k_overlap(self) -> None:
        self.assertAlmostEqual(top_k_overlap(("a", "b", "c"), ("a", "b", "d"), 3), 2 / 3)
        self.assertEqual(top_k_overlap(("a",), ("a",), 6), 1.0)


class TestGroupDecisionLogic(unittest.TestCase):
    def _evidence(self, comparisons, config=None, group="novice"):
        return build_group_evidence(
            group=group,
            label=group,
            comparisons=comparisons,
            late_deferred_count=0,
            config=config or RolloutDecisionConfig(min_samples=5),
            baseline_version=1,
            baseline_hash="h1",
            candidate_version=2,
            candidate_hash="h2",
        )

    def test_sufficient_positive_evidence_switches_to_candidate(self) -> None:
        comps = [make_comparison(sample_id=f"S{i}", delta=0.02) for i in range(5)]
        ge = self._evidence(comps, group="regular")
        self.assertEqual(ge.decision, DECISION_SWITCH)
        self.assertEqual(ge.serving_version, 2)
        self.assertEqual(ge.routing, "CANDIDATE_VERSION")
        self.assertGreater(ge.evidence_score, 0.0)

    def test_small_sample_count_holds_even_with_positive_delta(self) -> None:
        comps = [make_comparison(sample_id=f"S{i}", delta=0.5) for i in range(3)]
        ge = self._evidence(comps, group="novice")
        self.assertEqual(ge.decision, DECISION_HOLD_INSUFFICIENT_EVIDENCE)
        self.assertEqual(ge.serving_version, 1)
        self.assertIn("EVIDENCE_MIN_SAMPLES_NOT_MET", ge.reason_codes)

    def test_banned_bow_safety_veto_overrides_positive_evidence(self) -> None:
        hit = BannedBowHit(
            sample_id="S1", group="watch", lane_id="L-18-B2",
            request_bow="barebow", allowed_bows=("recurve", "compound"), rank_position=5,
        )
        comps = [make_comparison(sample_id=f"S{i}", delta=0.05,
                                 new_banned=((hit,) if i == 0 else ()))
                 for i in range(6)]
        ge = self._evidence(comps, group="watch")
        self.assertEqual(ge.decision, DECISION_BLOCKED_BANNED_BOW)
        self.assertEqual(ge.serving_version, 1)
        self.assertEqual(ge.banned_bow_violations, 1)
        self.assertIn("SAFETY_BANNED_BOW_LANE_PUSHED", ge.reason_codes)

    def test_no_gain_holds(self) -> None:
        comps = [make_comparison(sample_id=f"S{i}", delta=0.0) for i in range(6)]
        ge = self._evidence(comps, group="flat")
        self.assertEqual(ge.decision, "HOLD_NO_POSITIVE_EVIDENCE")
        self.assertEqual(ge.serving_version, 1)

    def test_switch_order_ranks_strongest_first(self) -> None:
        weak = self._evidence([make_comparison(delta=0.001)] * 5, group="weak")
        strong = self._evidence([make_comparison(delta=0.1)] * 8, group="strong")
        order = rank_switch_order([weak, strong])
        self.assertEqual(order, ["strong", "weak"])
        self.assertEqual(strong.switch_order, 1)
        self.assertEqual(weak.switch_order, 2)


class TestReplayRolloutEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "replay.sqlite3"
        self.receipt_path = Path(self.tmp.name) / "receipt.json"
        self.pipeline = ArcheryRankingPipeline(db_path=self.db_path)
        self.service = ReplayRolloutService(
            self.pipeline, decision_config=RolloutDecisionConfig(min_samples=5, min_win_rate=0.5)
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run_shipped(self, **kwargs):
        return self.service.run(
            history=str(HISTORY_FILE),
            candidate_policy=str(CANDIDATE_FILE),
            receipt_path=self.receipt_path,
            replay_id="TEST-REPLAY",
            **kwargs,
        )

    def test_shipped_fixture_decides_groups_by_evidence_and_safety(self) -> None:
        receipt = self._run_shipped()
        d = receipt.to_dict()
        self.assertEqual(d["status"], "COMPLETED")
        self.assertEqual(d["baseline_edition"]["version"], 1)
        self.assertEqual(d["candidate_edition"]["version"], 2)
        self.assertEqual(d["overall"]["admitted_samples"], 22)
        self.assertGreater(d["overall"]["mean_ndcg_delta"], 0.0)  # 总体排序好转

        by_group = {g["group"]: g for g in d["groups"]}
        self.assertEqual(by_group["regular"]["decision"], DECISION_SWITCH)
        self.assertEqual(by_group["regular"]["versions"]["serving_version"], 2)
        self.assertEqual(by_group["expert"]["decision"], DECISION_SWITCH)
        self.assertEqual(by_group["expert"]["versions"]["serving_version"], 2)
        self.assertEqual(by_group["novice"]["decision"], DECISION_HOLD_INSUFFICIENT_EVIDENCE)
        self.assertEqual(by_group["novice"]["evidence"]["admitted_samples"], 3)
        self.assertEqual(by_group["novice"]["versions"]["serving_version"], 1)
        watch = by_group["bow_ban_watch"]
        self.assertEqual(watch["decision"], DECISION_BLOCKED_BANNED_BOW)
        self.assertEqual(watch["versions"]["serving_version"], 1)
        self.assertEqual(watch["evidence"]["banned_bow_violations"], 5)
        banned_lanes = {h["lane_id"] for h in watch["evidence"]["banned_bow_details"]}
        self.assertIn("L-18-B2", banned_lanes)

        self.assertEqual(d["switch_order"], ["regular", "expert"])
        self.assertEqual(d["blocked_groups"], ["bow_ban_watch"])
        self.assertEqual({s["sample_id"] for s in d["late_samples_deferred"]},
                         {"HIST-NOV-L1", "HIST-REG-L1"})
        self.assertTrue(self.receipt_path.is_file())

        # Receipt hash is self-consistent.
        on_disk = json.loads(self.receipt_path.read_text(encoding="utf-8"))
        stored_hash = on_disk.pop("receipt_sha256")
        import hashlib
        recomputed = hashlib.sha256(
            json.dumps(on_disk, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(stored_hash, recomputed)

        # Persisted assignments drive the real online ranking path per group.
        online_regular = self.pipeline.rank_request(
            {
                "request_id": "ONLINE-REG", "archer_id": "A", "bow_type": "recurve",
                "target_distance_m": 18, "preferred_slot_start": "2026-12-06T18:00:00Z",
                "preferred_slot_end": "2026-12-06T19:00:00Z", "top_k": 6,
            },
            group="regular",
        )
        self.assertEqual(online_regular["policy_version"], 2)
        self.assertEqual(online_regular["routing"]["routing_source"], "group_assignment_active")

        online_novice = self.pipeline.rank_request(
            {
                "request_id": "ONLINE-NOV", "archer_id": "N", "bow_type": "recurve",
                "target_distance_m": 18, "preferred_slot_start": "2026-12-06T15:00:00Z",
                "preferred_slot_end": "2026-12-06T16:00:00Z", "top_k": 4,
            },
            group="novice",
        )
        self.assertEqual(online_novice["policy_version"], 1)
        self.assertEqual(online_novice["routing"]["routing_source"], "group_assignment_pinned")

        online_watch = self.pipeline.rank_request(
            {
                "request_id": "ONLINE-WATCH", "archer_id": "S", "bow_type": "barebow",
                "target_distance_m": 18, "preferred_slot_start": "2026-12-06T15:00:00Z",
                "preferred_slot_end": "2026-12-06T16:00:00Z", "top_k": 6,
            },
            group="bow_ban_watch",
        )
        self.assertEqual(online_watch["policy_version"], 1)
        self.assertTrue(self.pipeline.journal_service.verify_chain().valid)

    def test_late_samples_carry_to_next_replay(self) -> None:
        hist1 = {
            "replay_id": "QUEUE-1",
            "eval_cutoff_utc": "2026-12-06T18:00:00Z",
            "samples": [
                {
                    "sample_id": "N1", "group": "novice", "arrived_at_utc": "2026-12-06T10:00:00Z",
                    "request": {"request_id": "R-N1", "archer_id": "N1", "bow_type": "recurve",
                                "target_distance_m": 18, "draw_weight_lbs": 32,
                                "preferred_slot_start": "2026-12-06T15:00:00Z",
                                "preferred_slot_end": "2026-12-06T16:00:00Z", "top_k": 4},
                    "relevance": {"L-18-B1": 3, "L-18-B2": 2},
                },
                {
                    "sample_id": "N-LATE", "group": "novice", "arrived_at_utc": "2026-12-06T20:00:00Z",
                    "request": {"request_id": "R-NL", "archer_id": "N3", "bow_type": "recurve",
                                "target_distance_m": 18, "draw_weight_lbs": 30,
                                "preferred_slot_start": "2026-12-07T10:00:00Z",
                                "preferred_slot_end": "2026-12-07T11:00:00Z", "top_k": 4},
                    "relevance": {"L-18-B1": 3, "L-18-B2": 2},
                },
            ],
        }
        candidate = dict(self.pipeline.policy_vault.get_active_edition().payload)
        candidate["policy_name"] = "queue-candidate"

        r1 = self.service.run(history=hist1, candidate_policy=candidate, run_id="QUEUE-R1")
        d1 = r1.to_dict()
        self.assertEqual([s["sample_id"] for s in d1["late_samples_deferred"]], ["N-LATE"])
        queued = self.service.store.list_queued_late_samples()
        self.assertEqual([q["sample_id"] for q in queued], ["N-LATE"])

        # Second replay: later cutoff, incremental feed without N-LATE; the queue
        # sample must be admitted and replayed as carried evidence.
        hist2 = {
            "replay_id": "QUEUE-2",
            "eval_cutoff_utc": "2026-12-07T12:00:00Z",
            "samples": [
                {
                    "sample_id": "R2", "group": "regular", "arrived_at_utc": "2026-12-07T08:00:00Z",
                    "request": {"request_id": "R-R2", "archer_id": "A2", "bow_type": "recurve",
                                "target_distance_m": 30, "draw_weight_lbs": 42,
                                "preferred_slot_start": "2026-12-07T13:00:00Z",
                                "preferred_slot_end": "2026-12-07T14:00:00Z", "top_k": 6},
                    "relevance": {"L-30-C2": 3, "L-30-C1": 2},
                },
            ],
        }
        r2 = self.service.run(history=hist2, candidate_policy=candidate, run_id="QUEUE-R2")
        d2 = r2.to_dict()
        self.assertEqual(d2["samples_carried_from_previous_queue"], ["N-LATE"])
        comp_ids = {c["sample_id"] for c in d2["sample_comparisons"]}
        self.assertIn("N-LATE", comp_ids)
        self.assertIn("R2", comp_ids)
        rows = {r["sample_id"]: r for r in self.service.store.list_late_samples()}
        self.assertEqual(rows["N-LATE"]["status"], "ADMITTED")
        self.assertEqual(rows["N-LATE"]["admitted_run_id"], "QUEUE-R2")
        self.assertEqual(self.service.store.list_queued_late_samples(), [])

    def test_concurrent_publish_voids_old_comparison_and_reevaluates(self) -> None:
        second_pipeline = ArcheryRankingPipeline(db_path=self.db_path)
        drift_payload = dict(second_pipeline.policy_vault.get_active_edition().payload)
        drift_payload["policy_name"] = "concurrent-drift-edition"
        drift_payload["temperature"] = 2.6

        hist = {
            "replay_id": "DRIFT",
            "eval_cutoff_utc": "2026-12-07T00:00:00Z",
            "samples": [
                {
                    "sample_id": "D1", "group": "regular", "arrived_at_utc": "2026-12-06T10:00:00Z",
                    "request": {"request_id": "RD1", "archer_id": "A1", "bow_type": "recurve",
                                "target_distance_m": 18, "draw_weight_lbs": 36,
                                "preferred_slot_start": "2026-12-06T18:00:00Z",
                                "preferred_slot_end": "2026-12-06T19:00:00Z", "top_k": 6},
                    "relevance": {"L-18-B1": 3, "L-18-B2": 2},
                },
                {
                    "sample_id": "D2", "group": "novice", "arrived_at_utc": "2026-12-06T11:00:00Z",
                    "request": {"request_id": "ND1", "archer_id": "N1", "bow_type": "barebow",
                                "target_distance_m": 10, "draw_weight_lbs": 28,
                                "preferred_slot_start": "2026-12-06T14:00:00Z",
                                "preferred_slot_end": "2026-12-06T15:00:00Z", "top_k": 2},
                    "relevance": {"L-10-A1": 3},
                },
            ],
        }
        candidate = dict(self.pipeline.policy_vault.get_active_edition().payload)
        candidate["policy_name"] = "drift-candidate"

        state = {"published": False}

        def hook(ctx):
            if not state["published"] and ctx["attempt_no"] == 1:
                state["published"] = True
                active = second_pipeline.policy_vault.get_active_edition()
                second_pipeline.publish_policy(
                    drift_payload, expected_version=active.version,
                    author="concurrent-operator", note="mid-replay publish",
                )

        receipt = self.service.run(
            history=hist, candidate_policy=candidate, run_id="DRIFT-RUN", after_evaluate=hook
        )
        d = receipt.to_dict()
        self.assertEqual(d["status"], "RE_EVALUATED_AFTER_BASELINE_CHANGE")
        self.assertEqual(d["attempt_count"], 2)
        self.assertEqual(len(d["voided_comparisons"]), 1)
        voided = d["voided_comparisons"][0]
        self.assertEqual(voided["reason_code"], "BASELINE_CHANGED_CONCURRENT_PUBLISH")
        self.assertEqual(voided["observed_active_version"], 3)
        # The final comparison is against the version currently live after the race.
        self.assertEqual(d["baseline_edition"]["version"], 3)
        self.assertEqual(d["baseline_edition"]["policy_name"], "concurrent-drift-edition")
        self.assertEqual(d["candidate_edition"]["version"], 2)
        active = self.pipeline.policy_vault.get_active_edition()
        self.assertEqual(active.version, 3)


class TestReplayCliAndHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "cli.sqlite3"
        self.receipt_path = Path(self.tmp.name) / "cli_receipt.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cli_replay_and_rollout_status(self) -> None:
        rc = cli_main(
            [
                "--db-path", str(self.db_path),
                "replay",
                "--history-file", str(HISTORY_FILE),
                "--candidate-policy-file", str(CANDIDATE_FILE),
                "--receipt-path", str(self.receipt_path),
                "--replay-id", "CLI-TEST",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue(self.receipt_path.is_file())
        receipt = json.loads(self.receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(receipt["switched_groups"], ["regular", "expert"])
        self.assertEqual(receipt["blocked_groups"], ["bow_ban_watch"])

        rc_status = cli_main(["--db-path", str(self.db_path), "rollout", "status"])
        self.assertEqual(rc_status, 0)

    def test_http_replay_run_and_group_routing(self) -> None:
        pipeline = ArcheryRankingPipeline(db_path=self.db_path)
        server = ArcheryHttpServer(("127.0.0.1", 0), pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps(
                {
                    "history_file": str(HISTORY_FILE),
                    "candidate_policy_file": str(CANDIDATE_FILE),
                    "receipt_path": str(self.receipt_path),
                    "replay_id": "HTTP-TEST",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/replay/run",
                data=body, headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self.assertEqual(resp.status, 200)
                receipt = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(receipt["status"], "COMPLETED")
            self.assertEqual(receipt["blocked_groups"], ["bow_ban_watch"])

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/rollout/groups", timeout=5) as resp:
                groups = json.loads(resp.read().decode("utf-8"))
            by_group = {g["group"]: g for g in groups["groups"]}
            self.assertEqual(by_group["novice"]["serving_version"], 1)
            self.assertEqual(by_group["regular"]["serving_version"], 2)

            rank_body = json.dumps(
                {
                    "request_id": "HTTP-RANK-NOV", "archer_id": "N", "bow_type": "recurve",
                    "target_distance_m": 18,
                    "preferred_slot_start": "2026-12-06T15:00:00Z",
                    "preferred_slot_end": "2026-12-06T16:00:00Z", "top_k": 4,
                    "group": "novice",
                }
            ).encode("utf-8")
            rank_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/rank/lanes",
                data=rank_body, headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(rank_req, timeout=10) as resp:
                ranked = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(ranked["policy_version"], 1)
            self.assertEqual(ranked["routing"]["group"], "novice")
        finally:
            server.shutdown()
            server.server_close()


class TestShippedArtifactContract(unittest.TestCase):
    def test_shipped_fixture_and_candidate_are_valid(self) -> None:
        history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        self.assertEqual(history["eval_cutoff_utc"], "2026-12-07T18:00:00Z")
        group_counts: dict[str, int] = {}
        for sample in history["samples"]:
            group_counts[sample["group"]] = group_counts.get(sample["group"], 0) + 1
        self.assertGreaterEqual(group_counts["regular"], 5)
        self.assertGreaterEqual(group_counts["expert"], 5)
        self.assertEqual(group_counts["novice"], 4)  # 3 before cutoff + 1 late
        self.assertEqual(group_counts["bow_ban_watch"], 5)
        late = [s for s in history["samples"] if s["arrived_at_utc"] > history["eval_cutoff_utc"]]
        self.assertEqual(len(late), 2)

        candidate = json.loads(CANDIDATE_FILE.read_text(encoding="utf-8"))
        self.assertIn("distance_quotas", candidate)
        self.assertGreater(float(candidate["temperature"]), 0.0)


if __name__ == "__main__":
    unittest.main()

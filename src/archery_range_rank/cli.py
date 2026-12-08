"""Command-line entrypoint for archery_range_rank."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from archery_range_rank.http_server import run_http_server
from archery_range_rank.range_policy_vault import StalePolicyVersionError
from archery_range_rank.ranker_flow import ArcheryRankingPipeline
from archery_range_rank.replay_rollout import (
    ReplayRolloutService,
    RolloutDecisionConfig,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _build_pipeline(args: argparse.Namespace) -> ArcheryRankingPipeline:
    return ArcheryRankingPipeline(
        db_path=args.db_path,
        policy_path=args.policy_path,
        seed_path=args.seed_path,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with demo, degraded, rank, policy, eval, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="archery_range_rank",
        description="Archery range lane ranking, diversification, and maintenance reranking CLI",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("ARCHERY_DB_PATH", "/tmp/archery_range_rank.sqlite3"),
        help="SQLite WAL file path",
    )
    parser.add_argument(
        "--policy-path",
        default=os.environ.get("ARCHERY_POLICY_PATH"),
        help="Default range policy JSON path",
    )
    parser.add_argument(
        "--seed-path",
        default=os.environ.get("ARCHERY_SEED_PATH"),
        help="Lane seed telemetry JSON path",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run clean ranking pipeline and evaluation demo")
    demo_p.add_argument(
        "--export-path",
        default=os.environ.get("ARCHERY_JOURNAL_EXPORT_PATH", "/tmp/archery_journal_snapshot.json"),
    )

    sub.add_parser("degraded", help="Run dirty inputs, OOD rejection, and zero-variance telemetry demo")

    rank_p = sub.add_parser("rank", help="Rank lanes for one reservation request")
    rank_p.add_argument("--request-file", help="Path to request JSON file")
    rank_p.add_argument("--archer-id", default="ARCH-CLI-01")
    rank_p.add_argument("--bow", default="recurve")
    rank_p.add_argument("--distance", default="18m")
    rank_p.add_argument("--draw-weight", default="34")
    rank_p.add_argument("--slot-start", default="2026-12-06T11:00:00Z")
    rank_p.add_argument("--slot-end", default="2026-12-06T12:00:00Z")
    rank_p.add_argument("--top-k", type=int, default=6)

    policy_p = sub.add_parser("policy", help="Inspect, publish, or roll back policy editions")
    policy_sub = policy_p.add_subparsers(dest="policy_action", required=True)
    policy_sub.add_parser("status", help="Show active policy edition")
    pub_p = policy_sub.add_parser("publish", help="Publish policy JSON with optimistic version check")
    pub_p.add_argument("--file", required=True, help="Policy JSON path")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--author", default="cli")
    pub_p.add_argument("--note", default="CLI publish")
    rb_p = policy_sub.add_parser("rollback", help="Roll back to target version")
    rb_p.add_argument("--target-version", type=int, required=True)
    rb_p.add_argument("--expected-version", type=int, required=True)
    rb_p.add_argument("--author", default="cli")
    rb_p.add_argument("--note", default="CLI rollback")

    eval_p = sub.add_parser("eval", help="Run offline ranking evaluation probe on dataset JSON")
    eval_p.add_argument("--file", required=True, help="Evaluation dataset JSON path")

    root = _repo_root()
    replay_p = sub.add_parser(
        "replay",
        help="Replay historical bookings through old/new policy editions and decide per-group rollout",
    )
    replay_p.add_argument(
        "--history-file",
        default=os.environ.get(
            "ARCHERY_REPLAY_HISTORY", str(root / "sample_data" / "replay_history.json")
        ),
        help="Historical replay feed JSON path (samples, arrival times, cutoff, relevance)",
    )
    replay_p.add_argument(
        "--candidate-policy-file",
        default=os.environ.get(
            "ARCHERY_REPLAY_CANDIDATE", str(root / "configs" / "replay_candidate_policy.json")
        ),
        help="Candidate policy JSON published through the existing policy publish interface",
    )
    replay_p.add_argument(
        "--receipt-path",
        default=os.environ.get(
            "ARCHERY_REPLAY_RECEIPT", str(root / "receipts" / "replay_rollout_receipt.json")
        ),
        help="Atomic JSON receipt output path",
    )
    replay_p.add_argument("--cutoff-utc", default=None, help="Override evaluation cutoff (ISO-8601 UTC)")
    replay_p.add_argument("--replay-id", default=None)
    replay_p.add_argument("--author", default="cli-replay")
    replay_p.add_argument("--note", default="CLI replay rollout")
    replay_p.add_argument("--min-samples", type=int, default=RolloutDecisionConfig.min_samples)
    replay_p.add_argument("--min-win-rate", type=float, default=RolloutDecisionConfig.min_win_rate)
    replay_p.add_argument(
        "--min-mean-ndcg-delta",
        type=float,
        default=RolloutDecisionConfig.min_mean_ndcg_delta,
    )
    replay_p.add_argument("--cutoff-k", type=int, default=RolloutDecisionConfig.cutoff_k)
    replay_p.add_argument("--max-attempts", type=int, default=3)
    replay_p.add_argument(
        "--no-apply-assignments",
        action="store_true",
        help="Emit the receipt without persisting per-group routing assignments",
    )

    rollout_p = sub.add_parser("rollout", help="Inspect persisted per-group rollout routing")
    rollout_sub = rollout_p.add_subparsers(dest="rollout_action", required=True)
    rollout_status_p = rollout_sub.add_parser("status", help="Show each group's actual serving version")
    rollout_status_p.add_argument("--limit", type=int, default=20)
    rollout_receipt_p = rollout_sub.add_parser("receipt", help="Print the latest replay receipt JSON")
    rollout_receipt_p.add_argument("--output", default=None, help="Optional path to write the receipt to")

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default=os.environ.get("ARCHERY_HOST", "0.0.0.0"))
    serve_p.add_argument("--port", type=int, default=int(os.environ.get("ARCHERY_PORT", "8000")))
    serve_p.add_argument(
        "--export-path",
        default=os.environ.get("ARCHERY_JOURNAL_EXPORT_PATH", "/tmp/archery_journal_snapshot.json"),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI command and print structured JSON output."""
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = _build_pipeline(args)

    if args.command == "demo":
        out = pipeline.run_demo(export_path=args.export_path)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        out = pipeline.run_degraded()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "rank":
        if args.request_file:
            req_data = json.loads(Path(args.request_file).read_text(encoding="utf-8"))
        else:
            req_data = {
                "archer_id": args.archer_id,
                "bow_type": args.bow,
                "target_distance_m": args.distance,
                "draw_weight_lbs": args.draw_weight,
                "preferred_slot_start": args.slot_start,
                "preferred_slot_end": args.slot_end,
                "top_k": args.top_k,
            }
        out = pipeline.rank_request(req_data)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "policy":
        try:
            if args.policy_action == "status":
                out = pipeline.policy_vault.get_active_edition().to_dict()
                print(json.dumps(out, ensure_ascii=False, indent=2))
                return 0
            if args.policy_action == "publish":
                payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
                edition, receipt = pipeline.publish_policy(
                    payload,
                    expected_version=args.expected_version,
                    author=args.author,
                    note=args.note,
                )
                print(
                    json.dumps(
                        {"edition": edition.to_dict(), "invalidation": receipt.to_dict()},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            if args.policy_action == "rollback":
                edition, receipt = pipeline.rollback_policy(
                    target_version=args.target_version,
                    expected_version=args.expected_version,
                    author=args.author,
                    note=args.note,
                )
                print(
                    json.dumps(
                        {"edition": edition.to_dict(), "invalidation": receipt.to_dict()},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
        except StalePolicyVersionError as exc:
            print(json.dumps({"error": str(exc), "code": exc.code}, ensure_ascii=False), file=sys.stderr)
            return 2

    if args.command == "eval":
        eval_payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
        report = pipeline.run_eval(eval_payload)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "replay":
        config = RolloutDecisionConfig(
            min_samples=args.min_samples,
            min_win_rate=args.min_win_rate,
            min_mean_ndcg_delta=args.min_mean_ndcg_delta,
            cutoff_k=args.cutoff_k,
        )
        service = ReplayRolloutService(pipeline, decision_config=config)
        try:
            receipt = service.run(
                history=args.history_file,
                candidate_policy=args.candidate_policy_file,
                cutoff_utc=args.cutoff_utc,
                receipt_path=args.receipt_path,
                replay_id=args.replay_id,
                author=args.author,
                note=args.note,
                apply_assignments=not args.no_apply_assignments,
                max_attempts=args.max_attempts,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {"error": str(exc), "code": getattr(exc, "code", "REPLAY_FAILED")},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 3
        payload = receipt.to_dict()
        payload["receipt_path"] = str(Path(args.receipt_path).resolve())
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "rollout":
        store = pipeline.get_rollout_store()
        if args.rollout_action == "status":
            assignments = store.list_assignments()
            editions = {e.version: e for e in pipeline.policy_vault.list_editions()}
            active = pipeline.policy_vault.get_active_edition()
            rows = []
            for item in assignments:
                edition = editions.get(int(item["policy_version"]))
                rows.append(
                    {
                        "group": item["group_key"],
                        "decision": item["decision"],
                        "routing": item["routing"],
                        "serving_version": int(item["policy_version"]),
                        "serving_config_hash": item["config_hash"],
                        "policy_name": edition.policy_name if edition else None,
                        "is_globally_active": int(item["policy_version"]) == active.version,
                        "run_id": item["run_id"],
                        "updated_at_utc": item["updated_at_utc"],
                    }
                )
            print(
                json.dumps(
                    {
                        "active_version": active.version,
                        "active_config_hash": active.config_hash,
                        "groups": rows,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.rollout_action == "receipt":
            receipt = store.latest_receipt()
            if receipt is None:
                print(json.dumps({"error": "No replay receipt found in this database"}, ensure_ascii=False), file=sys.stderr)
                return 2
            if args.output:
                Path(args.output).write_text(
                    json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
            return 0

    if args.command == "serve":
        run_http_server(args.host, args.port, pipeline, export_path=args.export_path)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

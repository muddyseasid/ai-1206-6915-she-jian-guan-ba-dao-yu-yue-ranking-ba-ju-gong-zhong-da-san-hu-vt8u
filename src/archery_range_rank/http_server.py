"""Standard-library ThreadingHTTPServer JSON API for archery_range_rank."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from archery_range_rank.bow_welford_norm import LaneTelemetry
from archery_range_rank.range_policy_vault import StalePolicyVersionError
from archery_range_rank.ranker_flow import ArcheryRankingPipeline
from archery_range_rank.replay_rollout import ReplayRolloutService, RolloutDecisionConfig

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active policy status"},
    {"method": "GET", "path": "/routes", "description": "List available JSON API routes"},
    {"method": "POST", "path": "/api/pref/prepare", "description": "Normalize archer reservation request"},
    {"method": "POST", "path": "/api/features/normalize", "description": "Welford normalization over lane telemetry"},
    {"method": "POST", "path": "/api/rank/lanes", "description": "Full ranking, diversification, maintenance filter, and journal"},
    {"method": "POST", "path": "/api/rank/batch", "description": "Batch-invariant candidate scoring with dynamic padding"},
    {"method": "GET", "path": "/api/policy/active", "description": "Inspect active policy edition"},
    {"method": "POST", "path": "/api/policy/publish", "description": "Publish new policy edition with optimistic lock"},
    {"method": "POST", "path": "/api/policy/rollback", "description": "Roll back policy edition and invalidate caches"},
    {"method": "GET", "path": "/api/journal/entries", "description": "List recent ranking ledger entries"},
    {"method": "POST", "path": "/api/journal/export", "description": "Atomically export journal snapshot to JSON"},
    {"method": "POST", "path": "/api/eval/probe", "description": "Evaluate ranking quality and diversity distribution"},
    {"method": "POST", "path": "/api/replay/run", "description": "Replay history, compare editions, decide per-group rollout, write receipt"},
    {"method": "GET", "path": "/api/rollout/groups", "description": "List per-group serving version assignments"},
    {"method": "GET", "path": "/api/replay/receipts/latest", "description": "Fetch the latest replay rollout receipt"},
)


class ArcheryHttpServer(ThreadingHTTPServer):
    """HTTP server holding a shared ArcheryRankingPipeline instance."""

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: ArcheryRankingPipeline,
        default_export_path: str = "/tmp/archery_journal_snapshot.json",
    ) -> None:
        self.pipeline = pipeline
        self.default_export_path = default_export_path
        super().__init__(server_address, ArcheryRequestHandler)


class ArcheryRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler dispatching to ArcheryRankingPipeline."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress noisy stderr logs during automated tests."""
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_hdr = self.headers.get("Content-Length", "0")
        length = int(length_hdr) if length_hdr.isdigit() else 0
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        pipeline: ArcheryRankingPipeline = self.server.pipeline  # type: ignore[attr-defined]

        try:
            if path == "/healthz":
                edition = pipeline.policy_vault.get_active_edition()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "package": "archery_range_rank",
                        "active_version": edition.version,
                        "config_hash": edition.config_hash,
                        "wal_mode": pipeline.db.journal_mode(),
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_MANIFEST)})
                return

            if path == "/api/policy/active":
                edition = pipeline.policy_vault.get_active_edition()
                self._send_json(HTTPStatus.OK, edition.to_dict())
                return

            if path == "/api/journal/entries":
                limit = int(query.get("limit", ["20"])[0])
                entries = [e.to_dict() for e in pipeline.journal_service.list_entries(limit=limit)]
                chain = pipeline.journal_service.verify_chain()
                self._send_json(
                    HTTPStatus.OK,
                    {"entries": entries, "chain": chain.to_dict()},
                )
                return

            if path == "/api/rollout/groups":
                store = pipeline.get_rollout_store()
                assignments = store.list_assignments()
                active = pipeline.policy_vault.get_active_edition()
                editions = {e.version: e for e in pipeline.policy_vault.list_editions()}
                groups = []
                for item in assignments:
                    edition = editions.get(int(item["policy_version"]))
                    groups.append(
                        {
                            "group": item["group_key"],
                            "decision": item["decision"],
                            "routing": item["routing"],
                            "serving_version": int(item["policy_version"]),
                            "config_hash": item["config_hash"],
                            "policy_name": edition.policy_name if edition else None,
                            "is_globally_active": int(item["policy_version"]) == active.version,
                            "run_id": item["run_id"],
                            "updated_at_utc": item["updated_at_utc"],
                        }
                    )
                self._send_json(
                    HTTPStatus.OK,
                    {"active_version": active.version, "active_config_hash": active.config_hash, "groups": groups},
                )
                return

            if path == "/api/replay/receipts/latest":
                receipt = pipeline.get_rollout_store().latest_receipt()
                if receipt is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "No replay receipt found"})
                    return
                self._send_json(HTTPStatus.OK, receipt)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        pipeline: ArcheryRankingPipeline = self.server.pipeline  # type: ignore[attr-defined]

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        try:
            if path == "/api/pref/prepare":
                sanitized = pipeline.pref_service.prepare(body)
                self._send_json(HTTPStatus.OK, sanitized.to_dict())
                return

            if path == "/api/features/normalize":
                lanes_raw = body.get("lanes")
                lanes = (
                    [LaneTelemetry.from_dict(item) for item in lanes_raw]
                    if isinstance(lanes_raw, list)
                    else pipeline.lanes
                )
                profile, normalized = pipeline.norm_service.fit_transform(lanes)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "profile": profile.to_dict(),
                        "normalized_lanes": [n.to_dict() for n in normalized],
                    },
                )
                return

            if path == "/api/rank/lanes":
                group = body.get("group") or body.get("cohort") or body.get("segment")
                result = pipeline.rank_request(
                    body,
                    use_cache=bool(body.get("use_cache", True)),
                    group=str(group) if group else None,
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/rank/batch":
                reqs = body.get("requests", [])
                pad_to = int(body.get("pad_to_slots", 0))
                if not isinstance(reqs, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'requests' must be a list"})
                    return
                results = pipeline.rank_batch_invariant(reqs, pad_to_slots=pad_to)
                self._send_json(HTTPStatus.OK, {"results": results})
                return

            if path == "/api/policy/publish":
                payload = body.get("payload")
                expected_version = body.get("expected_version")
                if not isinstance(payload, dict) or not isinstance(expected_version, int):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Requires 'payload' (object) and 'expected_version' (int)"},
                    )
                    return
                edition, receipt = pipeline.publish_policy(
                    payload,
                    expected_version=expected_version,
                    author=str(body.get("author", "api")),
                    note=str(body.get("note", "API publish")),
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"edition": edition.to_dict(), "invalidation": receipt.to_dict()},
                )
                return

            if path == "/api/policy/rollback":
                target_version = body.get("target_version")
                expected_version = body.get("expected_version")
                if not isinstance(target_version, int) or not isinstance(expected_version, int):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Requires integer 'target_version' and 'expected_version'"},
                    )
                    return
                edition, receipt = pipeline.rollback_policy(
                    target_version=target_version,
                    expected_version=expected_version,
                    author=str(body.get("author", "api")),
                    note=str(body.get("note", "API rollback")),
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"edition": edition.to_dict(), "invalidation": receipt.to_dict()},
                )
                return

            if path == "/api/journal/export":
                default_out = getattr(self.server, "default_export_path", "/tmp/archery_journal_snapshot.json")
                target_path = str(body.get("target_path") or default_out)
                summary = pipeline.export_journal(target_path)
                self._send_json(HTTPStatus.OK, summary.to_dict())
                return

            if path == "/api/eval/probe":
                report = pipeline.run_eval(body)
                self._send_json(HTTPStatus.OK, report.to_dict())
                return

            if path == "/api/replay/run":
                history = body.get("history")
                history_file = body.get("history_file")
                candidate_policy = body.get("candidate_policy")
                candidate_file = body.get("candidate_policy_file")
                if history is None and history_file:
                    history = str(history_file)
                if candidate_policy is None and candidate_file:
                    candidate_policy = str(candidate_file)
                if history is None or candidate_policy is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "Requires 'history' (object/path) or 'history_file', and "
                            "'candidate_policy' (object/path) or 'candidate_policy_file'"
                        },
                    )
                    return
                config_kwargs: dict[str, Any] = {}
                for field in (
                    "min_samples",
                    "cutoff_k",
                    "min_mean_ndcg_delta",
                    "min_win_rate",
                    "overlap_k",
                ):
                    if field in body:
                        config_kwargs[field] = body[field]
                config = RolloutDecisionConfig(**config_kwargs) if config_kwargs else None
                service = ReplayRolloutService(pipeline, decision_config=config)
                receipt = service.run(
                    history=history,
                    candidate_policy=candidate_policy,
                    cutoff_utc=body.get("cutoff_utc"),
                    receipt_path=body.get("receipt_path"),
                    replay_id=body.get("replay_id"),
                    author=str(body.get("author", "api-replay")),
                    note=body.get("note"),
                    apply_assignments=bool(body.get("apply_assignments", True)),
                    max_attempts=int(body.get("max_attempts", 3)),
                )
                self._send_json(HTTPStatus.OK, receipt.to_dict())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "code": exc.code,
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        except (ValueError, LookupError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def run_http_server(
    host: str,
    port: int,
    pipeline: ArcheryRankingPipeline,
    export_path: str = "/tmp/archery_journal_snapshot.json",
) -> None:
    """Start blocking ThreadingHTTPServer until interrupted."""
    server = ArcheryHttpServer((host, port), pipeline, default_export_path=export_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

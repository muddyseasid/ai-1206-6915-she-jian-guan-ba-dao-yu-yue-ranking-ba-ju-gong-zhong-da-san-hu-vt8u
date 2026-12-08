"""Loading and parsing of historical replay feeds (requests + arrival timestamps + labels)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from archery_range_rank.target_maint_rerank.service import parse_utc_iso

from .contracts import ReplayHistoryDataset, ReplaySample


def _normalize_ts(value: Any) -> str:
    """Parse an ISO-8601 timestamp and return a UTC ``...Z`` string."""
    if value is None or str(value).strip() == "":
        raise ValueError("Replay sample timestamp is required")
    dt = parse_utc_iso(str(value))
    return dt.isoformat().replace("+00:00", "Z")


def parse_history_payload(payload: dict[str, Any]) -> ReplayHistoryDataset:
    """Build a ReplayHistoryDataset from a JSON-ready history document."""
    replay_id = str(payload.get("replay_id") or "REPLAY-UNKNOWN")
    cutoff_raw = payload.get("eval_cutoff_utc") or payload.get("cutoff_utc")
    cutoff = _normalize_ts(cutoff_raw) if cutoff_raw else None

    group_labels = {
        str(k): str(v) for k, v in (payload.get("group_labels") or {}).items()
    }
    group_thresholds = {
        str(k): dict(v) for k, v in (payload.get("group_thresholds") or {}).items()
        if isinstance(v, dict)
    }

    samples: list[ReplaySample] = []
    seen_ids: set[str] = set()
    for raw in payload.get("samples", []):
        sample_id = str(raw.get("sample_id") or raw.get("request", {}).get("request_id") or "")
        if not sample_id:
            raise ValueError("Each replay sample requires sample_id")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate replay sample_id: {sample_id}")
        seen_ids.add(sample_id)
        request = raw.get("request")
        if not isinstance(request, dict):
            # Allow the sample itself to be the raw request payload.
            request = {k: v for k, v in raw.items() if k not in (
                "sample_id", "group", "arrived_at_utc", "relevance",
                "carried_from_queue",
            )}
        group = str(raw.get("group") or request.get("group") or "default")
        relevance = raw.get("relevance")
        relevance_map = (
            {str(k): float(v) for k, v in relevance.items()}
            if isinstance(relevance, dict) else None
        )
        samples.append(
            ReplaySample(
                sample_id=sample_id,
                group=group,
                arrived_at_utc=_normalize_ts(raw.get("arrived_at_utc")
                                              or raw.get("arrived_at")
                                              or raw.get("recorded_at_utc")),
                request=request,
                relevance=relevance_map,
                carried_from_queue=bool(raw.get("carried_from_queue", False)),
            )
        )

    return ReplayHistoryDataset(
        replay_id=replay_id,
        cutoff_utc=cutoff,
        samples=tuple(samples),
        group_labels=group_labels,
        group_thresholds=group_thresholds,
    )


def load_history(history: str | Path | dict[str, Any]) -> tuple[ReplayHistoryDataset, str]:
    """Load a history document from a path or dict and return (dataset, digest)."""
    if isinstance(history, (str, Path)):
        path = Path(history)
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        payload = json.loads(raw_bytes.decode("utf-8"))
        dataset = parse_history_payload(payload)
    else:
        payload = dict(history)
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        dataset = parse_history_payload(payload)
    return dataset, digest


def load_policy_payload(candidate_policy: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load a candidate policy payload from a path or dict."""
    if isinstance(candidate_policy, (str, Path)):
        return json.loads(Path(candidate_policy).read_text(encoding="utf-8"))
    return dict(candidate_policy)


def write_receipt_atomic(receipt: dict[str, Any], target_path: str | Path) -> Path:
    """Atomically write the receipt JSON via temp file + fsync + os.replace."""
    import os
    import tempfile

    out_path = Path(target_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(receipt, ensure_ascii=False, indent=2)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".replay_receipt_", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path

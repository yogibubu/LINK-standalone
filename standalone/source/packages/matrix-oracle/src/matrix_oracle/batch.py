"""Batch helpers for resumable, deterministic ORACLE manifests."""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable
from .api import OracleAnalysisRequest
import signal

from matrix_core import atomic_json_write, sha256_file

from .config import load_oracle_config

def run_batch_safe(requests: Iterable[OracleAnalysisRequest], runner, *, retries: int = 0) -> dict[str, object]:
    """Run requests with structured per-item failures and bounded retries."""
    records = []
    for request in requests:
        error = None
        result = None
        for _ in range(max(0, retries) + 1):
            try:
                result = runner(request)
                error = None
                break
            except Exception as exc:  # report boundary intentionally catches job failures
                error = {"type": type(exc).__name__, "message": str(exc)}
        records.append({"output": str(request.output), "result": result.to_dict() if result else None,
                        "error": error, "status": "FAIL" if error else "PASS"})
    return {"schema": "matrix.oracle.batch_result.v1", "count": len(records), "results": records,
            "failed": sum(record["status"] == "FAIL" for record in records)}

def pending_requests(requests: Iterable[OracleAnalysisRequest], *, resume: bool = True) -> tuple[OracleAnalysisRequest, ...]:
    jobs = tuple(requests)
    outputs = [Path(job.output).expanduser().resolve() for job in jobs]
    if len(outputs) != len(set(outputs)):
        raise ValueError("parallel ORACLE requests must have distinct output files")
    if not resume: return jobs
    def complete(job: OracleAnalysisRequest) -> bool:
        output = Path(job.output).expanduser()
        source = Path(job.source).expanduser()
        try:
            if not output.is_file() or not output.stat().st_size:
                return False
            if any(path is not None and not Path(path).is_file()
                   for path in (job.report, job.human_report, job.topology_snapshot)):
                return False
            marker = _request_marker(output)
            if marker.is_file():
                record = json.loads(marker.read_text(encoding="utf-8"))
                return (record.get("request_sha256") == batch_request_fingerprint(job)
                        and record.get("output_sha256") == sha256_file(output))
            # Older geometry-only manifests used an mtime check. With
            # electronic settings an unbound output cannot certify the job.
            return (job == OracleAnalysisRequest(job.source, job.output, source_kind=job.source_kind)
                    and load_oracle_config().source is None
                    and output.stat().st_mtime >= source.stat().st_mtime)
        except (OSError, ValueError):
            return False
    return tuple(job for job in jobs if not complete(job))


def _request_marker(output: Path) -> Path:
    return output.with_name(output.name + ".oracle-batch.json")


def batch_request_fingerprint(job: OracleAnalysisRequest) -> str:
    settings = load_oracle_config(job.config)
    profile = job.population_spin_profile
    if profile is None:
        profile = settings.population.spin_profile
    if isinstance(profile, Path):
        profile_identity = sha256_file(profile)
    elif profile is not None:
        from matrix_gfn2.spin_profile import resolve_spin_profile

        profile_identity = resolve_spin_profile(profile).to_dict()
    else:
        profile_identity = None
    payload = {
        "request": asdict(job),
        "source_sha256": sha256_file(job.source),
        "configuration": asdict(settings),
        "spin_profile": profile_identity,
    }
    return sha256(json.dumps(payload, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def record_completed_request(output: Path, request_sha256: str) -> None:
    atomic_json_write(_request_marker(output), {
        "request_sha256": request_sha256,
        "output_sha256": sha256_file(output),
    })


def write_batch_manifest(payload: dict[str, object], path: str | Path) -> Path:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(target, payload)
    return target

def checkpoint_batch(completed: Iterable[str], path: str | Path) -> Path:
    return write_batch_manifest({"schema": "matrix.oracle.batch_checkpoint.v1", "completed": list(completed)}, path)

class BatchInterrupt:
    def __init__(self): self.interrupted = False
    def __enter__(self):
        self._old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in self._old: signal.signal(sig, lambda *_: setattr(self, "interrupted", True))
        return self
    def __exit__(self, *_):
        for sig, handler in self._old.items(): signal.signal(sig, handler)

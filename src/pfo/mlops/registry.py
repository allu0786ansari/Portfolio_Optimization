"""Model registry with aliases and an append-only, hash-chained audit trail.

Models are strategy specifications plus their evidence (CPCV / backtest metrics).
Aliases ``champion`` / ``challenger`` / ``shadow`` / ``canary`` point at model
versions; the API and the paper trader resolve aliases through one code path
(``Registry.resolve``). Every change appends an audit record whose hash covers
the previous record, so a rewritten history is detectable (``verify_audit``).

MLflow 3 aliases (proposal section 13.1) mirror this when MLFLOW_TRACKING_URI is
set (``sync_mlflow``); the file registry is the source of truth so that the
staging stack, CI and Windows run without a tracking server.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

ALIASES = ("champion", "challenger", "shadow", "canary")


class _FileLock:
    """Cross-process lock (several API workers / pipelines share one registry; Windows forbids replacing an
    open file). An exclusive-create lock file with a stale timeout - no extra dependency."""

    def __init__(self, path: Path, timeout: float = 30.0, stale_s: float = 60.0) -> None:
        self.path, self.timeout, self.stale_s = path, timeout, stale_s

    def __enter__(self) -> _FileLock:
        t0 = time.time()
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_s:
                        self.path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() - t0 > self.timeout:
                    raise TimeoutError(f"registry lock {self.path} held for more than {self.timeout:.0f} s") from None
                time.sleep(0.02)

    def __exit__(self, *exc: object) -> None:
        self.path.unlink(missing_ok=True)
DEFAULT_ROOT = Path(os.getenv("PFO_REGISTRY", "artifacts/registry"))


class Registry:
    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "registry.json"
        self.audit_path = self.root / "audit.jsonl"
        self._tlock = threading.Lock()
        self._flock = _FileLock(self.root / ".lock")
        with self._locked():
            if not self.state_path.exists():
                self._write({"models": {}, "aliases": {}})

    def _locked(self) -> Any:
        reg = self

        class _Both:
            def __enter__(self) -> None:
                reg._tlock.acquire()
                try:
                    reg._flock.__enter__()
                except BaseException:
                    reg._tlock.release()
                    raise

            def __exit__(self, *exc: object) -> None:
                try:
                    reg._flock.__exit__(*exc)
                finally:
                    reg._tlock.release()

        return _Both()

    # ------------------------------------------------------------------ storage
    def _read(self) -> dict[str, Any]:
        for attempt in range(50):  # a writer may be replacing the file (Windows: sharing violation)
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except (PermissionError, json.JSONDecodeError):
                time.sleep(0.02 * (attempt + 1))
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _write(self, state: dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        for attempt in range(50):
            try:
                tmp.replace(self.state_path)
                return
            except PermissionError:  # a reader holds the file open on Windows
                time.sleep(0.02 * (attempt + 1))
        tmp.replace(self.state_path)

    def _last_hash(self) -> str:
        if not self.audit_path.exists():
            return "0" * 64
        last = ""
        with self.audit_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        return json.loads(last)["hash"] if last else "0" * 64

    def audit(self, event: str, actor: str = "system", **details: Any) -> dict[str, Any]:
        with self._locked():
            return self._audit(event, actor, **details)

    def _audit(self, event: str, actor: str = "system", **details: Any) -> dict[str, Any]:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, "actor": actor,
               "details": details, "prev": self._last_hash()}
        rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        return rec

    def audit_log(self) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        return [json.loads(x) for x in self.audit_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def verify_audit(self) -> bool:
        prev = "0" * 64
        for rec in self.audit_log():
            h = rec.pop("hash")
            if rec["prev"] != prev or hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest() != h:
                return False
            prev = h
        return True

    # ------------------------------------------------------------------ models and aliases
    def register(self, name: str, spec: dict[str, Any], evidence: dict[str, Any] | None = None,
                 actor: str = "system") -> str:
        with self._locked():
            st = self._read()
            versions = [k for k in st["models"] if k.startswith(f"{name}@v")]
            ver = f"{name}@v{len(versions) + 1}"
            st["models"][ver] = {"name": name, "spec": spec, "evidence": evidence or {}, "status": "registered",
                                 "created": time.time()}
            self._write(st)
        self.audit("register", actor, model=ver, spec=spec)
        return ver

    def ensure_champion(self, name: str, spec: dict[str, Any], evidence: dict[str, Any] | None = None,
                        actor: str = "bootstrap", reason: str = "initial champion") -> str:
        """Register ``name`` and point ``champion`` at it unless a champion exists - atomically across processes."""
        with self._locked():
            st = self._read()
            if st["aliases"].get("champion"):
                return str(st["aliases"]["champion"])
            ver = f"{name}@v{len([k for k in st['models'] if k.startswith(f'{name}@v')]) + 1}"
            st["models"][ver] = {"name": name, "spec": spec, "evidence": evidence or {}, "status": "registered",
                                 "created": time.time()}
            st["aliases"]["champion"] = ver
            self._write(st)
            self._audit("register", actor, model=ver, spec=spec)
            self._audit("alias", actor, alias="champion", old=None, new=ver, reason=reason)
        return ver

    def set_status(self, model: str, status: str, actor: str = "system", **why: Any) -> None:
        with self._locked():
            st = self._read()
            st["models"][model]["status"] = status
            self._write(st)
        self.audit(f"status:{status}", actor, model=model, **why)

    def set_alias(self, alias: str, model: str | None, actor: str = "system", **why: Any) -> None:
        if alias not in ALIASES:
            raise ValueError(f"unknown alias {alias!r}")
        with self._locked():
            st = self._read()
            if model is not None and model not in st["models"]:
                raise KeyError(model)
            old = st["aliases"].get(alias)
            if model is None:
                st["aliases"].pop(alias, None)
            else:
                st["aliases"][alias] = model
            self._write(st)
        self.audit("alias", actor, alias=alias, old=old, new=model, **why)

    def resolve(self, alias_or_model: str) -> tuple[str, dict[str, Any]]:
        st = self._read()
        model = st["aliases"].get(alias_or_model, alias_or_model)
        if model not in st["models"]:
            raise KeyError(f"no model for {alias_or_model!r}")
        return model, st["models"][model]

    def aliases(self) -> dict[str, str]:
        return dict(self._read()["aliases"])

    def models(self) -> dict[str, Any]:
        return dict(self._read()["models"])

    def sync_mlflow(self) -> bool:  # pragma: no cover - needs a tracking server
        uri = os.getenv("MLFLOW_TRACKING_URI")
        if not uri:
            return False
        try:
            from mlflow import MlflowClient

            client = MlflowClient(uri)
            for alias, model in self.aliases().items():
                name, ver = model.split("@v")
                try:
                    client.create_registered_model(name)
                except Exception:
                    pass
                client.set_registered_model_alias(name, alias, ver)
            return True
        except Exception:
            return False

"""Phase 3: Independent Memory-Only Git Repository + Off-Git SQLite Runtime Stats Store.

Implements `DeltaEngramStore` managing `memory_repo/`:
  memory_repo/
  ├── .gitignore                  # excludes runtime_stats.sqlite & SQLite WAL/SHM/journal files
  ├── manifest.json               # schema_version, model_id, layer, basis_hash, active_slots
  ├── basis/
  │   └── u_gen01.bin             # bf16 raw binary exploration basis U
  ├── slots/
  │   └── <key_hash[:2]>/
  │       ├── <key_hash>.bin      # 1 slot: k_ref (bf16) + delta_h (bf16), exact 8KB for d=2048
  │       └── <key_hash>.json     # metadata: trigger_str, policy_id, version, layer, gate_tau/scale, eval_pass_rate, hard_neg_kl, created_at
  └── runtime_stats.sqlite        # UNTRACKED by git; table slot_stats(key_hash, fire_count, last_fired_at, utility_ema, kl_penalty_ema)

Supports:
  - Commit-gated writes & atomic per-slot 8KB binary commits (no monolithic .pt blobs)
  - Sandbox branch workflow (create -> commit -> evaluate -> merge or discard)
  - Versioned replace & exact rollback via git tags/commits
  - Conflict resolution by verification score winner
  - Real `git bisect start/run/reset` automation to locate a degraded/poisoned slot in O(log N) steps
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from model_hook import DeltaEngramSlot, trigger_key_id


SCHEMA_VERSION = "delta_engram_store_v1"

GITIGNORE_CONTENT = """# Runtime dynamic statistics (must never be tracked by Git)
runtime_stats.sqlite
runtime_stats.sqlite-journal
runtime_stats.sqlite-wal
runtime_stats.sqlite-shm
*.sqlite-journal
*.wal
*.shm
"""


def find_git_executable() -> str:
    """Locate git executable on Windows/POSIX (GIT_BIN env, PATH, or standard install paths)."""
    env_git = os.environ.get("GIT_BIN")
    if env_git and os.path.isfile(env_git):
        return env_git
    found = shutil.which("git")
    if found:
        return found
    candidates = [
        r"C:\Program Files\Git\cmd\git.exe",
        r"C:\Program Files (x86)\Git\cmd\git.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Git\cmd\git.exe"),
    ]
    local_git_glob = glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\*\tools\git-*\cmd\git.exe"))
    candidates.extend(sorted(local_git_glob, reverse=True))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError("Could not locate git executable. Install Git or set GIT_BIN.")


def key_hash_hex(trigger_str: str) -> str:
    """16-char lowercase hex string of the 64-bit normalized UTF-8 trigger hash."""
    return f"{trigger_key_id(trigger_str):016x}"


def _tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    """Serialize tensor strictly as raw bfloat16 bytes (uint16 view)."""
    arr_u16 = t.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    return arr_u16.tobytes()


def _bf16_bytes_to_tensor(raw: bytes, shape: Tuple[int, ...], device: Optional[torch.device] = None) -> torch.Tensor:
    """Deserialize raw bfloat16 bytes back into float32/bfloat16 tensor."""
    arr_u16 = np.frombuffer(raw, dtype=np.uint16).copy()
    t = torch.from_numpy(arr_u16).view(torch.bfloat16).reshape(shape)
    if device is not None:
        t = t.to(device=device)
    return t


class DeltaEngramStore:
    """Memory-Only Git Repository + Off-Git SQLite Runtime Stats Manager."""

    def __init__(
        self,
        repo_dir: Path,
        model_id: str,
        layer: int,
        hidden_size: int = 2048,
        git_bin: Optional[str] = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.model_id = model_id
        self.layer = int(layer)
        self.hidden_size = int(hidden_size)
        self.git_bin = git_bin or find_git_executable()
        self.manifest_path = self.repo_dir / "manifest.json"
        self.basis_dir = self.repo_dir / "basis"
        self.slots_dir = self.repo_dir / "slots"
        self.sqlite_path = self.repo_dir / "runtime_stats.sqlite"

    # -------------------- Git Subprocess Helpers --------------------

    def git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        cmd = [self.git_bin, *args]
        proc = subprocess.run(
            cmd,
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if check and proc.returncode != 0:
            raise RuntimeError(f"Git command failed: {' '.join(cmd)}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        return proc

    def current_branch(self) -> str:
        return self.git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def head_commit(self) -> str:
        return self.git("rev-parse", "HEAD").stdout.strip()

    def status_porcelain(self) -> str:
        return self.git("status", "--porcelain").stdout.strip()

    # -------------------- Repository & SQLite Initialization --------------------

    def init_repo(self, overwrite: bool = False) -> str:
        """Initialize an independent memory-only Git repo and off-Git SQLite DB."""
        if overwrite and self.repo_dir.exists():
            # Clean directory carefully (handle read-only .git objects on Windows)
            def _rm_ro(func, path, _exc_info):
                os.chmod(path, 0o777)
                func(path)
            shutil.rmtree(self.repo_dir, onerror=_rm_ro)

        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self.basis_dir.mkdir(parents=True, exist_ok=True)
        self.slots_dir.mkdir(parents=True, exist_ok=True)

        if not (self.repo_dir / ".git").exists():
            self.git("init", "-b", "main")
            self.git("config", "user.name", "Delta-Engram Store")
            self.git("config", "user.email", "delta-engram@local")

        (self.repo_dir / ".gitignore").write_text(GITIGNORE_CONTENT, encoding="utf-8")
        if not self.manifest_path.exists():
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "model_id": self.model_id,
                "layer": self.layer,
                "hidden_size": self.hidden_size,
                "basis_file": None,
                "basis_hash": None,
                "basis_shape": None,
                "active_slots": {},
            }
            self._write_manifest(manifest)

        self._init_sqlite()
        self.git("add", ".gitignore", "manifest.json")
        if self.status_porcelain():
            self.git("commit", "-m", "init: create independent memory_repo with manifest and .gitignore")
        return self.head_commit()

    def _init_sqlite(self) -> None:
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS slot_stats (
                    key_hash TEXT PRIMARY KEY,
                    fire_count INTEGER NOT NULL DEFAULT 0,
                    last_fired_at TEXT,
                    utility_ema REAL NOT NULL DEFAULT 0.0,
                    kl_penalty_ema REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _read_manifest(self) -> Dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, manifest: Dict[str, Any]) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # -------------------- Exploration Basis Persistence --------------------

    def save_basis(self, u_basis: torch.Tensor, gen_name: str = "u_gen01.bin") -> Tuple[str, str]:
        """Save exploration basis U [d, r] as raw bf16 binary and commit."""
        raw = _tensor_to_bf16_bytes(u_basis)
        b_hash = hashlib.sha256(raw).hexdigest()[:16]
        b_path = self.basis_dir / gen_name
        b_path.write_bytes(raw)

        manifest = self._read_manifest()
        manifest["basis_file"] = f"basis/{gen_name}"
        manifest["basis_hash"] = b_hash
        manifest["basis_shape"] = list(u_basis.shape)
        self._write_manifest(manifest)

        self.git("add", f"basis/{gen_name}", "manifest.json")
        self.git("commit", "-m", f"basis: save {gen_name} (shape={list(u_basis.shape)}, sha={b_hash})")
        return b_hash, self.head_commit()

    def load_basis(self, device: Optional[torch.device] = None) -> torch.Tensor:
        manifest = self._read_manifest()
        b_path = self.repo_dir / manifest["basis_file"]
        raw = b_path.read_bytes()
        return _bf16_bytes_to_tensor(raw, tuple(manifest["basis_shape"]), device=device).float()

    # -------------------- Slot Read/Write/Commit/Replace/Rollback --------------------

    def _slot_paths(self, k_hex: str) -> Tuple[Path, Path]:
        sub = self.slots_dir / k_hex[:2]
        sub.mkdir(parents=True, exist_ok=True)
        return sub / f"{k_hex}.bin", sub / f"{k_hex}.json"

    def write_and_commit_slot(
        self,
        trigger_str: str,
        policy_id: str,
        k_ref: torch.Tensor,
        delta_h: torch.Tensor,
        gate_tau: float,
        gate_scale: float,
        eval_pass_rate: float,
        hard_neg_kl: float,
        commit_message: Optional[str] = None,
        enforce_gate: bool = True,
        min_pass_rate: float = 0.0,
        max_hard_neg_kl: float = 0.05,
        tag_before_replace: bool = True,
    ) -> Dict[str, Any]:
        """Write 1 slot (8KB bf16 .bin + .json), update manifest, and commit to Git."""
        if enforce_gate:
            if eval_pass_rate < min_pass_rate or hard_neg_kl > max_hard_neg_kl:
                raise ValueError(
                    f"Commit gate rejected {trigger_str}: pass_rate={eval_pass_rate:.3f} (< {min_pass_rate}), "
                    f"hard_neg_kl={hard_neg_kl:.5f} (> {max_hard_neg_kl})"
                )

        k_hex = key_hash_hex(trigger_str)
        bin_path, json_path = self._slot_paths(k_hex)

        version = 1
        prev_tag = None
        if json_path.exists():
            old_meta = json.loads(json_path.read_text(encoding="utf-8"))
            version = int(old_meta.get("version", 1)) + 1
            if tag_before_replace:
                prev_tag = f"pre-replace-{k_hex[:8]}-v{version - 1}"
                self.git("tag", "-f", prev_tag)

        # Pack k_ref (bf16) + delta_h (bf16) -> exact 2 * d * 2 bytes (8192 bytes for d=2048)
        assert k_ref.numel() == self.hidden_size and delta_h.numel() == self.hidden_size
        raw_bytes = _tensor_to_bf16_bytes(k_ref.reshape(-1)) + _tensor_to_bf16_bytes(delta_h.reshape(-1))
        bin_path.write_bytes(raw_bytes)

        meta = {
            "key_hash": k_hex,
            "key_id": trigger_key_id(trigger_str),
            "trigger_str": trigger_str,
            "policy_id": policy_id,
            "version": version,
            "layer": self.layer,
            "hidden_size": self.hidden_size,
            "bin_bytes": len(raw_bytes),
            "gate_tau": float(gate_tau),
            "gate_scale": float(gate_scale),
            "eval_pass_rate": float(eval_pass_rate),
            "hard_neg_kl": float(hard_neg_kl),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        manifest = self._read_manifest()
        manifest["active_slots"][k_hex] = {
            "trigger_str": trigger_str,
            "policy_id": policy_id,
            "version": version,
            "bin": f"slots/{k_hex[:2]}/{k_hex}.bin",
            "meta": f"slots/{k_hex[:2]}/{k_hex}.json",
        }
        self._write_manifest(manifest)

        rel_bin = f"slots/{k_hex[:2]}/{k_hex}.bin"
        rel_json = f"slots/{k_hex[:2]}/{k_hex}.json"
        self.git("add", rel_bin, rel_json, "manifest.json")
        msg = commit_message or f"slot({k_hex[:8]}): write {trigger_str} [{policy_id}] v{version}"
        self.git("commit", "-m", msg)
        return {
            "key_hash": k_hex,
            "version": version,
            "bin_bytes": len(raw_bytes),
            "commit": self.head_commit(),
            "prev_tag": prev_tag,
        }

    def load_slot(self, k_hex: str, device: torch.device) -> Tuple[DeltaEngramSlot, Dict[str, Any]]:
        """Load a single slot from disk into a DeltaEngramSlot tensor pair."""
        bin_path, json_path = self._slot_paths(k_hex)
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        raw = bin_path.read_bytes()
        half = self.hidden_size * 2  # bf16 = 2 bytes/elem
        assert len(raw) == 2 * half, f"Corrupted slot binary size: {len(raw)} != {2 * half}"
        k_ref = _bf16_bytes_to_tensor(raw[:half], (self.hidden_size,), device=device).float()
        delta_h = _bf16_bytes_to_tensor(raw[half:], (self.hidden_size,), device=device).float()
        slot = DeltaEngramSlot(
            key_id=int(meta["key_id"]),
            trigger_str=meta["trigger_str"],
            layer_idx=int(meta["layer"]),
            k_ref=k_ref,
            delta_h=delta_h,
        )
        return slot, meta

    def load_all_active_slots(self, device: torch.device) -> Tuple[List[DeltaEngramSlot], Dict[str, Dict[str, Any]]]:
        """Load every active slot referenced by manifest.json."""
        manifest = self._read_manifest()
        slots: List[DeltaEngramSlot] = []
        metas: Dict[str, Dict[str, Any]] = {}
        for k_hex in manifest["active_slots"]:
            slot, meta = self.load_slot(k_hex, device)
            slots.append(slot)
            metas[k_hex] = meta
        return slots, metas

    # -------------------- Branching, Rollback & Conflict Resolution --------------------

    def create_sandbox_branch(self, branch_name: str, from_ref: str = "main") -> None:
        self.git("checkout", "-B", branch_name, from_ref)

    def merge_sandbox_to_main(self, branch_name: str) -> str:
        self.git("checkout", "main")
        self.git("merge", "--no-ff", branch_name, "-m", f"merge: promote verified sandbox {branch_name}")
        return self.head_commit()

    def discard_sandbox_branch(self, branch_name: str) -> None:
        self.git("checkout", "main")
        self.git("branch", "-D", branch_name)

    def rollback_to_ref(self, ref_name: str, trigger_str: Optional[str] = None) -> str:
        """Restore either a single slot or the whole repo state from a git tag/commit and commit rollback."""
        if trigger_str is None:
            self.git("checkout", ref_name, "--", "slots", "manifest.json")
            self.git("commit", "-m", f"rollback: restore full memory state from {ref_name}")
            return self.head_commit()

        k_hex = key_hash_hex(trigger_str)
        rel_bin = f"slots/{k_hex[:2]}/{k_hex}.bin"
        rel_json = f"slots/{k_hex[:2]}/{k_hex}.json"
        self.git("checkout", ref_name, "--", rel_bin, rel_json)
        # Re-sync manifest entry with restored slot json
        meta = json.loads((self.repo_dir / rel_json).read_text(encoding="utf-8"))
        manifest = self._read_manifest()
        manifest["active_slots"][k_hex] = {
            "trigger_str": meta["trigger_str"],
            "policy_id": meta["policy_id"],
            "version": meta["version"],
            "bin": rel_bin,
            "meta": rel_json,
        }
        self._write_manifest(manifest)
        self.git("add", rel_bin, rel_json, "manifest.json")
        self.git("commit", "-m", f"rollback({k_hex[:8]}): restore {trigger_str} to {ref_name} (v{meta['version']})")
        return self.head_commit()

    def resolve_slot_conflict_by_score(
        self,
        branch_a: str,
        branch_b: str,
        trigger_str: str,
    ) -> Dict[str, Any]:
        """Resolve same-key latent conflict between two branches by verification score (utility = pass - 10*kl)."""
        k_hex = key_hash_hex(trigger_str)
        rel_json = f"slots/{k_hex[:2]}/{k_hex}.json"
        meta_a = json.loads(self.git("show", f"{branch_a}:{rel_json}").stdout)
        meta_b = json.loads(self.git("show", f"{branch_b}:{rel_json}").stdout)
        score_a = float(meta_a["eval_pass_rate"]) - 10.0 * float(meta_a["hard_neg_kl"])
        score_b = float(meta_b["eval_pass_rate"]) - 10.0 * float(meta_b["hard_neg_kl"])
        winner = branch_a if score_a >= score_b else branch_b
        self.git("checkout", "main")
        commit_hash = self.rollback_to_ref(winner, trigger_str=trigger_str)
        return {
            "trigger_str": trigger_str,
            "branch_a": branch_a,
            "score_a": round(score_a, 4),
            "branch_b": branch_b,
            "score_b": round(score_b, 4),
            "winner": winner,
            "resolved_commit": commit_hash,
        }

    # -------------------- Automated Git Bisect --------------------

    def run_git_bisect(
        self,
        good_ref: str,
        bad_ref: str,
        check_command: Sequence[str],
    ) -> Dict[str, Any]:
        """Run native `git bisect start/run/reset` to isolate a regression commit in O(log N) steps."""
        orig_branch = self.current_branch()
        try:
            self.git("bisect", "reset", check=False)
            self.git("bisect", "start", bad_ref, good_ref)
            run_proc = self.git("bisect", "run", *check_command, check=False)
            log_out = self.git("bisect", "log", check=False).stdout
            # Extract first bad commit hash from git bisect run output (handles both `bad` and `'bad'`)
            first_bad = None
            for line in run_proc.stdout.splitlines():
                if "is the first" in line and "commit" in line and "bad" in line:
                    first_bad = line.split()[0].strip()
                    break
            step_lines = [ln for ln in run_proc.stdout.splitlines() if ln.startswith("running ")]
            return {
                "returncode": run_proc.returncode,
                "first_bad_commit": first_bad,
                "bisect_steps": len(step_lines),
                "stdout": run_proc.stdout,
                "stderr": run_proc.stderr,
                "log": log_out,
            }
        finally:
            self.git("bisect", "reset", check=False)
            if orig_branch and orig_branch != "HEAD":
                self.git("checkout", orig_branch, check=False)

    # -------------------- Off-Git SQLite Runtime Statistics --------------------

    def record_slot_fire(
        self,
        key_hash: str,
        utility_obs: float,
        kl_obs: float,
        ema_alpha: float = 0.2,
    ) -> None:
        """Update fire_count, last_fired_at, utility_ema, and kl_penalty_ema in runtime_stats.sqlite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            cur = conn.execute(
                "SELECT fire_count, utility_ema, kl_penalty_ema FROM slot_stats WHERE key_hash = ?",
                (key_hash,),
            )
            row = cur.fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO slot_stats (key_hash, fire_count, last_fired_at, utility_ema, kl_penalty_ema)
                    VALUES (?, 1, ?, ?, ?)
                    """,
                    (key_hash, now_iso, float(utility_obs), float(kl_obs)),
                )
            else:
                fc, u_ema, kl_ema = row
                new_u = (1.0 - ema_alpha) * float(u_ema) + ema_alpha * float(utility_obs)
                new_kl = (1.0 - ema_alpha) * float(kl_ema) + ema_alpha * float(kl_obs)
                conn.execute(
                    """
                    UPDATE slot_stats
                    SET fire_count = ?, last_fired_at = ?, utility_ema = ?, kl_penalty_ema = ?
                    WHERE key_hash = ?
                    """,
                    (int(fc) + 1, now_iso, new_u, new_kl, key_hash),
                )
            conn.commit()
        finally:
            conn.close()

    def delete_slots_and_commit(
        self,
        trigger_strs: Sequence[str],
        commit_message: str,
        tag_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Remove specified slots from slots/ and manifest.json, commit, and optionally tag."""
        manifest = self._read_manifest()
        deleted_hashes: List[str] = []
        paths_to_stage: List[str] = ["manifest.json"]
        for tr in trigger_strs:
            k_hex = key_hash_hex(tr)
            rel_bin = f"slots/{k_hex[:2]}/{k_hex}.bin"
            rel_json = f"slots/{k_hex[:2]}/{k_hex}.json"
            for rel in (rel_bin, rel_json):
                p = self.repo_dir / rel
                if p.exists():
                    p.unlink()
                    paths_to_stage.append(rel)
            if k_hex in manifest["active_slots"]:
                del manifest["active_slots"][k_hex]
                deleted_hashes.append(k_hex)
        self._write_manifest(manifest)
        self.git("add", "-A", *paths_to_stage)
        if self.status_porcelain():
            self.git("commit", "-m", commit_message)
        commit_hash = self.head_commit()
        if tag_name:
            self.git("tag", "-f", tag_name)
        return {"deleted_hashes": deleted_hashes, "commit": commit_hash, "tag": tag_name}

    def set_slot_stats_explicit(
        self,
        key_hash: str,
        fire_count: int,
        last_fired_at: str,
        utility_ema: float,
        kl_penalty_ema: float,
    ) -> None:
        """Upsert explicit runtime statistics into off-Git runtime_stats.sqlite (for controlled GC benchmarks)."""
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            conn.execute(
                """
                INSERT INTO slot_stats (key_hash, fire_count, last_fired_at, utility_ema, kl_penalty_ema)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key_hash) DO UPDATE SET
                    fire_count = excluded.fire_count,
                    last_fired_at = excluded.last_fired_at,
                    utility_ema = excluded.utility_ema,
                    kl_penalty_ema = excluded.kl_penalty_ema
                """,
                (key_hash, int(fire_count), last_fired_at, float(utility_ema), float(kl_penalty_ema)),
            )
            conn.commit()
        finally:
            conn.close()
    def get_all_stats(self) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(str(self.sqlite_path))
        try:
            cur = conn.execute(
                "SELECT key_hash, fire_count, last_fired_at, utility_ema, kl_penalty_ema "
                "FROM slot_stats ORDER BY fire_count DESC, key_hash ASC"
            )
            cols = ["key_hash", "fire_count", "last_fired_at", "utility_ema", "kl_penalty_ema"]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            conn.close()

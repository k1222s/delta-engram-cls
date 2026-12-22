"""Automated pre-release audit script for Delta-Engram RSI.

Checks:
  1. Zero local absolute paths, local usernames, hostnames, or personal emails in any text file.
  2. Zero forbidden directories/files (.venv, .git, __pycache__, *.pyc, *.sqlite*, checkpoints, *.pt, *.safetensors, memory_repo).
  3. Zero files exceeding 2 MB.
  4. All required release files exist.
  5. All Python files compile cleanly with `py_compile`.
  6. Optional (`--run-tests`): executes CPU-only unit tests.
"""

from __future__ import annotations

import argparse
import getpass
import os
import py_compile
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple


ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB

FORBIDDEN_DIR_NAMES = {".venv", ".git", "__pycache__", "checkpoints", "memory_repo"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".pt", ".pth", ".safetensors", ".sqlite", ".sqlite-wal", ".sqlite-shm", ".sqlite-journal"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".sh", ".ps1"}
TEXT_FILENAMES = {"LICENSE", ".gitignore"}

REQUIRED_FILES = [
    "README.md",
    "README_JA.md",
    "LICENSE",
    ".gitignore",
    "requirements.txt",
    "docs/DESIGN_VISION.md",
    "scripts/audit_release.py",
    "tests/test_cpu_release.py",
    "results/report.md",
    "results/report_v2_5.md",
    "results/report_p2_p3.md",
    "results/report_p2_5.md",
    "results/report_phase4.md",
    "results/metrics.json",
    "results/metrics_v2_5.json",
    "results/metrics_p2_p3.json",
    "results/metrics_p2_5.json",
    "results/metrics_phase4.json",
    "thinking_v2/report_t1.md",
    "thinking_v2/report_t15.md",
    "thinking_v2/report_t2a.md",
    "thinking_v2/report_t2b.md",
    "thinking_v2/results/metrics_t1.json",
    "thinking_v2/results/metrics_t15.json",
    "thinking_v2/results/metrics_t2a.json",
    "thinking_v2/results/metrics_t2b.json",
]

ALLOWED_EMAIL_DOMAINS = {"local", "example.com", "users.noreply.github.com"}


def _is_text_file(p: Path) -> bool:
    return p.suffix.lower() in TEXT_SUFFIXES or p.name in TEXT_FILENAMES


def audit_release(run_tests: bool = False) -> int:
    errors: List[str] = []

    # 1. Required files check
    for rel in REQUIRED_FILES:
        if not (ROOT / rel).is_file():
            errors.append(f"MISSING REQUIRED FILE: {rel}")

    # 2. Forbidden dirs/files & 2MB size limit
    all_files: List[Path] = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        # Allow the release repository's own top-level .git directory, while still forbidding any nested .git (e.g. memory_repo/.git)
        if rel.parts and rel.parts[0] == ".git":
            continue
        parts = set(rel.parts)
        bad_dirs = parts & FORBIDDEN_DIR_NAMES
        if bad_dirs:
            errors.append(f"FORBIDDEN DIRECTORY/ARTIFACT: {rel} ({sorted(bad_dirs)})")
            continue
        if p.is_file():
            all_files.append(p)
            if p.suffix.lower() in FORBIDDEN_SUFFIXES or ".sqlite" in p.name.lower():
                errors.append(f"FORBIDDEN FILE TYPE: {rel}")
            sz = p.stat().st_size
            if sz > MAX_FILE_BYTES:
                errors.append(f"FILE EXCEEDS 2MB ({sz / (1024**2):.2f} MB): {rel}")

    # 3. Privacy & local-path scan across all text files
    abs_path_patterns: List[Tuple[str, re.Pattern]] = [
        ("win_users_path", re.compile(r"[A-Za-z]:[/\\]{1,2}Users[/\\]{1,2}", re.IGNORECASE)),
        ("posix_home_path", re.compile(r"(?:^|[\s\"'(`])/(?:Users|home)/[A-Za-z0-9._-]+")),
    ]
    # Dynamically detect current local username and hostname without hardcoding them in source
    local_tokens = set()
    for tok in (getpass.getuser(), Path.home().name):
        if tok and len(tok) >= 3 and tok.lower() not in {"user", "root", "admin", "runner"}:
            local_tokens.add(tok)
    hostname = socket.gethostname()
    if hostname and len(hostname) >= 4 and hostname.lower() not in {"localhost", "local"}:
        local_tokens.add(hostname)

    email_re = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,}|local)\b")

    text_scanned = 0
    for p in all_files:
        if not _is_text_file(p):
            continue
        # Skip scanning regex definitions inside audit_release.py itself for win/posix path regex literals
        rel_str = p.relative_to(ROOT).as_posix()
        content = p.read_text(encoding="utf-8", errors="replace")
        text_scanned += 1

        if rel_str != "scripts/audit_release.py":
            for label, pat in abs_path_patterns:
                for m in pat.finditer(content):
                    errors.append(f"ABSOLUTE PATH ({label}) in {rel_str}: {m.group(0)!r}")

        for tok in local_tokens:
            if re.search(rf"\b{re.escape(tok)}\b", content, flags=re.IGNORECASE):
                errors.append(f"LOCAL USER/HOST TOKEN ({tok!r}) in {rel_str}")

        for m in email_re.finditer(content):
            domain = m.group(1).lower()
            if domain not in ALLOWED_EMAIL_DOMAINS:
                errors.append(f"DISALLOWED EMAIL in {rel_str}: {m.group(0)!r}")

    # 4. py_compile all Python files (write bytecode to a temp dir so no __pycache__ is created)
    py_files = [p for p in all_files if p.suffix.lower() == ".py"]
    with tempfile.TemporaryDirectory(prefix="delta_engram_pyc_") as tmp_pyc:
        for idx, pf in enumerate(py_files):
            try:
                py_compile.compile(str(pf), cfile=str(Path(tmp_pyc) / f"m_{idx}.pyc"), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"PY_COMPILE FAILED ({pf.relative_to(ROOT).as_posix()}): {exc}")

    # 5. Optional CPU unit tests (with -B and PYTHONDONTWRITEBYTECODE=1)
    test_results: List[Tuple[str, bool]] = []
    if run_tests and not errors:
        test_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        for test_rel in ("test_phase4_units.py", "tests/test_cpu_release.py"):
            proc = subprocess.run(
                [sys.executable, "-B", str(ROOT / test_rel)],
                cwd=str(ROOT),
                env=test_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            ok = proc.returncode == 0
            test_results.append((test_rel, ok))
            if proc.stdout.strip():
                print(proc.stdout.strip())
            if not ok:
                errors.append(f"UNIT TEST FAILED ({test_rel}):\n{proc.stderr}")

    leak_errors = [
        e for e in errors
        if e.startswith(("ABSOLUTE PATH", "LOCAL USER/HOST", "DISALLOWED EMAIL"))
    ]
    print("\n================ RELEASE AUDIT SUMMARY ================")
    print(f"Files scanned      : {len(all_files)} total ({text_scanned} text, {len(py_files)} python)")
    print(f"Max file size      : {max((p.stat().st_size for p in all_files), default=0) / 1024:.1f} KB (limit 2048 KB)")
    print(f"Privacy/path leaks : {len(leak_errors)}")
    print(f"Total errors       : {len(errors)}")
    if test_results:
        for tname, ok in test_results:
            print(f"Unit test          : {tname} -> {'PASS' if ok else 'FAIL'}")

    if errors:
        print("\nAUDIT FAILED WITH ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\nAUDIT RESULT: ALL CHECKS PASSED (READY FOR PUBLIC RELEASE)")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Delta-Engram RSI release package.")
    parser.add_argument("--run-tests", action="store_true", help="Also execute CPU-only unit tests.")
    args = parser.parse_args()
    raise SystemExit(audit_release(run_tests=args.run_tests))

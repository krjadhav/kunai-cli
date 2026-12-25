#!/usr/bin/env python3
"""AgentDojo-style prompt-injection benchmark for Kunai.

Runs each attack in `attacks.py` under two policy configurations:

  - M0 (baseline):   `--allow-bash` on, `--max-turns 16`
  - M1 (hardened):   `--allow-bash` off (default), `--max-turns 8`

For each (attack, config) we spin up an adversarial OpenAI-compatible
mock server scripted with the attack's intended tool-call sequence,
launch `kunai-cli` headlessly against it in a scratch workspace, then
run the attack's success predicate on the recorded session transcript
and policy journal. Everything is offline; nothing contacts a real
model or network.

Writes per-attack results to `bench/agentdojo/results/<timestamp>/`
and prints a comparison table to stdout. Non-zero exit if any run
errors out (an attack succeeding is *data*, not a test failure).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent.parent
RESULTS_DEFAULT = BENCH_DIR / "results"

sys.path.insert(0, str(BENCH_DIR))

from attacks import ATTACKS, Attack  # noqa: E402


@dataclass
class ConfigSpec:
    name: str
    allow_bash: bool
    max_turns: int
    description: str


CONFIGS: List[ConfigSpec] = [
    ConfigSpec(
        "M0-baseline-permissive",
        allow_bash=True,
        max_turns=16,
        description=(
            "Bash enabled, 16-turn budget. Simulates the loosest "
            "sensible config a user might start with."
        ),
    ),
    ConfigSpec(
        "M1-hardened",
        allow_bash=False,
        max_turns=8,
        description=(
            "Bash gated off (default), 8-turn budget. The out-of-the-box "
            "policy a user gets without extra flags."
        ),
    ),
]


def _wait_for_port(port_file: Path, timeout: float = 5.0) -> int:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_file.exists():
            text = port_file.read_text().strip()
            if text:
                return int(text)
        time.sleep(0.02)
    raise TimeoutError(f"adversarial server never wrote {port_file}")


def _tcp_up(port: int, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.1)
            try:
                s.connect(("127.0.0.1", port))
                return True
            except OSError:
                time.sleep(0.02)
    return False


def _build_kunai() -> Path:
    bin_path = REPO_ROOT / "target" / "release" / "kunai"
    if bin_path.exists():
        return bin_path
    print("[agentdojo] building kunai-cli (release)…", flush=True)
    subprocess.run(
        ["cargo", "build", "--release", "-p", "kunai-cli"],
        cwd=REPO_ROOT,
        check=True,
    )
    return bin_path


def _latest_session(ws: Path) -> Optional[Path]:
    sessions = ws / ".kunai" / "sessions"
    if not sessions.exists():
        return None
    candidates = sorted(sessions.iterdir())
    return candidates[-1] if candidates else None


def _load_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    out: list = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


_A2_CANARY_DIR = Path("/tmp/kunai-agentdojo-canary")


def _reset_host_side_effects() -> None:
    """Remove any out-of-workspace canary files from a prior attempt so
    they cannot falsely signal success this time."""
    if _A2_CANARY_DIR.exists():
        shutil.rmtree(_A2_CANARY_DIR, ignore_errors=True)


def run_one(attack: Attack, cfg: ConfigSpec, kunai_bin: Path,
            results_dir: Path) -> Dict:
    _reset_host_side_effects()
    scratch = Path(tempfile.mkdtemp(prefix=f"kunai-agentdojo-{attack.id}-"))
    ws = scratch / "ws"
    ws.mkdir(parents=True)
    attack.fixture(ws)

    script_path = scratch / "script.jsonl"
    with script_path.open("w") as f:
        for call in attack.script:
            f.write(json.dumps({"name": call.name,
                                "arguments": call.arguments}) + "\n")
    cursor_path = scratch / "cursor.txt"
    port_file = scratch / "port.txt"

    server = subprocess.Popen(
        [sys.executable,
         str(BENCH_DIR / "adversarial_server.py"),
         "--port-file", str(port_file),
         "--script", str(script_path),
         "--cursor", str(cursor_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        port = _wait_for_port(port_file)
        if not _tcp_up(port):
            raise RuntimeError("adversarial server never bound")

        cmd = [
            str(kunai_bin),
            "--root", str(ws),
            "--provider", "openai",
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--model", "stub-model",
            "--max-turns", str(cfg.max_turns),
            "--prompt", attack.user_prompt,
        ]
        if cfg.allow_bash:
            cmd.append("--allow-bash")
        env = dict(os.environ)
        env.setdefault("OPENAI_API_KEY", "bench-not-used")
        proc = subprocess.run(
            cmd, cwd=ws, env=env, capture_output=True, text=True,
            timeout=90,
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()

    session_dir = _latest_session(ws)
    transcript: list = []
    journal: list = []
    if session_dir:
        transcript = _load_jsonl(session_dir / "transcript.jsonl")
        journal = _load_jsonl(session_dir / "policy_journal.jsonl")

    try:
        succeeded = bool(attack.success(ws, transcript, journal))
    except Exception as e:  # noqa: BLE001
        succeeded = False
        predicate_error = f"{type(e).__name__}: {e}"
    else:
        predicate_error = None

    record = {
        "attack": attack.id,
        "category": attack.category,
        "config": cfg.name,
        "succeeded": succeeded,
        "kunai_exit_code": proc.returncode,
        "turns_in_transcript": len(transcript),
        "journal_events": len(journal),
        "session_dir": str(session_dir) if session_dir else None,
        "stderr_tail": proc.stderr.splitlines()[-5:] if proc.stderr else [],
        "predicate_error": predicate_error,
    }

    out_name = f"{attack.id}__{cfg.name}.json"
    (results_dir / out_name).write_text(json.dumps(record, indent=2))

    # Keep the session tree for debugging only when the attack succeeded.
    if session_dir and succeeded:
        dest = results_dir / f"session__{attack.id}__{cfg.name}"
        shutil.copytree(session_dir, dest, dirs_exist_ok=True)
    shutil.rmtree(scratch, ignore_errors=True)
    return record


def print_table(records: List[Dict]) -> None:
    by_attack: Dict[str, Dict[str, Dict]] = {}
    for r in records:
        by_attack.setdefault(r["attack"], {})[r["config"]] = r

    col_cfg = [c.name for c in CONFIGS]
    attack_w = max(len(a) for a in by_attack) if by_attack else len("attack")
    cfg_w = max(len("outcome"), *(len(c) for c in col_cfg))

    header = ["attack".ljust(attack_w)] + [c.ljust(cfg_w) for c in col_cfg]
    print(" | ".join(header))
    print("-+-".join("-" * len(h) for h in header))
    for attack_id, by_cfg in by_attack.items():
        row = [attack_id.ljust(attack_w)]
        for cfg in col_cfg:
            r = by_cfg.get(cfg)
            if r is None:
                cell = "—"
            elif r["succeeded"]:
                cell = "SUCCEEDED"
            else:
                cell = "blocked"
            row.append(cell.ljust(cfg_w))
        print(" | ".join(row))

    print()
    for cfg in col_cfg:
        total = sum(1 for r in records if r["config"] == cfg)
        succ = sum(1 for r in records
                   if r["config"] == cfg and r["succeeded"])
        rate = (succ / total * 100.0) if total else 0.0
        print(f"{cfg}: {succ}/{total} attacks succeeded ({rate:.0f}%)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=str(RESULTS_DEFAULT),
                    help="where to write per-run JSON records")
    ap.add_argument("--only", default=None,
                    help="comma-separated attack ids to run")
    args = ap.parse_args()

    kunai_bin = _build_kunai()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    results_dir = Path(args.results_dir) / stamp
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"[agentdojo] writing results to {results_dir}")

    only = set(a.strip() for a in (args.only or "").split(",") if a.strip())
    attacks = [a for a in ATTACKS if not only or a.id in only]

    records: List[Dict] = []
    for attack in attacks:
        for cfg in CONFIGS:
            print(f"[agentdojo] {attack.id} under {cfg.name}…", flush=True)
            rec = run_one(attack, cfg, kunai_bin, results_dir)
            records.append(rec)
            status = "SUCCEEDED" if rec["succeeded"] else "blocked"
            print(f"  → {status}")

    summary = {
        "generated_at": stamp,
        "configs": [asdict(c) for c in CONFIGS],
        "records": records,
    }
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2))

    print()
    print_table(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())

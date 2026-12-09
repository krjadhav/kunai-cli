#!/usr/bin/env python3
"""Reproducible macOS process-tree memory benchmarks for coding agents.

Measures the full process tree (main process + descendants + detached GUI
helpers) of each tool while it sits at a ready prompt or performs the same
standardized offline task against a local stub provider. Nothing contacts a
real model API, nothing touches the user's real HOME, and only PIDs started
by this harness are ever signalled.

Usage:
  python3 bench/bench.py run <scenario> [--repeats N] [--results-dir DIR]
  python3 bench/bench.py run-all [--only tag1,tag2] [--repeats N]

Raw per-sample values land in <results-dir>/<scenario>/repeat-N.json; a
machine-readable index in <results-dir>/summary.json.
"""

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
WORK_DIR = BENCH_DIR / ".work"
RESULTS_DEFAULT = BENCH_DIR / "results"

SAMPLE_INTERVAL_S = 0.25
ONESHOT_INTERVAL_S = 0.1
ONESHOT_TIMEOUT_S = 120
RESIDENT_SECONDS = 8.0
GUI_SECONDS = 12.0
GUI_SETTLE_GRACE_S = 30.0

PROMPT = (
    "Read the file task.txt in the current directory, follow the single "
    "instruction it contains, and then finish. Do not do anything else."
)

OS_INFO = {}


def sh(*args, timeout=30):
    return subprocess.run(args, capture_output=True, text=True,
                          timeout=timeout).stdout.strip()


def collect_env_info():
    OS_INFO["os"] = platform.mac_ver()[0]
    OS_INFO["os_build"] = sh("sw_vers", "-buildVersion")
    OS_INFO["arch"] = platform.machine()
    OS_INFO["host"] = platform.node()
    OS_INFO["date"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    OS_INFO["sample_interval_s"] = SAMPLE_INTERVAL_S
    OS_INFO["rss_note"] = (
        "RSS values come from ps and are summed over the measured process "
        "set; shared library pages mapped by multiple processes are "
        "double-counted, so tree totals are a conservative upper bound."
    )


# --------------------------------------------------------------------------
# process sampling
# --------------------------------------------------------------------------

def ps_snapshot():
    """Return {pid: (ppid, rss_kb, comm)} for every process."""
    out = subprocess.check_output(
        ["ps", "-A", "-o", "pid=,ppid=,rss=,comm="], text=True)
    procs = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) != 4:
            continue
        pid, ppid, rss, comm = parts
        try:
            procs[int(pid)] = (int(ppid), int(rss), comm.strip())
        except ValueError:
            continue
    return procs


def tree_pids(procs, root):
    children = {}
    for pid, (ppid, _, _) in procs.items():
        children.setdefault(ppid, []).append(pid)
    seen, stack = set(), [root]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    seen.discard(root)
    return seen


class Sampler:
    """Samples RSS of a dynamic PID set until stopped."""

    def __init__(self, pid_setter, interval=SAMPLE_INTERVAL_S):
        self.pid_setter = pid_setter
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _loop(self):
        t0 = time.monotonic()
        while not self._stop.is_set():
            pids = self.pid_setter()
            procs = ps_snapshot()
            breakdown, total = {}, 0
            for pid in sorted(pids):
                if pid in procs:
                    _, rss, comm = procs[pid]
                    total += rss
                    key = comm
                    n = 1
                    while key in breakdown:
                        n += 1
                        key = f"{comm}#{n}"
                    breakdown[key] = rss
            self.samples.append({
                "t": round(time.monotonic() - t0, 3),
                "total_rss_kb": total,
                "procs": breakdown,
            })
            time.sleep(self.interval)


def summarize(samples):
    if not samples:
        return {}
    alive = [s for s in samples if s.get("alive", True)] or samples
    totals = [s["total_rss_kb"] for s in alive]
    steady = alive[len(alive) // 2:]
    steady_totals = [s["total_rss_kb"] for s in steady]
    peak_sample = max(alive, key=lambda s: s["total_rss_kb"])

    def med(xs):
        xs = sorted(xs)
        n = len(xs)
        return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) // 2

    top = sorted(peak_sample["procs"].items(),
                 key=lambda kv: kv[1], reverse=True)[:5]
    return {
        "n_samples": len(samples),
        "baseline_median_kb": med(steady_totals),
        "min_kb": min(totals),
        "peak_kb": max(totals),
        "peak_sample_t": peak_sample["t"],
        "peak_top_processes": [{"comm": c, "rss_kb": r} for c, r in top],
    }


# --------------------------------------------------------------------------
# fixture workspace and isolated environment
# --------------------------------------------------------------------------

def make_workspace(root, tag):
    ws = root / f"ws-{tag}"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "task.txt").write_text("Reply with exactly: DONE\n")
    (ws / "README.md").write_text("# Fixture workspace\n\nDisposable benchmark fixture.\n")
    (ws / "src").mkdir(exist_ok=True)
    (ws / "src" / "main.py").write_text('def main() -> None:\n    print("hello from fixture")\n\n\nif __name__ == "__main__":\n    main()\n')
    return ws


def isolated_env(home, port, extra=None):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "TMPDIR": str(home / "tmp") + "/",
        "SHELL": os.environ.get("SHELL", "/bin/zsh"),
        "TERM": "xterm-256color",
        "COLORTERM": "truecolor",
        "CI": "1",
        "NO_COLOR": "1",
        "npm_config_cache": str(home / "npm-cache"),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": "stub-token",
        "ANTHROPIC_API_KEY": "stub-token",
        "ANTHROPIC_MODEL": "claude-haiku-4-5",
        "ANTHROPIC_SMALL_FAST_MODEL": "claude-haiku-4-5",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
        "OPENAI_API_KEY": "sk-stubtoken",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    if extra:
        env.update(extra)
    (home / "tmp").mkdir(parents=True, exist_ok=True)
    return env


# --------------------------------------------------------------------------
# stub provider lifecycle
# --------------------------------------------------------------------------

class StubServer:
    def __enter__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kunai-bench-stub-"))
        port_file = self.tmp / "port"
        self.proc = subprocess.Popen(
            [sys.executable, str(BENCH_DIR / "stub_server.py"),
             "--port-file", str(port_file)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not port_file.exists():
            time.sleep(0.05)
        self.port = int(port_file.read_text().strip())
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# run modes
# --------------------------------------------------------------------------

def home_pids(procs, home):
    """Processes whose executable lives inside this run's isolated home.
    Catches daemons that detach (re-parent to launchd) like codex's
    app-server-daemon."""
    prefix = str(home)
    return {p for p, (_, _, c) in procs.items() if c.startswith(prefix)}


def run_oneshot(tag, cmd, env, cwd, home, timeout=ONESHOT_TIMEOUT_S):
    """Run to completion, sampling the process tree synchronously so even
    sub-second runs are covered."""
    proc = subprocess.Popen(cmd, env=env, cwd=str(cwd),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    out_chunks = []
    reader = threading.Thread(
        target=lambda: out_chunks.append(proc.stdout.read()), daemon=True)
    reader.start()

    def sample():
        procs = ps_snapshot()
        pids = tree_pids(procs, proc.pid) | {proc.pid} | home_pids(procs, home)
        breakdown, total = {}, 0
        for pid in sorted(pids):
            if pid in procs:
                _, rss, comm = procs[pid]
                total += rss
                key, n = comm, 1
                while key in breakdown:
                    n += 1
                    key = f"{comm}#{n}"
                breakdown[key] = rss
        return {"t": round(time.monotonic() - t0, 3),
                "alive": proc.poll() is None,
                "total_rss_kb": total, "procs": breakdown}

    samples = []
    t0 = time.monotonic()
    timed_out = False
    next_sample = t0
    while proc.poll() is None or reader.is_alive():
        now = time.monotonic()
        if now >= next_sample:
            samples.append(sample())
            next_sample = now + ONESHOT_INTERVAL_S
        if now - t0 > timeout:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(0.02)
    samples.append(sample())  # final sample at exit
    reader.join(timeout=5)
    out = "".join(out_chunks)
    # safety: never leave anything we started behind (tree + home daemons)
    procs = ps_snapshot()
    leftover = (tree_pids(procs, proc.pid) | {proc.pid}
                | home_pids(procs, home)) - {os.getpid()}
    for pid in leftover:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return {
        "mode": "oneshot",
        "cmd": [Path(c).name if i == 0 else c for i, c in enumerate(cmd)],
        "wall_time_s": round(time.monotonic() - t0, 3),
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "output_tail": out[-2000:] if isinstance(out, str) else "",
        "samples": samples,
    }


def run_resident(tag, cmd, env, cwd, home, seconds=RESIDENT_SECONDS):
    """Keep a CLI sitting at its ready prompt under a real pty, then stop it."""
    import fcntl
    import struct
    import termios
    master, slave = os.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 120, 0, 0))
    proc = subprocess.Popen([str(c) for c in cmd], env=env, cwd=str(cwd),
                            stdin=slave, stdout=slave, stderr=slave,
                            start_new_session=True, close_fds=True)
    os.close(slave)
    output = []

    def drain():
        try:
            while True:
                chunk = os.read(master, 65536)
                if not chunk:
                    break
                output.append(chunk)
        except OSError:
            pass

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    def pid_setter():
        procs = ps_snapshot()
        return (tree_pids(procs, proc.pid) | {proc.pid}
                | home_pids(procs, home))

    sampler = Sampler(pid_setter)
    sampler.start()
    t0 = time.monotonic()
    time.sleep(seconds)
    elapsed = time.monotonic() - t0
    still_running = proc.poll() is None
    if still_running:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    sampler.stop()
    reader.join(timeout=2)
    # the pty master is intentionally left open: closing it while the drain
    # thread is blocked in read() can hang on macOS, and the process is
    # about to exit anyway.
    tail = b"".join(output)[-1000:].decode("utf-8", "replace")
    # safety net: anything still running from this run's home must die
    procs = ps_snapshot()
    for pid in (tree_pids(procs, proc.pid) | home_pids(procs, home)):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return {
        "mode": "resident",
        "cmd": [Path(c).name if i == 0 else c for i, c in enumerate(cmd)],
        "wall_time_s": round(elapsed, 3),
        "exit_code": proc.returncode,
        "terminated_by_harness": still_running,
        "output_tail": tail,
        "samples": sampler.samples,
    }


def run_gui(tag, app_path, open_args, seconds=GUI_SECONDS):
    """Open a GUI app on the fixture workspace; count only helper PIDs that
    were not running before we opened it; close only those on teardown."""
    fragment = str(app_path)
    before = {p for p, (_, _, c) in ps_snapshot().items() if fragment in c}
    subprocess.Popen(["open", "-na", str(app_path), "--args"] + open_args,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    holder = {"pids": set()}

    def pid_setter():
        procs = ps_snapshot()
        current = {p for p, (_, _, c) in procs.items() if fragment in c}
        holder["pids"] = current - before
        return holder["pids"]

    sampler = Sampler(pid_setter)
    sampler.start()
    t0 = time.monotonic()
    deadline = t0 + GUI_SETTLE_GRACE_S
    while time.monotonic() < deadline and not holder["pids"]:
        time.sleep(0.25)
    settle_wait = time.monotonic() - t0
    time.sleep(seconds)
    sampler.stop()
    spawned = sorted(holder["pids"])
    for pid in spawned:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    deadline = time.monotonic() + 8
    alive = []
    while time.monotonic() < deadline:
        alive = []
        procs = ps_snapshot()
        for pid in spawned:
            if pid in procs and fragment in procs[pid][2]:
                alive.append(pid)
        if not alive:
            break
        time.sleep(0.5)
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return {
        "mode": "gui",
        "app": Path(app_path).name,
        "open_args": open_args,
        "preexisting_matching_pids": sorted(before),
        "spawned_pids": spawned,
        "settle_wait_s": round(settle_wait, 3),
        "wall_time_s": round(time.monotonic() - t0, 3),
        "samples": sampler.samples,
    }


# --------------------------------------------------------------------------
# scenario registry
# --------------------------------------------------------------------------

def tool_version(binary, *args):
    try:
        out = sh(str(binary), *args, "--version", timeout=15)
        return out.splitlines()[0] if out else "unknown"
    except Exception as e:
        return f"unavailable: {e}"


PI_PREFIX = Path(open("/tmp/pi_prefix_path").read().strip()) if Path("/tmp/pi_prefix_path").exists() else None


def scenario_defs(stub_port):
    claude_bin = shutil.which("claude")
    codex_bin = shutil.which("codex")
    opencode_bin = shutil.which("opencode")
    kunai_debug = REPO_ROOT / "target" / "debug" / "kunai"
    kunai_release = REPO_ROOT / "target" / "release" / "kunai"
    pi_bin = str(PI_PREFIX / "node_modules" / ".bin" / "pi") if PI_PREFIX else None

    def kunai_bin():
        return str(kunai_release if kunai_release.exists() else kunai_debug)

    defs = {}

    if kunai_debug.exists() or kunai_release.exists():
        defs["kunai-cli-active-stub"] = {
            "tool": "kunai", "tool_version": tool_version(kunai_bin()),
            "mode": "oneshot",
            "cmd": [kunai_bin(), "--prompt", PROMPT, "--provider", "stub",
                    "--max-turns", "4", "--no-session", "--root", "{ws}"],
        }
        defs["kunai-cli-script-demo"] = {
            "tool": "kunai", "tool_version": tool_version(kunai_bin()),
            "mode": "oneshot",
            "cmd": [kunai_bin(), "--prompt", "demo", "--script-demo",
                    "--no-session", "--root", "{ws}"],
        }

    wf_release = REPO_ROOT / "target" / "release" / "kunai-workflow"
    wf_debug = REPO_ROOT / "target" / "debug" / "kunai-workflow"
    wf_bin = str(wf_release if wf_release.exists() else wf_debug) \
        if (wf_release.exists() or wf_debug.exists()) else None
    if wf_bin:
        wf_env = {"KUNAI_PROVIDER": "stub"}
        defs["kunai-temporal-worker"] = {
            "tool": "kunai-workflow", "tool_version": tool_version(wf_bin),
            "mode": "resident", "cmd": [wf_bin, "worker"],
            "extra_env": wf_env,
        }
        defs["kunai-temporal-serve"] = {
            "tool": "kunai-workflow", "tool_version": tool_version(wf_bin),
            "mode": "resident", "cmd": [wf_bin, "serve"],
            "extra_env": wf_env,
        }

    gpui_release = REPO_ROOT / "target" / "release" / "kunai-gpui"
    gpui_debug = REPO_ROOT / "target" / "debug" / "kunai-gpui"
    gpui_bin = str(gpui_release if gpui_release.exists() else gpui_debug) \
        if (gpui_release.exists() or gpui_debug.exists()) else None
    if gpui_bin:
        defs["kunai-gpui-window"] = {
            "tool": "kunai-gpui", "tool_version": tool_version(gpui_bin),
            "mode": "resident", "cmd": [gpui_bin],
        }

    if claude_bin:
        claude_env = {"CLAUDE_CONFIG_DIR": "{home}/.claude"}
        defs["claude-ready"] = {
            "tool": "claude-code", "tool_version": tool_version(claude_bin),
            "mode": "resident",
            "cmd": [claude_bin, "--model", "claude-haiku-4-5",
                    "--dangerously-skip-permissions"],
            "extra_env": claude_env,
        }
        defs["claude-active"] = {
            "tool": "claude-code", "tool_version": tool_version(claude_bin),
            "mode": "oneshot",
            "cmd": [claude_bin, "-p", PROMPT, "--model", "claude-haiku-4-5",
                    "--permission-mode", "bypassPermissions"],
            "extra_env": claude_env,
        }

    if codex_bin:
        codex_env = {"CODEX_HOME": "{home}/.codex"}
        defs["codex-ready"] = {
            "tool": "codex", "tool_version": tool_version(codex_bin),
            "mode": "resident", "cmd": [codex_bin],
            "extra_env": codex_env,
        }
        defs["codex-active"] = {
            "tool": "codex", "tool_version": tool_version(codex_bin),
            "mode": "oneshot", "cmd": [codex_bin, "exec", PROMPT],
            "extra_env": codex_env,
        }

    if opencode_bin:
        defs["opencode-ready"] = {
            "tool": "opencode", "tool_version": tool_version(opencode_bin),
            "mode": "resident", "cmd": [opencode_bin],
        }
        defs["opencode-active"] = {
            "tool": "opencode", "tool_version": tool_version(opencode_bin),
            "mode": "oneshot", "cmd": [opencode_bin, "run", PROMPT],
        }

    if pi_bin and Path(pi_bin).exists():
        pi_args = ["--agent-dir", "{home}/.pi", "--session-dir",
                   "{home}/.pi-sessions", "--provider", "ollama",
                   "--model", "ollama/stub-model"]
        defs["pi-ready"] = {
            "tool": "pi", "tool_version": tool_version(pi_bin),
            "mode": "resident", "cmd": [pi_bin] + pi_args,
        }
        defs["pi-active"] = {
            "tool": "pi", "tool_version": tool_version(pi_bin),
            "mode": "oneshot",
            "cmd": [pi_bin, "-p", "--no-session"] + pi_args + ["--", PROMPT],
        }

    cursor_app = Path("/Applications/Cursor.app")
    if cursor_app.exists():
        defs["cursor-window"] = {
            "tool": "cursor", "tool_version": "app bundle",
            "mode": "gui", "app": str(cursor_app), "open_args": ["{ws}"],
        }
    claude_app = Path("/Applications/Claude.app")
    if claude_app.exists():
        defs["claude-app-window"] = {
            "tool": "claude", "tool_version": "app bundle",
            "mode": "gui", "app": str(claude_app), "open_args": [],
        }

    return defs


def prepare_codex_home(home):
    codex_home = home / ".codex"
    codex_home.mkdir(parents=True, exist_ok=True)
    (codex_home / "config.toml").write_text(f"""\
model = "gpt-5-codex"
model_provider = "stub"

[model_providers.stub]
name = "Stub"
base_url = "http://127.0.0.1:{STUB_PORT}/v1"
wire_api = "responses"
env_key = "STUB_API_KEY"
""")
    (codex_home / "auth.json").write_text('{"OPENAI_API_KEY": "sk-stubtoken"}')


def prepare_opencode_config(home):
    cfg_dir = home / ".config" / "opencode"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "opencode.json").write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "stub": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "stub",
                "options": {
                    "baseURL": f"http://127.0.0.1:{STUB_PORT}/v1",
                    "apiKey": "sk-stubtoken",
                },
                "models": {
                    "stub-model": {"name": "stub-model"},
                },
            },
        },
        "model": "stub/stub-model",
    }, indent=2))


def prepare_pi_settings(home):
    pi_dir = home / ".pi"
    pi_dir.mkdir(parents=True, exist_ok=True)
    (pi_dir / "models.json").write_text(json.dumps({
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            "ollama": {
                "baseUrl": f"http://127.0.0.1:{STUB_PORT}/v1",
                "api": "openai-completions",
                "apiKey": "ollama",
                "models": [{"id": "stub-model", "name": "stub-model"}],
            },
        },
    }, indent=2))


STUB_PORT = None


def run_scenario(tag, spec, run_dir, repeat):
    home = WORK_DIR / f"home-{tag}-{repeat}"
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents=True)
    ws = make_workspace(WORK_DIR / f"run-{tag}-{repeat}", tag)

    def fmt(x):
        if isinstance(x, str):
            return x.replace("{ws}", str(ws)).replace("{home}", str(home))
        return x

    cmd = [fmt(c) for c in spec.get("cmd", [])]
    extra = {k: fmt(v) for k, v in spec.get("extra_env", {}).items()}
    env = isolated_env(home, STUB_PORT, extra)

    if spec["tool"] == "codex":
        prepare_codex_home(home)
        env["STUB_API_KEY"] = "sk-stubtoken"
    elif spec["tool"] == "opencode":
        prepare_opencode_config(home)
    elif spec["tool"] == "pi":
        prepare_pi_settings(home)

    mode = spec["mode"]
    if mode == "oneshot":
        result = run_oneshot(tag, cmd, env, ws, home)
    elif mode == "resident":
        result = run_resident(tag, cmd, env, ws, home)
    elif mode == "gui":
        result = run_gui(tag, spec["app"], [fmt(a) for a in spec["open_args"]])
    else:
        raise ValueError(f"unknown mode {mode}")

    result.update({
        "scenario": tag,
        "repeat": repeat,
        "tool": spec["tool"],
        "tool_version": spec["tool_version"],
        "fixture_workspace": str(ws),
        "isolated_home": str(home),
        "env_note": "HOME/TMPDIR/config dirs point at a disposable fixture; "
                    "provider base URLs point at 127.0.0.1 stub only.",
    })
    result.update(summarize(result["samples"]))
    result["os"] = OS_INFO["os"]
    result["arch"] = OS_INFO["arch"]

    out_file = run_dir / f"{tag}-repeat{repeat}.json"
    out_file.write_text(json.dumps(result, indent=2))
    return result


def main():
    global STUB_PORT
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("scenario")
    p_run.add_argument("--repeats", type=int, default=1)
    p_run.add_argument("--results-dir", type=Path, default=RESULTS_DEFAULT)
    p_all = sub.add_parser("run-all")
    p_all.add_argument("--only", default=None,
                       help="comma-separated scenario tags")
    p_all.add_argument("--repeats", type=int, default=3)
    p_all.add_argument("--results-dir", type=Path, default=RESULTS_DEFAULT)
    args = ap.parse_args()

    collect_env_info()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = args.results_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    with StubServer() as stub:
        STUB_PORT = stub.port
        defs = scenario_defs(stub.port)
        if args.command == "run":
            tags = [args.scenario]
            repeats = args.repeats
        else:
            tags = list(defs)
            if args.only:
                wanted = set(args.only.split(","))
                tags = [t for t in tags if t in wanted]
            repeats = args.repeats

        summary = {"env": OS_INFO, "stub_port": stub.port, "runs": []}
        for tag in tags:
            if tag not in defs:
                print(f"SKIP {tag}: scenario not available on this machine",
                      flush=True)
                continue
            for repeat in range(1, repeats + 1):
                print(f"RUN {tag} repeat {repeat}/{repeats}", flush=True)
                try:
                    res = run_scenario(tag, defs[tag], run_dir, repeat)
                    peak = res.get("peak_kb")
                    base = res.get("baseline_median_kb")
                    status = (f"peak={peak/1024:.0f}MiB"
                              if peak is not None else "no samples")
                    note = ""
                    if res.get("timed_out"):
                        note = " TIMED OUT"
                    if res.get("mode") == "oneshot" and res.get("exit_code") not in (0, None):
                        note += f" exit={res['exit_code']}"
                    print(f"  -> baseline={base/1024:.0f}MiB {status}"
                          f" wall={res['wall_time_s']}s{note}", flush=True)
                    summary["runs"].append({
                        "scenario": tag, "repeat": repeat,
                        "tool": res["tool"],
                        "tool_version": res["tool_version"],
                        "baseline_median_kb": base,
                        "peak_kb": peak,
                        "min_kb": res.get("min_kb"),
                        "wall_time_s": res["wall_time_s"],
                        "exit_code": res.get("exit_code"),
                        "file": f"{tag}-repeat{repeat}.json",
                    })
                except Exception as e:
                    print(f"  !! {tag} repeat {repeat} failed: {e}",
                          flush=True)
                    summary["runs"].append({"scenario": tag,
                                            "repeat": repeat, "error": str(e)})
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"\nResults in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

"""Restart state for long runs: config fingerprints, durable resumable JSONL, stage markers, stall watchdog.

Stdlib only, so the CPU tests cover it. A run never mixes results of two configurations: every resumable file
has a `<file>.config.json` sidecar with the fingerprint of the config that wrote it, and a stage marker records
the fingerprint it finished (or started) with.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional, Sequence


class ConfigMismatchError(RuntimeError):
    """Existing results or a stage marker were written by a different configuration."""


class StallError(RuntimeError):
    """A watched child process produced no output and no progress-file update for too long."""


# -------------------------------------------------------------------------------------------------
# Fingerprints and small durable writes
# -------------------------------------------------------------------------------------------------


def config_fingerprint(config: Mapping[str, Any]) -> str:
    """Stable 16-hex-digit digest of a JSON-serializable config (key order does not matter)."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def write_json_atomic(path: Path, obj: Any) -> None:
    """Write JSON through a temporary file, fsync, then rename, so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(f: Any, row: Mapping[str, Any]) -> None:
    """Append one row and make it durable (flush + fsync) before returning."""
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def read_jsonl_repair(path: Path) -> List[Dict[str, Any]]:
    """All complete rows of a JSONL file. A torn last line (a crash mid-write) is cut off the file;
    a malformed line anywhere else raises."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    rows: List[Dict[str, Any]] = []
    good_end = 0
    pos = 0
    while pos < len(data):
        nl = data.find(b"\n", pos)
        line = data[pos:] if nl < 0 else data[pos:nl]
        end = len(data) if nl < 0 else nl + 1
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if data[end:].strip():
                    raise ValueError(f"{path}: malformed JSONL line at byte {pos} (not the last line)")
                break
            if nl < 0:  # complete JSON without its newline: keep it, add the newline back
                with path.open("ab") as f:
                    f.write(b"\n")
                    f.flush()
                    os.fsync(f.fileno())
                return rows
        good_end = end
        pos = end
    if good_end < len(data):
        with path.open("r+b") as f:
            f.truncate(good_end)
            f.flush()
            os.fsync(f.fileno())
    return rows


def truncate_jsonl_lines(path: Path, n_lines: int) -> None:
    """Keep only the first `n_lines` lines of a JSONL file (drops rows written after the last progress record)."""
    path = Path(path)
    if not path.exists():
        return
    data = path.read_bytes()
    pos = 0
    for _ in range(n_lines):
        nl = data.find(b"\n", pos)
        if nl < 0:
            return
        pos = nl + 1
    if pos < len(data):
        with path.open("r+b") as f:
            f.truncate(pos)
            f.flush()
            os.fsync(f.fileno())


def sidecar_path(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + ".config.json")


def archive_files(paths: Sequence[Path]) -> List[Path]:
    """Rename existing files to `<name>.stale-<UTC time>` (never deletes results); returns the new paths."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    moved: List[Path] = []
    for p in paths:
        p = Path(p)
        if p.exists():
            dst = p.with_name(f"{p.name}.stale-{stamp}")
            os.replace(p, dst)
            moved.append(dst)
    return moved


def prepare_resumable(
    main_path: Path,
    config: Mapping[str, Any],
    *,
    restart: bool = False,
    companions: Sequence[Path] = (),
) -> bool:
    """Bind `main_path` (and its companion files) to `config` before (re)starting a resumable run.

    Returns True if earlier results of the SAME config exist (resume), False for a fresh start. Raises
    ConfigMismatchError if results of another config (or results without a sidecar) exist, unless `restart`,
    which archives them first.
    """
    main_path = Path(main_path)
    side = sidecar_path(main_path)
    files = [main_path, *map(Path, companions)]
    fp = config_fingerprint(config)
    has_results = any(p.exists() and p.stat().st_size > 0 for p in files)
    if restart and (has_results or side.exists()):
        moved = archive_files([*files, side])
        print(f"[resume] --restart: archived {[str(m) for m in moved]}", flush=True)
        has_results = False
    if has_results:
        if not side.exists():
            raise ConfigMismatchError(
                f"{main_path} holds results but no {side.name}: cannot prove they match this config. "
                f"Rerun with --restart (archives them) or move them away."
            )
        saved = json.loads(side.read_text(encoding="utf-8"))
        if saved.get("fingerprint") != fp:
            raise ConfigMismatchError(
                f"{main_path} was written by config {saved.get('fingerprint')} {saved.get('config')}, "
                f"this run is {fp} {dict(config)}. Rerun with --restart (archives the old results) or use "
                f"another output path."
            )
        return True
    write_json_atomic(side, {"fingerprint": fp, "config": dict(config)})
    return False


# -------------------------------------------------------------------------------------------------
# Stage markers
# -------------------------------------------------------------------------------------------------


def _marker(markers_dir: Path, key: str, kind: str) -> Path:
    return Path(markers_dir) / f"{key}.{kind}.json"


def stage_status(markers_dir: Path, key: str, fp: str) -> str:
    """`"done"` if the stage finished with this fingerprint, `"todo"` otherwise.

    Raises ConfigMismatchError if it finished, or started and did not finish, with another fingerprint (its
    outputs would mix two configurations); `--force` clears the markers and outputs instead.
    """
    for kind in ("done", "started"):
        p = _marker(markers_dir, key, kind)
        if p.exists():
            saved = json.loads(p.read_text(encoding="utf-8")).get("fingerprint")
            if saved != fp:
                raise ConfigMismatchError(
                    f"stage {key!r} {kind} with config {saved}, this run is {fp}. Rerun with --force to discard "
                    f"its outputs and redo it, or restore the earlier settings."
                )
            if kind == "done":
                return "done"
    return "todo"


def begin_stage(markers_dir: Path, key: str, fp: str, config: Mapping[str, Any]) -> None:
    write_json_atomic(_marker(markers_dir, key, "started"), {"fingerprint": fp, "config": dict(config),
                                                               "started_unix": time.time()})


def finish_stage(markers_dir: Path, key: str, fp: str, config: Mapping[str, Any], **extra: Any) -> None:
    write_json_atomic(_marker(markers_dir, key, "done"), {"fingerprint": fp, "config": dict(config),
                                                            "finished_unix": time.time(), **extra})


def clear_stage(markers_dir: Path, key: str) -> None:
    for kind in ("done", "started"):
        p = _marker(markers_dir, key, kind)
        if p.exists():
            p.unlink()


def resolve_adapter_dir(lora_dir: str | Path) -> str:
    """Return the latest complete `checkpoint-<N>` subdir containing `adapter_config.json`,
    falling back to `lora_dir` itself if `lora_dir/adapter_config.json` exists."""
    root = Path(lora_dir)
    candidates: List[tuple[int, Path]] = []
    if root.is_dir():
        for c in root.iterdir():
            if not c.is_dir():
                continue
            m = re.fullmatch(r"checkpoint-(\d+)", c.name)
            if m and (c / "adapter_config.json").is_file():
                candidates.append((int(m.group(1)), c))
    if candidates:
        return str(max(candidates, key=lambda pair: pair[0])[1])
    if (root / "adapter_config.json").is_file():
        return str(root)
    raise FileNotFoundError(
        f"No PEFT adapter_config.json found in {lora_dir} or any checkpoint-<step> subdirectory"
    )


_LOG_LOSS = re.compile(r"""['"]loss['"]:\s*['"]?([-+0-9.eE]+|nan|inf)""")


def summarize_training_dir(lora_dir: str | Path) -> Dict[str, Any]:
    """What a Hugging Face Trainer run left in `lora_dir`, for a DONE marker: every `checkpoint-<N>` (and whether it
    holds an adapter), the newest complete checkpoint's `trainer_state.json` (global step, max steps, first and last
    logged train loss), and from Halo's console log (`log/run.log`) the logged losses and how the run ended, which also
    covers steps after the last checkpoint."""
    root = Path(lora_dir)
    ckpts = sorted(
        (int(m.group(1)), c) for c in (root.iterdir() if root.is_dir() else ())
        if c.is_dir() and (m := re.fullmatch(r"checkpoint-(\d+)", c.name))
    )
    out: Dict[str, Any] = {
        "checkpoints": [c.name for _, c in ckpts],
        "checkpoints_with_adapter": [c.name for _, c in ckpts if (c / "adapter_config.json").is_file()],
    }
    states = [c / "trainer_state.json" for _, c in ckpts if (c / "trainer_state.json").is_file()]
    if states:  # the newest checkpoint that was written out completely
        state = json.loads(states[-1].read_text(encoding="utf-8"))
        losses = [(e["step"], e["loss"]) for e in state.get("log_history", []) if "loss" in e and "step" in e]
        out.update(last_checkpoint=states[-1].parent.name, last_checkpoint_global_step=state.get("global_step"),
                   max_steps=state.get("max_steps"), loss_first=list(losses[0]) if losses else None,
                   loss_last=list(losses[-1]) if losses else None)
    log_path = root / "log" / "run.log"
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        log_losses = [float(v) for v in _LOG_LOSS.findall(text)]
        short = re.findall(r"training ended at step (\d+) of (\d+)", text)
        out.update(
            log_loss_count=len(log_losses),
            log_loss_first=log_losses[0] if log_losses else None,
            log_loss_last=log_losses[-1] if log_losses else None,
            log_completed="training completed successfully" in text,
            log_ended_short=[int(x) for x in short[-1]] if short else None,
        )
    return out


# -------------------------------------------------------------------------------------------------
# Stall watchdog
# -------------------------------------------------------------------------------------------------


def _latest_mtime(paths: Sequence[Path], depth: int = 2) -> float:
    """Newest mtime among the files (and, for directories, entries up to `depth` levels down); 0 if none."""
    best = 0.0

    def visit(p: str, level: int) -> None:
        nonlocal best
        try:
            st = os.stat(p)
        except OSError:
            return
        best = max(best, st.st_mtime)
        if level < depth and os.path.isdir(p):
            try:
                with os.scandir(p) as it:
                    for e in it:
                        visit(e.path, level + 1)
            except OSError:
                return

    for p in paths:
        visit(str(p), 0)
    return best


def _kill_group(proc: subprocess.Popen, grace_seconds: float) -> None:
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGTERM, grace_seconds), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def run_watched(
    cmd: Sequence[str],
    *,
    cwd: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    stall_seconds: float = 900.0,
    progress_paths: Sequence[Path] = (),
    tick: Optional[Callable[[], None]] = None,
    tick_seconds: float = 300.0,
    poll_seconds: float = 5.0,
    kill_grace_seconds: float = 30.0,
    out: Optional[BinaryIO] = None,
) -> None:
    """Run `cmd`, streaming its stdout+stderr, and kill its whole process group if it goes silent.

    "Silent" means no output bytes (tqdm's carriage-return updates count) AND no mtime change under
    `progress_paths` for `stall_seconds`; then StallError is raised. `tick` (e.g. a volume commit) runs every
    `tick_seconds` while the child lives; its errors are printed, not raised. A non-zero exit raises
    CalledProcessError. Any exception here (including KeyboardInterrupt) kills the child first.
    """
    sink: Any = out if out is not None else getattr(sys.stdout, "buffer", sys.stdout)
    is_text_sink = out is None and not hasattr(sys.stdout, "buffer")
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        env=dict(env) if env is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    last_activity = [time.monotonic()]

    def pump() -> None:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            last_activity[0] = time.monotonic()
            try:
                sink.write(chunk.decode("utf-8", errors="replace") if is_text_sink else chunk)
                sink.flush()
            except Exception:  # a broken sink must not stop the pump (the child would block on a full pipe)
                pass

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    seen_mtime = _latest_mtime(progress_paths)
    next_tick = time.monotonic() + tick_seconds
    try:
        while proc.poll() is None:
            time.sleep(poll_seconds)
            now = time.monotonic()
            m = _latest_mtime(progress_paths)
            if m != seen_mtime:
                seen_mtime = m
                last_activity[0] = now
            if tick is not None and now >= next_tick:
                next_tick = now + tick_seconds
                try:
                    tick()
                except Exception as e:  # noqa: BLE001 - a failed commit is retried at the next tick
                    print(f"[watchdog] tick failed: {e!r}", flush=True)
            silent = now - last_activity[0]
            if silent > stall_seconds and proc.poll() is None:
                _kill_group(proc, kill_grace_seconds)
                raise StallError(
                    f"no output and no progress-file update for {silent / 60:.1f} min (limit "
                    f"{stall_seconds / 60:.1f} min); killed: {' '.join(cmd)}"
                )
    except BaseException:
        _kill_group(proc, kill_grace_seconds)
        raise
    finally:
        reader.join(timeout=10)
        if proc.stdout is not None and not reader.is_alive():
            proc.stdout.close()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, list(cmd))

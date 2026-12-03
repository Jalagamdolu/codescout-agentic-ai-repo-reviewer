"""Windows-safe async subprocess helper (`shell=False`, scrubbed env, bounded output)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

_READ_CHUNK_SIZE = 65536
_DEFAULT_MAX_OUTPUT_BYTES = 10 * 1024 * 1024

_SAFE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "VIRTUAL_ENV",
        "LANG",
        "LC_ALL",
    }
)


@dataclass(slots=True)
class SubprocessResult:
    """Captured output, exit code, and timing for a finished subprocess."""

    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False
    output_truncated: bool = False


def build_sanitized_env() -> dict[str, str]:
    """Construct a minimal subprocess environment without inheriting API secrets."""
    env = {key: value for key, value in os.environ.items() if key.upper() in _SAFE_ENV_KEYS}
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


async def _read_bounded(
    stream: asyncio.StreamReader | None,
    max_bytes: int,
) -> tuple[bytes, bool]:
    """Read up to `max_bytes` from an async stream, signaling if truncated."""
    if stream is None:
        return b"", False

    chunks: list[bytes] = []
    total = 0
    truncated = False
    while chunk := await stream.read(_READ_CHUNK_SIZE):
        remaining = max_bytes - total
        if remaining > 0:
            if len(chunk) > remaining:
                chunks.append(chunk[:remaining])
                total += remaining
                truncated = True
                break
            chunks.append(chunk)
            total += len(chunk)
        else:
            truncated = True
            break
    return b"".join(chunks), truncated


def _kill_and_close_transport(process: asyncio.subprocess.Process) -> None:
    """Terminate a subprocess (and process group on POSIX) and close pipe transports."""
    if process.returncode is None:
        if os.name != "nt":
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            if process.returncode is None:
                process.kill()
    # BaseSubprocessTransport._wait() on Windows waits for all pipe transports to close;
    # closing the transport after stopping a truncated reader avoids hanging and warnings.
    transport = getattr(process, "_transport", None)
    if transport is not None:
        transport.close()


async def _terminate_and_drain_readers(
    process: asyncio.subprocess.Process,
    out_task: asyncio.Task[tuple[bytes, bool]],
    err_task: asyncio.Task[tuple[bytes, bool]],
) -> None:
    """Kill subprocess, cancel pipe reader tasks, and wait for process exit."""
    _kill_and_close_transport(process)
    for task in (out_task, err_task):
        if not task.done():
            task.cancel()
    await asyncio.gather(out_task, err_task, return_exceptions=True)
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            await process.wait()


async def run_subprocess(
    args: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
) -> SubprocessResult:
    """Execute a command via `create_subprocess_exec` (`shell=False`) safely."""
    if not args:
        raise ValueError("Subprocess argument list must not be empty")
    if max_output_bytes < 1:
        raise ValueError("max_output_bytes must be >= 1")

    kwargs: dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True

    started = time.perf_counter()
    process = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=build_sanitized_env(),
        **kwargs,
    )

    out_task = asyncio.create_task(_read_bounded(process.stdout, max_output_bytes))
    err_task = asyncio.create_task(_read_bounded(process.stderr, max_output_bytes))

    async def _collect() -> tuple[bytes, bool, bytes, bool, int]:
        done, pending = await asyncio.wait(
            {out_task, err_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if any(task.result()[1] for task in done):
            _kill_and_close_transport(process)
        if pending:
            done_rest, _ = await asyncio.wait(pending)
            if any(task.result()[1] for task in done_rest):
                _kill_and_close_transport(process)

        raw_out, out_trunc = out_task.result()
        raw_err, err_trunc = err_task.result()
        if out_trunc or err_trunc:
            _kill_and_close_transport(process)
            await process.wait()
            return raw_out, out_trunc, raw_err, err_trunc, -1
        code = await process.wait()
        return raw_out, out_trunc, raw_err, err_trunc, code

    try:
        raw_out, out_trunc, raw_err, err_trunc, exit_code = await asyncio.wait_for(
            _collect(), timeout=timeout_seconds
        )
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return SubprocessResult(
            exit_code=exit_code,
            stdout=raw_out.decode("utf-8", errors="replace"),
            stderr=raw_err.decode("utf-8", errors="replace"),
            duration_ms=duration_ms,
            timed_out=False,
            output_truncated=out_trunc or err_trunc,
        )
    except TimeoutError:
        await _terminate_and_drain_readers(process, out_task, err_task)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return SubprocessResult(
            exit_code=-1,
            stdout="",
            stderr=f"Process timed out after {timeout_seconds}s",
            duration_ms=duration_ms,
            timed_out=True,
            output_truncated=False,
        )
    except BaseException:
        await _terminate_and_drain_readers(process, out_task, err_task)
        raise

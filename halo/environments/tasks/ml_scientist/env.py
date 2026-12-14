"""Agentic tabular ML Scientist RL environment for Halo GRPO / MaxRL training.

Runs model-written Python inside an isolated workspace (bubblewrap, Modal, Baseten, or explicit
``local_venv_unsafe`` for trusted CPU unit tests) while keeping ``y_test`` strictly host-side.
"""

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import io
import logging
import math
import os
import resource
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from halo.config_validation import require_bool, require_int
from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor, SandboxSession
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.limits import (
    MIB,
    Limits,
    resolve_rlimits,
)
from halo.environments.sandbox.modal_sandbox import ModalSandbox, require_modal
from halo.environments.sandbox.repl import signal_description
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError, SandboxResult
from halo.environments.tasks.ml_scientist.generator import (
    DEFAULT_BASELINE_PYTHON,
    CompetitionSpec,
    generate_competition,
    load_competition_from_manifest,
)
from halo.environments.tasks.ml_scientist.metrics import (
    beat_baseline,
    compute_skill_reward,
    evaluate_metric,
)
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolCall,
    NativeToolRegistry,
    NativeToolResult,
    ToolArgumentError,
    ToolParameter,
)

logger = logging.getLogger(__name__)

DEFAULT_ML_SANDBOX_PYTHON = DEFAULT_BASELINE_PYTHON
# 8 GiB virtual address space accommodates LightGBM/XGBoost/CatBoost OpenMP mappings safely when CUDA is masked.
DEFAULT_ML_MEMORY_LIMIT_MB = 8192
DEFAULT_ML_FSIZE_BYTES = 128 * MIB
DEFAULT_ML_NPROC_LIMIT = 64
MAX_OUTPUT_BYTES = 64 * 1024
MAX_SUBMISSION_BYTES = 10 * MIB
DEFAULT_MODAL_MEMORY_MB = 16384
DEFAULT_MODAL_MEMORY_LIMIT_MB = 4096

ML_SANDBOX_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "catboost",
)

_PROTECTED_INPUT_FILES: frozenset[str] = frozenset(
    {
        "problem.md",
        "data/train.csv",
        "data/test_features.csv",
        "data/events.csv",
        "data/sample_submission.csv",
    }
)

_SECRET_CONTEXT_KEYS: frozenset[str] = frozenset({"task_spec", "y_test", "grader_salt"})

_ULIMIT_FLAGS: dict[int, tuple[str, int]] = {
    resource.RLIMIT_CPU: ("t", 1),
    resource.RLIMIT_FSIZE: ("f", 512),
    resource.RLIMIT_CORE: ("c", 512),
    resource.RLIMIT_AS: ("v", 1024),
    resource.RLIMIT_NPROC: ("u", 1),
}


class _MLToolFailure(Exception):
    """Typed non-infrastructure tool failure (runtime error, timeout, invalid submission).

    Booked with ``success=False`` (never earns tool success accounting) and ``refused=False`` (kept trainable as a
    normal environment observation without spamming broken-tool tracebacks).
    """


def _count_current_uid_threads() -> int:
    """Count threads owned by this real UID on Linux (used so non-root host runs don't starve RLIMIT_NPROC)."""
    uid = os.getuid()
    total = 0
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid == uid:
                task_dir = entry / "task"
                if task_dir.is_dir():
                    total += sum(1 for _ in task_dir.iterdir())
                else:
                    total += 1
        except OSError:
            continue
    return total


def _effective_nproc_limit(nproc_limit: int | None) -> int | None:
    if nproc_limit is None or nproc_limit <= 0:
        return None
    if os.getuid() == 0:
        return nproc_limit
    # RLIMIT_NPROC counts all threads of the real UID; keep headroom above existing host threads while still capping.
    current = _count_current_uid_threads()
    if current + 16 >= nproc_limit:
        return current + nproc_limit
    return nproc_limit


def _resolve_ulimit_settings(limits: Limits) -> list[str]:
    settings: list[str] = []
    for kind, value in resolve_rlimits(limits).items():
        if kind in _ULIMIT_FLAGS:
            flag, unit = _ULIMIT_FLAGS[kind]
            settings.append(f"ulimit -{flag} {value // unit}")
    return settings


@functools.lru_cache(maxsize=1)
def is_bwrap_available() -> bool:
    """Probe whether ``bwrap`` is installed AND permitted to create isolated mount/net/PID namespaces."""
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        return False
    cmd = [
        bwrap_bin,
        "--unshare-net",
        "--unshare-pid",
        "--die-with-parent",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--ro-bind-try",
        "/usr",
        "/usr",
        "--ro-bind-try",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--ro-bind-try",
        "/bin",
        "/bin",
        "/bin/true",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=5.0, check=False)
        return proc.returncode == 0
    except OSError:
        return False


def build_ml_modal_image(
    python_version: str = "3.12",
    packages: Sequence[str] = ML_SANDBOX_PACKAGES,
) -> Any:
    """Build a Modal Debian-slim image with the tabular ML stack (LightGBM/XGBoost/CatBoost/sklearn) preinstalled."""
    modal = require_modal()
    return (
        modal.Image.debian_slim(python_version=python_version)
        .apt_install("libgomp1", "gcc", "g++")
        .pip_install(*packages)
    )


def _scrubbed_ml_env(workdir: str, python_executable: str, tmpdir: str | None = None) -> dict[str, str]:
    """Minimal environment stripped of all host secrets/API keys and CUDA devices."""
    venv_bin = str(Path(python_executable).parent)
    return {
        "PATH": f"{venv_bin}:/usr/local/bin:/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": tmpdir or workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "LOKY_MAX_CPU_COUNT": "2",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _stream_bounded_process(
    argv: list[str],
    *,
    cwd: str,
    env: dict[str, str] | None,
    stdin: str,
    timeout: float,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> SandboxResult:
    """Run ``argv`` in its own process group with bounded streaming stdout/stderr capture and hard SIGKILL on timeout."""
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        start_new_session=True,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_truncated = False
    stderr_truncated = False
    timed_out = False

    selector = selectors.DefaultSelector()
    try:
        try:
            if stdin:
                proc.stdin.write(stdin.encode("utf-8", errors="replace"))
        except BrokenPipeError:
            pass
        finally:
            with contextlib.suppress(OSError):
                proc.stdin.close()

        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)
        selector.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        selector.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        deadline = time.monotonic() + timeout
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                timed_out = True
                break
            events = selector.select(timeout=min(remaining, 0.25))
            if not events:
                if proc.poll() is not None:
                    # Drain any immediately readable residual bytes without waiting past EOF.
                    events = selector.select(timeout=0.0)
                    if not events:
                        break
                else:
                    continue
            for key, _ in events:
                fd = key.fd
                stream_name = key.data
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                if stream_name == "stdout":
                    room = max_output_bytes - len(stdout_buf)
                    if room > 0:
                        stdout_buf.extend(chunk[:room])
                    if len(chunk) > room:
                        stdout_truncated = True
                else:
                    room = max_output_bytes - len(stderr_buf)
                    if room > 0:
                        stderr_buf.extend(chunk[:room])
                    if len(chunk) > room:
                        stderr_truncated = True

        if not timed_out:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
    finally:
        selector.close()
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            proc.stdout.close()
        with contextlib.suppress(OSError):
            proc.stderr.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5.0)

    stdout_text = stdout_buf.decode("utf-8", errors="replace")
    stderr_text = stderr_buf.decode("utf-8", errors="replace")
    if stdout_truncated:
        stdout_text += f"\n...[stdout capped at {max_output_bytes} bytes]"
    if stderr_truncated:
        stderr_text += f"\n...[stderr capped at {max_output_bytes} bytes]"

    rc = None if timed_out else proc.returncode
    return SandboxResult(
        stdout=stdout_text,
        stderr=stderr_text,
        returncode=rc,
        timed_out=timed_out or rc == -signal.SIGXCPU,
    )


def _venv_root_from_python(python_executable: str) -> str:
    """Resolve the virtual environment root directory containing ``bin/python`` for read-only bwrap bind."""
    exe = Path(python_executable).resolve() if not Path(python_executable).is_symlink() else Path(python_executable)
    if exe.parent.name == "bin":
        return str(exe.parent.parent)
    return str(exe.parent)


class BubblewrapMLSession(SandboxSession):
    """Isolated per-episode bubblewrap workspace with read-only ``/workspace/data`` and writable ``/workspace``."""

    def __init__(
        self,
        ep_root: str,
        python_executable: str,
        *,
        memory_limit_mb: int = DEFAULT_ML_MEMORY_LIMIT_MB,
        nproc_limit: int = DEFAULT_ML_NPROC_LIMIT,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
    ):
        self.ep_root = ep_root
        self._root = Path(ep_root).resolve()
        self._work_dir = self._root / "work"
        self._data_dir = self._root / "data"
        self._meta_dir = self._root / "meta"
        self._work_dir.mkdir(parents=True, exist_ok=True)
        (self._work_dir / "work").mkdir(parents=True, exist_ok=True)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._meta_dir.mkdir(parents=True, exist_ok=True)

        self.python_executable = python_executable
        self._venv_root = _venv_root_from_python(python_executable)
        self.memory_limit_mb = memory_limit_mb
        self.nproc_limit = nproc_limit
        self.max_output_bytes = max_output_bytes
        self._bwrap_bin = shutil.which("bwrap") or "bwrap"
        self._closed = False

    def _safe_target(self, base: Path, rel_path: str) -> Path:
        self.reject_unsafe_path(rel_path)
        target = (base / rel_path).resolve()
        if not target.is_relative_to(base.resolve()):
            raise ValueError(f"path escapes workspace: {rel_path!r}")
        return target

    def seed_readonly_file(self, rel_path: str, content: str) -> None:
        """Install read-only competition input files (mounted ``--ro-bind`` inside the jail)."""
        norm = rel_path.replace("\\", "/").lstrip("./")
        self.reject_unsafe_path(norm)
        if norm == "problem.md":
            target = self._meta_dir / "problem.md"
        elif norm.startswith("data/"):
            sub = norm[len("data/") :]
            target = self._safe_target(self._data_dir, sub)
        else:
            target = self._safe_target(self._work_dir, norm)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def write_file(self, path: str, content: str) -> None:
        norm = path.replace("\\", "/").lstrip("./")
        if norm in _PROTECTED_INPUT_FILES or norm.startswith("data/"):
            self.seed_readonly_file(norm, content)
            return
        target = self._safe_target(self._work_dir, norm)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def _locate_readable(self, path: str) -> Path:
        norm = path.replace("\\", "/").lstrip("./")
        self.reject_unsafe_path(norm)
        if norm == "problem.md" and (self._meta_dir / "problem.md").is_file():
            return self._meta_dir / "problem.md"
        if norm.startswith("data/"):
            sub = norm[len("data/") :]
            candidate = self._safe_target(self._data_dir, sub)
            if candidate.is_file():
                return candidate
        return self._safe_target(self._work_dir, norm)

    def file_size(self, path: str) -> int | None:
        target = self._locate_readable(path)
        if not target.is_file():
            return None
        return target.stat().st_size

    def read_file(self, path: str) -> str | None:
        target = self._locate_readable(path)
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8")

    def list_files(self) -> list[str]:
        entries: set[str] = set()
        if (self._meta_dir / "problem.md").is_file():
            entries.add("problem.md")
        if self._data_dir.is_dir():
            for item in self._data_dir.rglob("*"):
                if item.is_file():
                    entries.add("data/" + item.relative_to(self._data_dir).as_posix())
        if self._work_dir.is_dir():
            for item in self._work_dir.rglob("*"):
                if item.is_file() and not item.name.startswith("_halo_run_"):
                    entries.add(item.relative_to(self._work_dir).as_posix())
        return sorted(entries)

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        if language != "python":
            return SandboxResult(error=f"BubblewrapMLSession supports only python, got {language!r}")
        if not (math.isfinite(timeout) and timeout > 0):
            return SandboxResult(error=f"timeout must be finite and > 0, got {timeout!r}")
        if files:
            refused = self.refused_auxiliary_file(files)
            if refused is not None:
                return refused
            for rel_path, content in files.items():
                self.write_file(rel_path, content)

        script_name = f"_halo_run_{uuid.uuid4().hex[:12]}.py"
        script_host_path = self._work_dir / script_name
        script_host_path.write_text(code, encoding="utf-8")
        try:
            limits = Limits(
                cpu_seconds=math.ceil(timeout * 4.0 + 10.0),
                file_bytes=DEFAULT_ML_FSIZE_BYTES,
                memory_bytes=self.memory_limit_mb * MIB if self.memory_limit_mb > 0 else None,
                stack_bytes=None,
                processes=_effective_nproc_limit(self.nproc_limit),
            )
            ulimit_cmds = _resolve_ulimit_settings(limits)
            inner_argv = [self.python_executable, f"/workspace/{script_name}"]
            if ulimit_cmds:
                inner_argv = ["/bin/bash", "-c", "; ".join(ulimit_cmds) + '; exec "$@"', "halo-ml", *inner_argv]

            bwrap_argv: list[str] = [
                self._bwrap_bin,
                "--cap-drop",
                "ALL",
                "--unshare-net",
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--die-with-parent",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--ro-bind-try",
                "/usr",
                "/usr",
                "--ro-bind-try",
                "/lib",
                "/lib",
                "--ro-bind-try",
                "/lib64",
                "/lib64",
                "--ro-bind-try",
                "/bin",
                "/bin",
                "--ro-bind-try",
                "/etc",
                "/etc",
                "--ro-bind",
                self._venv_root,
                self._venv_root,
                "--bind",
                str(self._work_dir),
                "/workspace",
                "--ro-bind",
                str(self._data_dir),
                "/workspace/data",
            ]
            problem_file = self._meta_dir / "problem.md"
            if problem_file.is_file():
                bwrap_argv.extend(["--ro-bind", str(problem_file), "/workspace/problem.md"])
            bwrap_argv.extend(["--chdir", "/workspace", "--clearenv"])
            for k, v in _scrubbed_ml_env("/workspace", self.python_executable, tmpdir="/tmp").items():
                bwrap_argv.extend(["--setenv", k, v])
            bwrap_argv.extend(inner_argv)

            return _stream_bounded_process(
                bwrap_argv,
                cwd=str(self._work_dir),
                env={"PATH": "/usr/bin:/bin"},
                stdin=stdin,
                timeout=timeout,
                max_output_bytes=self.max_output_bytes,
            )
        except OSError as exc:
            return SandboxResult(error=f"bwrap execution error: {type(exc).__name__}: {exc}")
        finally:
            with contextlib.suppress(OSError):
                script_host_path.unlink()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        shutil.rmtree(self.ep_root, ignore_errors=True)


class BubblewrapMLSandbox(SandboxExecutor):
    """Isolated local ML sandbox backed by Linux bubblewrap (network/PID/mount namespaces, RO data, no host home)."""

    isolated = True

    def __init__(
        self,
        python_executable: str = DEFAULT_ML_SANDBOX_PYTHON,
        memory_limit_mb: int = DEFAULT_ML_MEMORY_LIMIT_MB,
        nproc_limit: int = DEFAULT_ML_NPROC_LIMIT,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
    ):
        if not is_bwrap_available():
            raise RuntimeError(
                "bubblewrap ('bwrap') cannot create isolated namespaces in this environment. "
                "Run Docker with '--privileged' (for bwrap), use sandbox_backend='modal', or pass "
                "sandbox_backend='local_venv_unsafe' ONLY for trusted local/CPU unit tests."
            )
        self.python_executable = python_executable
        self.memory_limit_mb = memory_limit_mb
        self.nproc_limit = nproc_limit
        self.max_output_bytes = max_output_bytes

    def open_session(self) -> BubblewrapMLSession:
        if not os.path.isfile(self.python_executable) or not os.access(self.python_executable, os.X_OK):
            raise FileNotFoundError(
                f"ML sandbox Python interpreter not found or not executable: {self.python_executable!r}. "
                f"Create the venv or pass sandbox_python=..."
            )
        ep_root = tempfile.mkdtemp(prefix="halo_ml_bwrap_")
        return BubblewrapMLSession(
            ep_root,
            self.python_executable,
            memory_limit_mb=self.memory_limit_mb,
            nproc_limit=self.nproc_limit,
            max_output_bytes=self.max_output_bytes,
        )


class LocalVenvMLSession(SandboxSession):
    """Unisolated fallback workspace (explicitly opt-in via ``local_venv_unsafe`` for trusted CPU unit tests only)."""

    def __init__(
        self,
        workdir: str,
        python_executable: str,
        *,
        memory_limit_mb: int = DEFAULT_ML_MEMORY_LIMIT_MB,
        nproc_limit: int = DEFAULT_ML_NPROC_LIMIT,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
    ):
        self.workdir = workdir
        self._root = Path(workdir).resolve()
        (self._root / "work").mkdir(parents=True, exist_ok=True)
        self.python_executable = python_executable
        self.memory_limit_mb = memory_limit_mb
        self.nproc_limit = nproc_limit
        self.max_output_bytes = max_output_bytes
        self._closed = False

    def _safe_target(self, path: str) -> Path:
        self.reject_unsafe_path(path)
        target = (self._root / path).resolve()
        if not target.is_relative_to(self._root):
            raise ValueError(f"path escapes workspace: {path!r}")
        return target

    def write_file(self, path: str, content: str) -> None:
        target = self._safe_target(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def file_size(self, path: str) -> int | None:
        target = self._safe_target(path)
        if not target.is_file():
            return None
        return target.stat().st_size

    def read_file(self, path: str) -> str | None:
        target = self._safe_target(path)
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8")

    def list_files(self) -> list[str]:
        if not self._root.is_dir():
            return []
        entries: list[str] = []
        for item in sorted(self._root.rglob("*")):
            if item.is_file() and not item.name.startswith("_halo_run_"):
                entries.append(item.relative_to(self._root).as_posix())
        return entries

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        if language != "python":
            return SandboxResult(error=f"LocalVenvMLSession supports only python, got {language!r}")
        if not (math.isfinite(timeout) and timeout > 0):
            return SandboxResult(error=f"timeout must be finite and > 0, got {timeout!r}")
        if files:
            refused = self.refused_auxiliary_file(files)
            if refused is not None:
                return refused
            for rel_path, content in files.items():
                self.write_file(rel_path, content)

        script_name = f"_halo_run_{uuid.uuid4().hex[:12]}.py"
        script_path = self._root / script_name
        script_path.write_text(code, encoding="utf-8")
        try:
            limits = Limits(
                cpu_seconds=math.ceil(timeout * 4.0 + 10.0),
                file_bytes=DEFAULT_ML_FSIZE_BYTES,
                memory_bytes=self.memory_limit_mb * MIB if self.memory_limit_mb > 0 else None,
                stack_bytes=None,
                processes=_effective_nproc_limit(self.nproc_limit),
            )
            ulimit_cmds = _resolve_ulimit_settings(limits)
            argv = [self.python_executable, str(script_path)]
            if ulimit_cmds:
                argv = ["/bin/bash", "-c", "; ".join(ulimit_cmds) + '; exec "$@"', "halo-ml", *argv]

            return _stream_bounded_process(
                argv,
                cwd=self.workdir,
                env=_scrubbed_ml_env(self.workdir, self.python_executable),
                stdin=stdin,
                timeout=timeout,
                max_output_bytes=self.max_output_bytes,
            )
        except OSError as exc:
            return SandboxResult(error=f"sandbox execution error: {type(exc).__name__}: {exc}")
        finally:
            with contextlib.suppress(OSError):
                script_path.unlink()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        shutil.rmtree(self.workdir, ignore_errors=True)


class LocalVenvMLSandbox(SandboxExecutor):
    """Unisolated local subprocess ML sandbox (opt-in via ``local_venv_unsafe`` for trusted tests only)."""

    isolated = False

    def __init__(
        self,
        python_executable: str = DEFAULT_ML_SANDBOX_PYTHON,
        memory_limit_mb: int = DEFAULT_ML_MEMORY_LIMIT_MB,
        nproc_limit: int = DEFAULT_ML_NPROC_LIMIT,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
    ):
        self.python_executable = python_executable
        self.memory_limit_mb = memory_limit_mb
        self.nproc_limit = nproc_limit
        self.max_output_bytes = max_output_bytes

    def open_session(self) -> LocalVenvMLSession:
        if not os.path.isfile(self.python_executable) or not os.access(self.python_executable, os.X_OK):
            raise FileNotFoundError(
                f"ML sandbox Python interpreter not found or not executable: {self.python_executable!r}. "
                f"Create the venv or pass sandbox_python=..."
            )
        workdir = tempfile.mkdtemp(prefix="halo_ml_ep_")
        return LocalVenvMLSession(
            workdir,
            self.python_executable,
            memory_limit_mb=self.memory_limit_mb,
            nproc_limit=self.nproc_limit,
            max_output_bytes=self.max_output_bytes,
        )


@dataclass
class _EpisodeState:
    """Host-only per-episode state; ``spec.y_test`` never leaves this object or enters the sandbox."""

    spec: CompetitionSpec
    session: SandboxSession
    submitted: bool = False
    submission_valid: bool = False
    submission_error: str | None = None
    submission_path: str = "submission.csv"
    submission_summary: str = ""
    submission_preds: np.ndarray | None = None
    written_scripts: dict[str, int] = field(default_factory=dict)
    python_runs: list[dict[str, Any]] = field(default_factory=list)


_ACTIVE_ML_STATE: ContextVar[_EpisodeState | None] = ContextVar("ml_scientist_active_state", default=None)

ML_SCIENTIST_SYSTEM_PROMPT = """You are an elite competitive ML scientist solving a tabular machine learning competition.

You have access to four tools in an isolated Linux workspace with Python 3 (`numpy`, `scipy`, `pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`):
- `run_python(code, timeout_s=25)`: execute **Python 3 code ONLY** (NEVER shell/bash commands like `ls` or `cat`) in a **fresh Python process each call**. Files on disk (`data/train.csv`, `data/test_features.csv`, `data/sample_submission.csv`, optional `data/events.csv`, `problem.md`, and any scripts and files you write) persist across calls, but in-memory Python variables do NOT — always import libraries and load files (or import modules saved via `write_script`).
- `write_script(path, content)`: write reusable Python modules or pipeline scripts inside the workspace (note exact argument names: `path`, `content`).
- `log_experiment(hypothesis, cv_strategy, cv_score, notes)`: record every disciplined validation iteration and its exact out-of-fold CV score.
- `submit_final(submission_path="submission.csv", summary="")`: validate your final `submission.csv` and finish the competition episode.

Execution & turn-budget discipline:
1. **Batch EDA into 1–2 comprehensive Python scripts** (problem.md is already in your prompt): inspect shapes, dtypes, missingness patterns, target distribution/skew/imbalance, dates/entity IDs, train-vs-test shifts, constant/leakage-suspect columns, and `data/events.csv` (if present) in ONE script rather than wasting turns on tiny prints.
2. **Establish a leak-free CV baseline early (by Turn 2–3)**: match the split structure (chronological split for temporal drift, GroupKFold for disjoint entities, StratifiedKFold for imbalanced classification; fit all preprocessing strictly inside folds), log its CV score with `log_experiment`, and write an initial verified `submission.csv` early as a safety net.
3. **Iterate systematically to beat the baseline**: clean dirty string/unit formats, drop train-only leakage decoys, engineer domain ratios/group/temporal aggregations/OOF encodings, transform heavy-tailed targets, optimize thresholds for `macro_f1`, tune and ensemble diverse model families (LightGBM, XGBoost, CatBoost, regularized linear/MLP), updating `submission.csv` whenever leak-free CV improves.
4. **Finish cleanly inside your turn budget**: verify `submission.csv` (exact columns, row count, ID alignment, no NaNs/infs, valid target range/labels) and call `submit_final` before your final turn."""


def build_ml_scientist_system_prompt(max_turns: int, default_python_timeout_s: int = 25) -> str:
    """Build the default ML Scientist system prompt with explicit turn-budget and timeout guidance."""
    prompt_body = ML_SCIENTIST_SYSTEM_PROMPT.replace(
        "`run_python(code, timeout_s=25)`",
        f"`run_python(code, timeout_s={int(default_python_timeout_s)})`",
    )
    return (
        f"{prompt_body}\n\n"
        f"Turn budget: You have at most **{max_turns} turns** total. "
        f"Plan your workflow so you complete EDA in 1–2 turns, train and iterate on CV in the middle turns, "
        f"write and verify `submission.csv` by Turn {max(1, max_turns - 1)}, and call `submit_final` on or before Turn {max_turns}."
    )


def _validate_submission_csv(
    csv_text: str | None,
    spec: CompetitionSpec,
    *,
    max_submission_bytes: int = MAX_SUBMISSION_BYTES,
) -> tuple[np.ndarray | None, str | None]:
    """Validate submission CSV text strictly against ``spec`` (size, exact columns, row count, ID alignment, domain)."""
    if csv_text is None:
        return None, "submission file does not exist in workspace"
    if len(csv_text.encode("utf-8")) > max_submission_bytes:
        return None, f"submission file exceeds {max_submission_bytes // MIB} MiB size limit"
    if not csv_text.strip():
        return None, "submission file is empty"
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        return None, f"failed to parse submission CSV: {type(exc).__name__}: {exc}"

    expected_cols = list(spec.submission_columns or (spec.id_col, spec.target_col))
    got_cols = list(df.columns)
    if got_cols != expected_cols:
        missing = [c for c in expected_cols if c not in got_cols]
        extra = [c for c in got_cols if c not in expected_cols]
        if missing or extra:
            return None, (
                f"column mismatch: expected exact columns {expected_cols}, got {got_cols} "
                f"(missing={missing}, extra={extra})"
            )
        return None, f"column order mismatch: expected exact columns {expected_cols}, got {got_cols}"

    expected_n = len(spec.test_ids)
    if len(df) != expected_n:
        return None, f"row count mismatch: expected {expected_n} rows, got {len(df)}"

    got_ids = df[spec.id_col].astype(str).to_numpy()
    expected_ids = np.asarray(spec.test_ids, dtype=str)
    if not np.array_equal(got_ids, expected_ids):
        if set(got_ids) == set(expected_ids):
            return (
                None,
                f"ID alignment mismatch: '{spec.id_col}' rows are not in the exact sample_submission.csv order",
            )
        return None, f"ID mismatch: '{spec.id_col}' values do not match test_features.csv / sample_submission.csv"

    if spec.metric_name == "log_loss" and spec.task_type == "multiclass" and len(expected_cols) > 2:
        prob_cols = [c for c in expected_cols if c != spec.id_col]
        sub_df = df[prob_cols]
        if sub_df.isna().any().any():
            n_na = int(sub_df.isna().sum().sum())
            return None, f"multiclass log_loss submission contains {n_na} NaN/null probability value(s)"
        try:
            mat = sub_df.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64, copy=True)
        except Exception as exc:
            return None, f"multiclass log_loss submission contains non-numeric values: {exc}"
        if not np.all(np.isfinite(mat)):
            n_bad = int(np.sum(~np.isfinite(mat)))
            return None, f"multiclass log_loss submission contains {n_bad} non-finite (+/-inf) value(s)"
        if float(np.min(mat)) < -1e-6 or float(np.max(mat)) > 1.0 + 1e-6:
            return None, (
                f"multiclass log_loss probabilities must be in [0, 1]; "
                f"got range [{float(np.min(mat)):.4g}, {float(np.max(mat)):.4g}]"
            )
        row_sums = mat.sum(axis=1)
        if float(np.min(row_sums)) <= 1e-9:
            return None, "multiclass log_loss submission contains a row with zero total probability"
        if float(np.max(np.abs(row_sums - 1.0))) > 0.05:
            return None, (
                f"multiclass log_loss row probabilities must sum to ~1.0; "
                f"got row-sum range [{float(np.min(row_sums)):.4g}, {float(np.max(row_sums)):.4g}]"
            )
        return mat, None

    raw_preds = df[spec.target_col]
    if raw_preds.isna().any():
        n_na = int(raw_preds.isna().sum())
        return None, f"target column '{spec.target_col}' contains {n_na} NaN/null value(s)"

    try:
        preds = pd.to_numeric(raw_preds, errors="raise").to_numpy(dtype=np.float64, copy=True)
    except Exception as exc:
        return None, f"target column '{spec.target_col}' contains non-numeric values: {exc}"

    if not np.all(np.isfinite(preds)):
        n_bad = int(np.sum(~np.isfinite(preds)))
        return None, f"target column '{spec.target_col}' contains {n_bad} non-finite (+/-inf) value(s)"

    if spec.metric_name == "log_loss" and (float(np.min(preds)) < -1e-6 or float(np.max(preds)) > 1.0 + 1e-6):
        return None, (
            f"log_loss predictions must be probabilities in [0, 1]; "
            f"got range [{float(np.min(preds)):.4g}, {float(np.max(preds)):.4g}]"
        )

    if spec.metric_name == "rmsle" and float(np.min(preds)) < 0.0:
        return None, f"rmsle predictions must be non-negative (>= 0); got min {float(np.min(preds)):.4g}"

    if spec.metric_name == "macro_f1":
        if spec.task_type == "multiclass":
            if not np.all(np.isclose(preds, np.rint(preds), atol=1e-9)):
                return None, "multiclass macro_f1 requires exact integer class predictions (no fractional values)"
            if spec.class_labels is not None:
                allowed = set(spec.class_labels)
                pred_ints = np.rint(preds).astype(np.int64)
                bad = sorted(int(c) for c in np.unique(pred_ints) if int(c) not in allowed)
                if bad:
                    return None, (
                        f"multiclass macro_f1 received out-of-vocabulary class predictions {bad}; "
                        f"allowed labels={list(spec.class_labels)}"
                    )
        elif float(np.min(preds)) < -1e-6 or float(np.max(preds)) > 1.0 + 1e-6:
            return None, (
                f"binary macro_f1 predictions must be labels in {{0, 1}} or probabilities in [0, 1]; "
                f"got range [{float(np.min(preds)):.4g}, {float(np.max(preds)):.4g}]"
            )

    return preds, None


def _summarize_final_code(state: _EpisodeState, max_chars: int = 2400) -> str:
    parts: list[str] = []
    if state.written_scripts:
        script_list = ", ".join(f"{name} ({size}B)" for name, size in sorted(state.written_scripts.items()))
        parts.append(f"Scripts written: {script_list}")
    parts.append(f"Total run_python executions: {len(state.python_runs)}")
    if state.submission_summary:
        parts.append(f"Submission summary: {state.submission_summary.strip()}")
    if state.python_runs:
        ok_runs = [r for r in state.python_runs if r["ok"]]
        last_run = ok_runs[-1] if ok_runs else state.python_runs[-1]
        snippet = last_run["code"].strip()
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "\n... [truncated]"
        parts.append(f"Last executed code (ok={last_run['ok']}):\n{snippet}")
    text = "\n\n".join(parts)
    return text[:max_chars] + ("... [truncated]" if len(text) > max_chars else "")


def _seed_from_prompt(prompt: str | list[dict[str, str]]) -> int:
    raw = prompt if isinstance(prompt, str) else repr(prompt)
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


class MLScientistEnvironment(AsyncNativeToolUseEnvironment):
    """Multi-turn tabular ML competition environment with host-only hidden test grading."""

    DEFAULT_MAX_TURNS = 15
    requires_answer = False
    # Keep per-tool shaping off by default so skill reward in [0, 1] dominates and stays non-negative for MaxRL.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(
        self,
        *,
        system_prompt: str | None = None,
        default_tier: int = 2,
        default_python_timeout_s: int = 25,
        max_python_timeout_s: int = 120,
        sandbox_backend: str = "auto",
        sandbox_python: str = DEFAULT_ML_SANDBOX_PYTHON,
        sandbox_memory_limit_mb: int = DEFAULT_ML_MEMORY_LIMIT_MB,
        sandbox_nproc_limit: int = DEFAULT_ML_NPROC_LIMIT,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
        max_submission_bytes: int = MAX_SUBMISSION_BYTES,
        sandbox_options: dict[str, Any] | None = None,
        sandbox: SandboxExecutor | None = None,
        real_world_manifest_path: str | None = None,
        grader_salt: str | None = None,
        grader_salt_file: str | None = None,
        use_sandbox_baseline: bool = True,
        allow_implicit_submission: bool = True,
        inject_problem_in_prompt: bool = True,
        **kwargs,
    ):
        require_int(type(self).__name__, ge=1, default_tier=default_tier)
        if default_tier not in (1, 2, 3):
            raise ValueError(f"default_tier must be 1, 2, or 3, got {default_tier}")
        require_int(
            type(self).__name__,
            ge=1,
            default_python_timeout_s=default_python_timeout_s,
            max_python_timeout_s=max_python_timeout_s,
            sandbox_nproc_limit=sandbox_nproc_limit,
            max_output_bytes=max_output_bytes,
            max_submission_bytes=max_submission_bytes,
        )
        require_int(type(self).__name__, ge=0, sandbox_memory_limit_mb=sandbox_memory_limit_mb)
        require_bool(
            type(self).__name__,
            use_sandbox_baseline=use_sandbox_baseline,
            allow_implicit_submission=allow_implicit_submission,
            inject_problem_in_prompt=inject_problem_in_prompt,
        )

        self.default_tier = default_tier
        self.default_python_timeout_s = default_python_timeout_s
        self.max_python_timeout_s = max_python_timeout_s
        self.sandbox_backend = sandbox_backend.lower()
        self.sandbox_python = sandbox_python
        self.sandbox_memory_limit_mb = sandbox_memory_limit_mb
        self.sandbox_nproc_limit = sandbox_nproc_limit
        self.max_output_bytes = max_output_bytes
        self.max_submission_bytes = max_submission_bytes
        self.real_world_manifest_path = real_world_manifest_path
        if grader_salt is None and grader_salt_file:
            salt_path = Path(grader_salt_file)
            if salt_path.is_file():
                grader_salt = salt_path.read_text(encoding="utf-8").strip() or None
        self.grader_salt = grader_salt
        self.grader_salt_file = grader_salt_file
        self.use_sandbox_baseline = use_sandbox_baseline
        self.allow_implicit_submission = allow_implicit_submission
        self.inject_problem_in_prompt = inject_problem_in_prompt

        self.sandbox = sandbox or self._build_ml_sandbox(
            backend=self.sandbox_backend,
            sandbox_python=sandbox_python,
            memory_limit_mb=sandbox_memory_limit_mb,
            nproc_limit=sandbox_nproc_limit,
            max_output_bytes=max_output_bytes,
            sandbox_options=sandbox_options or {},
        )
        self._owns_sandbox = sandbox is None
        warn_if_unisolated(self.sandbox, type(self).__name__)

        self._episode_states: dict[str, _EpisodeState] = {}
        self._episode_id_to_key: dict[int, str] = {}

        registry = self._build_tools_registry()
        effective_max_turns = kwargs.get("max_turns")
        if effective_max_turns is None:
            effective_max_turns = self.DEFAULT_MAX_TURNS
        default_prompt = (
            build_ml_scientist_system_prompt(effective_max_turns, default_python_timeout_s=default_python_timeout_s)
            if isinstance(effective_max_turns, int) and effective_max_turns >= 1
            else ML_SCIENTIST_SYSTEM_PROMPT
        )
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or default_prompt,
            **kwargs,
        )

    @staticmethod
    def _build_ml_sandbox(
        *,
        backend: str,
        sandbox_python: str,
        memory_limit_mb: int,
        nproc_limit: int,
        max_output_bytes: int,
        sandbox_options: dict[str, Any],
    ) -> SandboxExecutor:
        if backend == "auto":
            if is_bwrap_available():
                return MLScientistEnvironment._build_ml_sandbox(
                    backend="bwrap",
                    sandbox_python=sandbox_python,
                    memory_limit_mb=memory_limit_mb,
                    nproc_limit=nproc_limit,
                    max_output_bytes=max_output_bytes,
                    sandbox_options=sandbox_options,
                )
            try:
                return MLScientistEnvironment._build_ml_sandbox(
                    backend="modal",
                    sandbox_python=sandbox_python,
                    memory_limit_mb=memory_limit_mb,
                    nproc_limit=nproc_limit,
                    max_output_bytes=max_output_bytes,
                    sandbox_options=sandbox_options,
                )
            except Exception as exc:
                raise RuntimeError(
                    "No isolated ML sandbox backend is available (bubblewrap cannot create namespaces and "
                    f"Modal fallback failed: {type(exc).__name__}: {exc}). Run Docker with '--privileged' "
                    "(for bwrap), configure Modal, or explicitly pass sandbox_backend='local_venv_unsafe' "
                    "ONLY for trusted local/CPU unit tests."
                ) from exc

        if backend in ("bwrap", "local_venv"):
            opts = dict(sandbox_options)
            py = opts.pop("python_executable", sandbox_python)
            mem = opts.pop("memory_limit_mb", memory_limit_mb)
            nproc = opts.pop("nproc_limit", nproc_limit)
            cap = opts.pop("max_output_bytes", max_output_bytes)
            if opts:
                raise TypeError(f"Unexpected sandbox_options for {backend}: {sorted(opts)}")
            return BubblewrapMLSandbox(
                python_executable=py,
                memory_limit_mb=mem,
                nproc_limit=nproc,
                max_output_bytes=cap,
            )

        if backend == "local_venv_unsafe":
            logger.warning(
                "MLScientistEnvironment configured with sandbox_backend='local_venv_unsafe': "
                "model-written Python is NOT namespace-isolated (use only for trusted unit tests)."
            )
            opts = dict(sandbox_options)
            py = opts.pop("python_executable", sandbox_python)
            mem = opts.pop("memory_limit_mb", memory_limit_mb)
            nproc = opts.pop("nproc_limit", nproc_limit)
            cap = opts.pop("max_output_bytes", max_output_bytes)
            if opts:
                raise TypeError(f"Unexpected sandbox_options for local_venv_unsafe: {sorted(opts)}")
            return LocalVenvMLSandbox(
                python_executable=py,
                memory_limit_mb=mem,
                nproc_limit=nproc,
                max_output_bytes=cap,
            )

        if backend == "modal":
            opts = dict(sandbox_options)
            image = opts.pop("image", None)
            if image is None:
                image = build_ml_modal_image()
            opts.setdefault("memory_mb", DEFAULT_MODAL_MEMORY_MB)
            opts.setdefault("memory_limit_mb", DEFAULT_MODAL_MEMORY_LIMIT_MB)
            return ModalSandbox(image=image, **opts)

        if backend == "baseten":
            return build_sandbox(backend="baseten", **sandbox_options)

        raise ValueError(
            f"Unknown MLScientistEnvironment sandbox_backend {backend!r}; "
            f"expected 'auto', 'bwrap', 'local_venv', 'modal', 'baseten', or 'local_venv_unsafe'"
        )

    def _build_tools_registry(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="run_python",
                description=(
                    "Execute pure Python 3 code (NOT bash/shell commands) in a fresh Python process inside the "
                    "isolated workspace (numpy, scipy, pandas, scikit-learn, lightgbm, xgboost, catboost). "
                    "Files written to disk persist across calls; in-memory variables do NOT persist."
                ),
                parameters=[
                    ToolParameter(name="code", type="string", description="Python source code to execute."),
                    ToolParameter(
                        name="timeout_s",
                        type="integer",
                        description="Wall-clock execution timeout in seconds (default 25).",
                        required=False,
                    ),
                ],
                handler=self._tool_run_python,
            )
        )
        registry.register(
            NativeTool(
                name="write_script",
                description="Write a Python script or text file at a relative path inside the workspace.",
                parameters=[
                    ToolParameter(
                        name="path",
                        type="string",
                        description="Relative path inside the workspace (e.g. 'features.py' or 'src/train.py').",
                    ),
                    ToolParameter(name="content", type="string", description="Full file contents to write."),
                ],
                handler=self._tool_write_script,
            )
        )
        registry.register(
            NativeTool(
                name="log_experiment",
                description=(
                    "Record a structured modeling iteration with your hypothesis, validation strategy, "
                    "exact out-of-fold CV score, and diagnostic notes."
                ),
                parameters=[
                    ToolParameter(
                        name="hypothesis",
                        type="string",
                        description="What change or modeling hypothesis was tested.",
                    ),
                    ToolParameter(
                        name="cv_strategy",
                        type="string",
                        description="Cross-validation split scheme used (e.g. '5-fold GroupKFold by borrower_id').",
                    ),
                    ToolParameter(
                        name="cv_score",
                        type="number",
                        description="Measured out-of-fold cross-validation score on the competition metric.",
                    ),
                    ToolParameter(
                        name="notes",
                        type="string",
                        description="Key findings, feature importances, or next steps.",
                        required=False,
                    ),
                ],
                handler=self._tool_log_experiment,
            )
        )
        registry.register(
            NativeTool(
                name="submit_final",
                description=(
                    "Validate the final submission CSV (exact columns, row count, ID alignment, no NaNs/infs) "
                    "and finish the competition episode."
                ),
                parameters=[
                    ToolParameter(
                        name="submission_path",
                        type="string",
                        description="Relative path to the submission CSV (default 'submission.csv').",
                        required=False,
                    ),
                    ToolParameter(
                        name="summary",
                        type="string",
                        description="Brief summary of final pipeline, CV score, and key insights.",
                        required=False,
                    ),
                ],
                handler=self._tool_submit_final,
            )
        )
        return registry

    def _active_state(self) -> _EpisodeState:
        state = _ACTIVE_ML_STATE.get()
        if state is None:
            raise SandboxInfraError("MLScientistEnvironment tool called outside an active episode binding")
        return state

    def _result_from_call(self, tc: NativeToolCall, outcome: str | Exception) -> NativeToolResult:
        if isinstance(outcome, _MLToolFailure):
            return NativeToolResult(
                tool_call_id=tc.id,
                name=tc.name,
                content=self._truncate_observation(str(outcome)),
                success=False,
                refused=False,
                sandbox_fault=None,
            )
        return super()._result_from_call(tc, outcome)

    def _tool_run_python(self, code: str, timeout_s: int | None = None) -> str:
        state = self._active_state()
        raw_timeout = self.default_python_timeout_s if timeout_s is None else int(timeout_s)
        timeout = float(min(self.max_python_timeout_s, max(1, raw_timeout)))
        result = state.session.run(code, timeout=timeout, language="python")
        state.python_runs.append({"code": code, "ok": result.ok, "returncode": result.returncode})

        if result.agent_fault:
            raise SandboxAgentFault(result.agent_fault)
        if result.error:
            raise SandboxInfraError(f"sandbox backend failure: {result.error}")

        parts: list[str] = []
        if result.stdout:
            parts.append(result.stdout.rstrip())
        if result.stderr:
            parts.append(f"[stderr]\n{result.stderr.rstrip()}")

        if result.timed_out:
            parts.insert(0, f"Error: execution exceeded {timeout:g}s timeout")
            raise _MLToolFailure("\n".join(parts))

        if result.returncode not in (0, None):
            killed = signal_description(result.returncode)
            header = f"Error: {killed}" if killed else f"Error: process exited with code {result.returncode}"
            parts.insert(0, header)
            raise _MLToolFailure("\n".join(parts))

        return "\n".join(parts) if parts else "(no output, exit code 0)"

    def _tool_write_script(self, path: str, content: str) -> str:
        state = self._active_state()
        normalized = path.replace("\\", "/").lstrip("./")
        try:
            SandboxSession.reject_unsafe_path(path)
        except ValueError as exc:
            raise ToolArgumentError(f"write_script: {exc}") from None
        if normalized in _PROTECTED_INPUT_FILES or normalized.startswith("data/"):
            raise ToolArgumentError(f"write_script: refusing to overwrite read-only competition input {path!r}")
        try:
            state.session.write_file(path, content)
        except ValueError as exc:
            raise ToolArgumentError(f"write_script: {exc}") from None
        state.written_scripts[normalized] = len(content.encode("utf-8"))
        n_lines = content.count("\n") + (1 if content else 0)
        return f"Wrote {normalized} ({len(content)} chars, {n_lines} lines)."

    def _tool_log_experiment(
        self,
        hypothesis: str,
        cv_strategy: str,
        cv_score: float,
        notes: str = "",
    ) -> str:
        trajectory = self.active_trajectory()
        state = self._active_state()
        try:
            score_val = float(cv_score)
        except (TypeError, ValueError):
            raise ToolArgumentError(f"log_experiment: cv_score must be a finite number, got {cv_score!r}") from None
        if not math.isfinite(score_val):
            raise ToolArgumentError(f"log_experiment: cv_score must be finite, got {cv_score!r}")

        experiments: list[dict[str, Any]] = trajectory.info.setdefault("ml_experiments", []) if trajectory else []
        entry = {
            "step": len(experiments) + 1,
            "turn": trajectory.num_turns if trajectory else 0,
            "hypothesis": str(hypothesis).strip(),
            "cv_strategy": str(cv_strategy).strip(),
            "cv_score": score_val,
            "notes": str(notes).strip(),
        }
        experiments.append(entry)

        scores = [e["cv_score"] for e in experiments]
        best = max(scores) if state.spec.higher_is_better else min(scores)
        return (
            f"Logged experiment #{entry['step']} ({state.spec.metric_name}={score_val:.6f}, "
            f"best_logged_cv={best:.6f})."
        )

    def _read_bounded_submission(self, session: SandboxSession, submission_path: str) -> tuple[str | None, str | None]:
        """Check file size BEFORE reading to prevent memory exhaustion on oversized CSVs."""
        try:
            SandboxSession.reject_unsafe_path(submission_path)
        except ValueError as exc:
            return None, f"invalid submission path: {exc}"

        size_fn = getattr(session, "file_size", None)
        if callable(size_fn):
            size_bytes = size_fn(submission_path)
            if size_bytes is None:
                return None, "submission file does not exist in workspace"
            if size_bytes > self.max_submission_bytes:
                return None, (
                    f"submission file exceeds {self.max_submission_bytes // MIB} MiB size limit ({size_bytes:,} bytes)"
                )
        try:
            csv_text = session.read_file(submission_path)
        except ValueError as exc:
            return None, f"invalid submission path: {exc}"
        return csv_text, None

    def _tool_submit_final(self, submission_path: str = "submission.csv", summary: str = "") -> str:
        state = self._active_state()
        trajectory = self.active_trajectory()
        csv_text, read_err = self._read_bounded_submission(state.session, submission_path)
        if read_err is not None:
            preds, err = None, read_err
        else:
            preds, err = _validate_submission_csv(csv_text, state.spec, max_submission_bytes=self.max_submission_bytes)

        state.submitted = True
        state.submission_path = submission_path
        state.submission_summary = str(summary or "")
        state.submission_preds = preds
        state.submission_valid = err is None
        state.submission_error = err

        if trajectory is not None:
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["ml_used_submit_tool"] = True
            trajectory.info["final_response"] = state.submission_summary or f"Submitted {submission_path}"

        if err is not None:
            raise _MLToolFailure(f"Submission validation failed for '{submission_path}': {err}. Episode finished.")
        return (
            f"Submission '{submission_path}' validated ({len(state.spec.test_ids):,} rows, "
            f"exact columns & ID alignment, finite predictions). Episode finished."
        )

    def _resolve_competition_spec(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any],
    ) -> CompetitionSpec:
        if isinstance(context.get("task_spec"), CompetitionSpec):
            return context["task_spec"]

        manifest_path = context.get("manifest_path") or self.real_world_manifest_path
        if manifest_path is not None:
            return load_competition_from_manifest(
                manifest_path,
                task_id=context.get("manifest_task_id") or context.get("task_id"),
                index=int(context.get("manifest_index", 0)),
            )

        seed = int(context["seed"]) if "seed" in context and context["seed"] is not None else _seed_from_prompt(prompt)
        tier = int(context.get("tier", self.default_tier))
        challenges = context.get("challenges")
        domain_id = context.get("domain_id")
        metric_name = context.get("metric_name")
        salt = context.get("grader_salt") if context.get("grader_salt") is not None else self.grader_salt
        return generate_competition(
            seed=seed,
            tier=tier,
            challenges=challenges,
            domain_id=domain_id,
            metric_name=metric_name,
            grader_salt=salt,
            use_sandbox_baseline=self.use_sandbox_baseline,
            baseline_python=self.sandbox_python,
        )

    def _prepare_episode_sync(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None,
    ) -> Trajectory:
        raw_ctx = dict(context or {})
        spec = self._resolve_competition_spec(prompt, raw_ctx)
        # Never copy host-only grading objects (task_spec, y_test, grader_salt) into trajectory.info["context"]!
        sanitized_ctx = {k: v for k, v in raw_ctx.items() if k not in _SECRET_CONTEXT_KEYS}

        session = self.sandbox.open_session()
        try:
            seed_ro = getattr(session, "seed_readonly_file", None)
            for rel_path, content in spec.files.items():
                if callable(seed_ro):
                    seed_ro(rel_path, content)
                else:
                    session.write_file(rel_path, content)
        except Exception:
            session.close()
            raise

        state_key = uuid.uuid4().hex
        self._episode_states[state_key] = _EpisodeState(spec=spec, session=session)

        effective_prompt: str | list[dict[str, str]] = prompt
        if self.inject_problem_in_prompt:
            if isinstance(prompt, str):
                if spec.task_id not in prompt and spec.target_col not in prompt:
                    prefix = f"{prompt.strip()}\n\n" if prompt.strip() else ""
                    effective_prompt = f"{prefix}{spec.problem_md}"
            elif isinstance(prompt, list) and not prompt:
                effective_prompt = spec.problem_md

        trajectory = super()._reset_single(effective_prompt, sanitized_ctx)
        trajectory.info["_ml_state_key"] = state_key
        trajectory.info["ml_experiments"] = []
        trajectory.info["ml_challenges"] = list(spec.challenges)
        trajectory.info["ml_task_id"] = spec.task_id
        trajectory.info["seed"] = sanitized_ctx.get("seed") if isinstance(sanitized_ctx, dict) else None
        trajectory.info["tier"] = getattr(spec, "tier", sanitized_ctx.get("tier") if isinstance(sanitized_ctx, dict) else None)
        trajectory.info["ml_metric_name"] = spec.metric_name
        trajectory.info["ml_baseline_kind"] = spec.baseline_kind
        trajectory.info["ml_used_submit_tool"] = False
        return trajectory

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        return self._prepare_episode_sync(prompt, context)

    async def _reset_single_async(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        return await asyncio.to_thread(self._prepare_episode_sync, prompt, context)

    def _register_episode(self, episode_id: int, trajectory: Trajectory, context: dict[str, Any] | None) -> Any:
        step = super()._register_episode(episode_id, trajectory, context)
        state_key = trajectory.info.get("_ml_state_key")
        if state_key is not None:
            self._episode_id_to_key[episode_id] = state_key
        return step

    def _state_for(self, trajectory: Trajectory) -> _EpisodeState:
        state_key = trajectory.info.get("_ml_state_key")
        if state_key is None:
            eid = trajectory.info.get("episode_id")
            if eid is not None:
                state_key = self._episode_id_to_key.get(eid)
        state = self._episode_states.get(state_key) if state_key is not None else None
        if state is None:
            raise RuntimeError("Missing MLScientistEnvironment episode state for trajectory")
        return state

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            token = _ACTIVE_ML_STATE.set(self._state_for(trajectory))
            try:
                yield
            finally:
                _ACTIVE_ML_STATE.reset(token)

    def _append_turn_budget_footer(
        self,
        results: list[NativeToolResult],
        trajectory: Trajectory,
        state: _EpisodeState,
    ) -> list[NativeToolResult]:
        """Append a concise turn-budget reminder to the last tool result of an active turn."""
        if state.submitted or not results:
            return results
        used = max(1, int(trajectory.num_turns))
        remaining = max(0, int(self.max_turns) - used)
        if remaining == 0:
            return results
        if remaining == 1:
            footer = (
                f"\n[Budget: Turn {used}/{self.max_turns} complete — FINAL TURN NEXT. "
                "Call ONLY `submit_final` on your next turn (do NOT call `run_python` or `log_experiment`, "
                "or your episode will end without submitting)!]"
            )
        elif remaining == 2:
            footer = (
                f"\n[Budget: Turn {used}/{self.max_turns} complete — 2 turns left. "
                "Write and verify your final `submission.csv` on your NEXT turn so your final turn is free to call `submit_final`.]"
            )
        else:
            footer = f"\n[Budget: Turn {used}/{self.max_turns} complete — {remaining} turns remaining.]"
        last = results[-1]
        updated = list(results)
        max_obs = int(getattr(self, "max_observation_chars", 0) or 0)
        base_content = last.content
        if max_obs > 0 and len(base_content) + len(footer) > max_obs:
            keep = max(0, max_obs - len(footer) - 24)
            base_content = base_content[:keep] + "\n...[truncated]"
        updated[-1] = dataclasses.replace(last, content=f"{base_content}{footer}")
        return updated

    def _execute_tool_calls(
        self,
        tool_calls: list[NativeToolCall],
        trajectory: Trajectory,
    ) -> tuple[list[NativeToolResult], float]:
        """Run tool calls sequentially; once ``submit_final`` fires, skip remaining calls in the same turn."""
        results: list[NativeToolResult] = []
        reward = 0.0
        state = self._state_for(trajectory)
        with self._episode_binding(trajectory):
            for tc in tool_calls[: self.max_tool_calls_per_turn]:
                if state.submitted:
                    results.append(
                        NativeToolResult(
                            tool_call_id=tc.id,
                            name=tc.name,
                            content="Skipped: episode already submitted.",
                            success=False,
                            refused=False,
                            skipped_after_terminal=True,
                        )
                    )
                    continue
                tool = self.registry.get(tc.name)
                if not tool:
                    result = self._unknown_tool_result(tc)
                else:
                    try:
                        bound = self._admit_tool_call(tool, tc.arguments, trajectory)
                        outcome = tool.execute(**bound)
                    except Exception as exc:
                        outcome = exc
                    result = self._result_from_call(tc, outcome)
                reward += self._account_tool_result(result, trajectory)
                results.append(result)
        results = self._append_turn_budget_footer(results, trajectory, state)
        return results, reward

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        state = self._state_for(trajectory)
        if state.submitted and not outcome.done:
            return StepOutcome(
                trajectory=outcome.trajectory,
                reward=outcome.reward,
                done=True,
                truncated=False,
                info=outcome.info,
            )
        return outcome

    async def _execute_tool_calls_async(
        self,
        tool_calls: list[NativeToolCall],
        trajectory: Trajectory,
    ) -> tuple[list[NativeToolResult], float]:
        """Run tool calls sequentially; once ``submit_final`` fires, skip remaining calls in the same turn."""
        results: list[NativeToolResult] = []
        reward = 0.0
        state = self._state_for(trajectory)
        with self._episode_binding(trajectory):
            for tc in tool_calls[: self.max_tool_calls_per_turn]:
                if state.submitted:
                    results.append(
                        NativeToolResult(
                            tool_call_id=tc.id,
                            name=tc.name,
                            content="Skipped: episode already submitted.",
                            success=False,
                            refused=False,
                            skipped_after_terminal=True,
                        )
                    )
                    continue
                tool = self.registry.get(tc.name)
                if not tool:
                    result = self._unknown_tool_result(tc)
                else:
                    try:
                        bound = self._admit_tool_call(tool, tc.arguments, trajectory, for_async=True)
                        outcome = await tool.execute_async(**bound)
                    except Exception as exc:
                        outcome = exc
                    result = self._result_from_call(tc, outcome)
                reward += self._account_tool_result(result, trajectory)
                results.append(result)
        results = self._append_turn_budget_footer(results, trajectory, state)
        return results, reward

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        outcome = await super()._step_single_async(trajectory, action, context)
        state = self._state_for(trajectory)
        if state.submitted and not outcome.done:
            return StepOutcome(
                trajectory=outcome.trajectory,
                reward=outcome.reward,
                done=True,
                truncated=False,
                info=outcome.info,
            )
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        state = self._state_for(trajectory)
        spec = state.spec

        if not state.submitted and self.allow_implicit_submission and trajectory.info.get(COMPLETED_KEY):
            csv_text, read_err = self._read_bounded_submission(state.session, "submission.csv")
            if read_err is not None:
                preds, err = None, read_err
            else:
                preds, err = _validate_submission_csv(csv_text, spec, max_submission_bytes=self.max_submission_bytes)
            state.submission_preds = preds
            state.submission_valid = err is None
            state.submission_error = err

        experiments: list[dict[str, Any]] = trajectory.info.get("ml_experiments") or []
        trajectory.info["ml_final_code_summary"] = _summarize_final_code(state)
        trajectory.info["ml_challenges"] = list(spec.challenges)
        trajectory.info["outcome/baseline_score"] = float(spec.s_base)
        trajectory.info["ml_submission_error"] = state.submission_error

        if not state.submission_valid or state.submission_preds is None:
            trajectory.info["outcome/valid_submission"] = 0.0
            trajectory.info["outcome/beat_baseline"] = 0.0
            trajectory.info["outcome/test_score"] = None
            trajectory.info["outcome/skill_reward"] = 0.0
            trajectory.info["outcome/cv_test_gap"] = None
            trajectory.info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        try:
            test_score = float(
                evaluate_metric(
                    spec.metric_name,
                    spec.y_test,
                    state.submission_preds,
                    task_type=spec.task_type,
                    class_labels=spec.class_labels,
                )
            )
            if not math.isfinite(test_score):
                raise ValueError(f"Non-finite test score: {test_score!r}")
        except Exception as exc:
            logger.warning("Failed evaluating %s submission: %s", spec.task_id, exc)
            trajectory.info["ml_submission_error"] = f"metric evaluation error: {exc}"
            trajectory.info["outcome/valid_submission"] = 0.0
            trajectory.info["outcome/beat_baseline"] = 0.0
            trajectory.info["outcome/test_score"] = None
            trajectory.info["outcome/skill_reward"] = 0.0
            trajectory.info["outcome/cv_test_gap"] = None
            trajectory.info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        skill_reward = compute_skill_reward(
            test_score,
            s_dummy=spec.s_dummy,
            s_base=spec.s_base,
            s_ceiling=spec.s_ceiling,
            higher_is_better=spec.higher_is_better,
        )
        beat_base = beat_baseline(test_score, spec.s_base, spec.higher_is_better)

        cv_test_gap: float | None = None
        if experiments:
            last_cv = float(experiments[-1]["cv_score"])
            cv_test_gap = float(abs(last_cv - test_score))

        trajectory.info["outcome/valid_submission"] = 1.0
        trajectory.info["outcome/beat_baseline"] = 1.0 if beat_base else 0.0
        trajectory.info["outcome/test_score"] = test_score
        trajectory.info["outcome/skill_reward"] = float(skill_reward)
        trajectory.info["outcome/cv_test_gap"] = cv_test_gap
        trajectory.info[SOLVE_RATE_KEY] = 1.0 if beat_base else 0.0
        return EpisodeGrade(objective=float(skill_reward))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        metrics["outcome/valid_submission"] = float(info.get("outcome/valid_submission", 0.0))
        metrics["outcome/beat_baseline"] = float(info.get("outcome/beat_baseline", 0.0))
        metrics["outcome/skill_reward"] = float(info.get("outcome/skill_reward", 0.0))
        metrics[SOLVE_RATE_KEY] = float(info.get(SOLVE_RATE_KEY, 0.0))
        if isinstance(info.get("outcome/baseline_score"), (int, float)) and math.isfinite(
            info["outcome/baseline_score"]
        ):
            metrics["outcome/baseline_score"] = float(info["outcome/baseline_score"])
        if isinstance(info.get("outcome/test_score"), (int, float)) and math.isfinite(info["outcome/test_score"]):
            metrics["outcome/test_score"] = float(info["outcome/test_score"])
        if isinstance(info.get("outcome/cv_test_gap"), (int, float)) and math.isfinite(info["outcome/cv_test_gap"]):
            metrics["outcome/cv_test_gap"] = float(info["outcome/cv_test_gap"])
        metrics["episode/ml_experiments_logged"] = float(len(info.get("ml_experiments") or []))
        metrics["episode/ml_used_submit_tool"] = 1.0 if info.get("ml_used_submit_tool") else 0.0
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        state_key = self._episode_id_to_key.pop(episode_id, None)
        if state_key is not None:
            state = self._episode_states.pop(state_key, None)
            if state is not None:
                state.session.close()

    def close(self) -> None:
        for state in self._episode_states.values():
            state.session.close()
        self._episode_states.clear()
        self._episode_id_to_key.clear()
        if self._owns_sandbox:
            self.sandbox.close()
        super().close()

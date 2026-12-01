"""Execution and artifact contracts for externally managed sandboxes."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class SandboxExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_ms: int = 0


@dataclass(frozen=True)
class SandboxArtifact:
    path: str
    sha256: str
    size_bytes: int
    content_type: str = "application/octet-stream"


@runtime_checkable
class SandboxBackendProtocol(Protocol):
    def exec(
        self, cmd: str | Sequence[str], *, timeout_s: float = 60.0, cwd: str | None = None,
    ) -> SandboxExecResult: ...

    def read_file(self, path: str, *, max_bytes: int = 262_144) -> bytes: ...

    def write_file(self, path: str, content: bytes | str) -> None: ...

    def export_artifact(self, path: str) -> SandboxArtifact: ...

    def destroy(self) -> None: ...


_backend: ContextVar[SandboxBackendProtocol | None] = ContextVar("sandbox_backend", default=None)


def current_sandbox_backend() -> SandboxBackendProtocol | None:
    return _backend.get()


@contextmanager
def bind_sandbox_backend(backend: SandboxBackendProtocol | None) -> Iterator[None]:
    """Bind the backend to this context. The caller retains lifecycle ownership."""
    token = _backend.set(backend)
    try:
        yield
    finally:
        _backend.reset(token)

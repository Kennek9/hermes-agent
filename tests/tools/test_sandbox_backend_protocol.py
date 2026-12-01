"""The protocol accepts structural implementations with scoped caller ownership."""

from contextvars import Context
from dataclasses import FrozenInstanceError
from hashlib import sha256

import pytest

from tools.sandbox_backend import (
    SandboxArtifact, SandboxBackendProtocol, SandboxExecResult,
    bind_sandbox_backend, current_sandbox_backend,
)


class MemorySandbox:
    def __init__(self):
        self.files = {}

    def exec(self, cmd, *, timeout_s=60.0, cwd=None):
        return SandboxExecResult(0, str(cmd), "")

    def read_file(self, path, *, max_bytes=262_144):
        return self.files[path][:max_bytes]

    def write_file(self, path, content):
        self.files[path] = content.encode() if isinstance(content, str) else content

    def export_artifact(self, path):
        content = self.read_file(path)
        return SandboxArtifact(path, sha256(content).hexdigest(), len(content))

    def destroy(self):
        self.files.clear()


def test_structural_backend_respects_binding_scope_and_caller_ownership():
    backend = MemorySandbox()
    assert isinstance(backend, SandboxBackendProtocol)
    assert not isinstance(object(), SandboxBackendProtocol)
    assert current_sandbox_backend() is None
    with bind_sandbox_backend(backend):
        current = current_sandbox_backend()
        assert current is backend
        current.write_file("/result", "hello")
        assert current.read_file("/result", max_bytes=2) == b"he"
        artifact = current.export_artifact("/result")
        assert artifact.size_bytes == 5
        assert artifact.content_type == "application/octet-stream"
        result = current.exec(["echo", "hello"])
        assert (result.exit_code, result.timed_out, result.duration_ms) == (0, False, 0)
        with pytest.raises(FrozenInstanceError):
            artifact.path = "/other"
        with pytest.raises(FrozenInstanceError):
            result.exit_code = 1
        assert Context().run(current_sandbox_backend) is None
        with pytest.raises(RuntimeError), bind_sandbox_backend(None):
            assert current_sandbox_backend() is None
            raise RuntimeError
        assert current_sandbox_backend() is backend
    assert current_sandbox_backend() is None
    assert backend.read_file("/result") == b"hello"

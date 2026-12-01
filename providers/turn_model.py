"""Validated model targets for one runtime turn."""

from dataclasses import dataclass
import re

from agent.secret_scope import get_secret


class InvalidModelOverride(ValueError):
    """A configuration error whose message excludes the supplied values."""


@dataclass(frozen=True)
class ModelTarget:
    model: str
    provider: str | None = None
    api_mode: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    reasoning_effort: str | None = None
    max_latency_ms: int | None = None

    def resolve(self, defaults, api_key):
        from hermes_cli.runtime_provider import resolve_runtime_provider

        if self.provider is None and self.base_url is None:
            return (
                defaults["provider"], defaults["base_url"], self.api_mode or defaults["api_mode"],
                api_key if self.api_key_env else defaults["api_key"],
            )
        provider = self.provider or defaults["requested_provider"] or defaults["provider"]
        if provider == "openai_compatible":
            provider = "custom"
        runtime = resolve_runtime_provider(
            requested=provider, explicit_base_url=self.base_url, explicit_api_key=api_key,
            target_model=self.model,
        )
        mode = self.api_mode or runtime["api_mode"]
        if mode == "codex_app_server":
            raise ValueError("The app server runtime cannot be used as a per-request target")
        return runtime["provider"], runtime["base_url"], mode, api_key if self.api_key_env else runtime["api_key"]

    def credential(self):
        if self.api_key_env is None:
            return None
        key = get_secret(self.api_key_env)
        if not key:
            raise ValueError("Model override credential is unavailable")
        return key


def parse_model_override(value: dict) -> tuple[ModelTarget, ...]:
    from hermes_cli.runtime_provider import _parse_api_mode

    if not isinstance(value, dict):
        raise InvalidModelOverride("model_override must be a mapping")
    targets = value.get("fallback_targets", [])
    if not isinstance(targets, list) or len(targets) > 3:
        raise InvalidModelOverride("model_override accepts up to three fallback targets")
    parsed = []
    for item in [{k: v for k, v in value.items() if k != "fallback_targets"}, *targets]:
        if not isinstance(item, dict) or item.keys() - ModelTarget.__dataclass_fields__.keys():
            raise InvalidModelOverride("Invalid model override target fields")
        model = item.get("model")
        if not isinstance(model, str) or not model.strip():
            raise InvalidModelOverride("A model override target requires a model")
        for field in ("provider", "api_mode", "base_url", "api_key_env", "reasoning_effort"):
            name = item.get(field)
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise InvalidModelOverride(f"Invalid model override {field}")
        env = item.get("api_key_env")
        if env is not None and not re.fullmatch(r"[A-Z][A-Z0-9_]{2,63}", env):
            raise InvalidModelOverride("Invalid model override environment variable name")
        if item.get("reasoning_effort") not in (None, "none", "low", "medium", "high", "xhigh"):
            raise InvalidModelOverride("Invalid model override reasoning effort")
        latency = item.get("max_latency_ms")
        if latency is not None and (type(latency) is not int or latency <= 0):
            raise InvalidModelOverride("Model override latency must be a positive integer")
        api_mode = _parse_api_mode(item.get("api_mode"))
        if item.get("api_mode") is not None and api_mode in (None, "codex_app_server"):
            raise InvalidModelOverride("Invalid model override API mode")
        parsed.append(ModelTarget(**{**item, "api_mode": api_mode}))
    return tuple(parsed)

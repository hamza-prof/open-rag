"""Plugin registry — maps ``(kind, name) -> PluginSpec(cls, config_model)``.

Two population paths:
- ``@register`` decorator (built-in plugins, registered in their milestone M4–M9) → the
  module-level ``default_registry``.
- ``load_plugins(kind)`` via ``importlib.metadata`` entry points (external
  ``openrag-<x>`` packages), group ``openrag.<plural>`` (``sources``, ``parsers``,
  ``chunkers``, ``metadata``, ``embedders``, ``stores``). Each entry point's ``.load()`` is
  isolated: a broken import is logged and skipped, never killing discovery (edge 8.4). A
  loaded class must expose ``__config_model__`` or it's skipped with a warning (so a plain
  utility class advertised under the group doesn't register).

Duplicate ``(kind, name)``: last registration wins, with a warning (so a built-in can override
a buggy external, and re-registration is idempotent-ish).

``build(kind, name, raw_cfg)`` validates ``raw_cfg`` against the spec's ``config_model`` and
calls ``spec.cls(cfg)``. ``validate_pipeline(settings)`` builds every stage from a ``Settings``
so an unknown-but-valid-type config (e.g. ``type: ollama`` before M8) fails at startup, not
first use (edge 8.6). Contract conformance — not the base class — is the real gate; the
registry is agnostic to whether ``cls`` subclasses the ABC or only satisfies the Protocol.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

from pydantic import BaseModel

from open_rag.config.settings import Settings

__all__ = ["PluginSpec", "PluginRegistry", "register", "default_registry"]

_log = logging.getLogger("open_rag.registry")

# singular stage kind -> plural entry-point group suffix
_PLURAL: dict[str, str] = {
    "source": "sources",
    "parser": "parsers",
    "metadata": "metadata",
    "chunker": "chunkers",
    "embedder": "embedders",
    "store": "stores",
    "generator": "generators",
    "evaluator": "evaluators",
}

# (settings.pipeline attr, registry kind) for every stage — attr == kind for all six.
_STAGES: tuple[tuple[str, str], ...] = (
    ("source", "source"),
    ("parser", "parser"),
    ("metadata", "metadata"),
    ("chunker", "chunker"),
    ("embedder", "embedder"),
    ("store", "store"),
)


@dataclass(frozen=True, slots=True)
class PluginSpec:
    """A registered plugin: its class + the Pydantic config model that configures it."""

    cls: type
    config_model: type[BaseModel]


class PluginRegistry:
    """``(kind, name) -> PluginSpec`` with entry-point discovery + fail-fast validation."""

    def __init__(self) -> None:
        self._specs: dict[tuple[str, str], PluginSpec] = {}
        self._loaded_kinds: set[str] = set()

    def register(self, kind: str, name: str, cls: type, config_model: type[BaseModel]) -> None:
        """Register ``cls`` under ``(kind, name)``. Duplicate ``(kind, name)`` logs a warning and
        keeps the last registration."""
        key = (kind, name)
        spec = PluginSpec(cls=cls, config_model=config_model)
        # The identical spec again (a built-in's @register + its own entry point) is not a
        # duplicate; only a *different* class under the same name warrants the warning.
        if key in self._specs and self._specs[key] != spec:
            _log.warning("duplicate plugin %s/%s — last registration wins", kind, name)
        self._specs[key] = spec

    def load_plugins(self, kind: str) -> None:
        """Discover external plugins for ``kind`` via entry points. Idempotent per kind. A broken
        entry point is logged and skipped (edge 8.4); it never raises."""
        if kind in self._loaded_kinds:
            return
        group = f"openrag.{_PLURAL[kind]}"
        try:
            eps = entry_points().select(group=group)
        except Exception as exc:  # unreadable group metadata — never fatal
            _log.warning("entry_points group %s unreadable: %s", group, exc)
            self._loaded_kinds.add(kind)
            return
        for ep in eps:
            try:
                cls = ep.load()
            except Exception as exc:  # ImportError, AttributeError, … — isolate (edge 8.4)
                _log.warning("plugin %s/%s failed to load (skipped): %s", kind, ep.name, exc)
                continue
            cfg_model = getattr(cls, "__config_model__", None)
            if cfg_model is None:
                _log.warning("plugin %s/%s missing __config_model__ (skipped)", kind, ep.name)
                continue
            self.register(kind, ep.name, cls, cfg_model)
        self._loaded_kinds.add(kind)

    def get(self, kind: str, name: str) -> PluginSpec:
        """Return the spec for ``(kind, name)``. Missing → ``KeyError`` listing available names."""
        spec = self._specs.get((kind, name))
        if spec is None:
            available = sorted(self.names(kind))
            raise KeyError(f"unknown {kind} plugin {name!r}; available: {available}")
        return spec

    def names(self, kind: str) -> list[str]:
        """Registered names for ``kind`` (unsorted order is registration order)."""
        return [n for (k, n) in self._specs if k == kind]

    def build(
        self,
        kind: str,
        name: str,
        raw_cfg: dict[str, Any],
        **extra_kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Validate ``raw_cfg`` against the spec's config model and instantiate the plugin."""
        spec = self.get(kind, name)
        cfg = spec.config_model.model_validate(raw_cfg)
        return spec.cls(cfg, **extra_kwargs)

    def validate_pipeline(self, settings: Settings) -> None:
        """Fail-fast at startup: build every stage from ``settings``. Raises ``KeyError`` (via
        ``get``) if a stage's ``type`` is not registered (edge 8.6)."""
        pipeline = settings.pipeline
        for attr, kind in _STAGES:
            stage_cfg = getattr(pipeline, attr)
            self.build(kind, stage_cfg.type, stage_cfg.model_dump())


def register(kind: str, name: str, *, config_model: type[BaseModel]) -> Callable[[type], type]:
    """Class decorator that registers the decorated class on the default registry."""

    def decorator(cls: type) -> type:
        default_registry.register(kind, name, cls, config_model)
        return cls

    return decorator


default_registry = PluginRegistry()

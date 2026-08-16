"""Shared helper for the interface ABCs' ``__init_subclass__`` enforcement.

Each stage ABC enforces that concrete subclasses override every abstract
member at *class-definition* time (not merely at instantiation, which is
what ``ABC`` alone guarantees). This catches an incomplete plugin the moment
it is defined. The check uses ``__isabstractmethod__`` so a genuine concrete
override passes and a still-abstract inherited member fails.

Note: intermediate *abstract* subclasses (a subclass that intentionally
leaves some members abstract) are not supported by this enforcement —
override the member and raise ``NotImplementedError`` instead, or compose
rather than inherit. No such intermediate subclasses are planned in the
OpenRAG roadmap.
"""

from __future__ import annotations

__all__ = ["enforce_overrides"]


def enforce_overrides(cls: type, base: type, names: tuple[str, ...]) -> None:
    """Raise ``TypeError`` if ``cls`` leaves any of ``base``'s abstract ``names`` un-overridden."""
    for name in names:
        attr = getattr(cls, name, None)
        if getattr(attr, "__isabstractmethod__", False):
            raise TypeError(f"{cls.__name__} must override {base.__name__}.{name}")

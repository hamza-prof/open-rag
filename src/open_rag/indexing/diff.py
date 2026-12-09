"""Chunk-set diff for incremental indexing (impl-plan §10.2).

``diff_chunk_sets`` compares two chunk sets keyed on ``pos_key`` (``core.ids.pos_key``:
``{doc_id}::{section}::{chunk_index}``) using ``content_hash``:

- ``added`` — pos in new only → embed + upsert.
- ``removed`` — pos in old only → delete the old vector. A position whose chunk *moved*
  (same ``chunk_id`` at a different ``pos_key``) is excluded: it lands in ``reordered`` instead,
  which is a metadata-only update (same vector id, zero embedding, zero deletion).
- ``changed`` — same pos, different content hash **or** a rekey (same hash, new chunk_id because
  ``strategy_version`` changed — the store's point id changes with it) → delete old, re-embed new.
- ``unchanged`` — same pos, identical ``chunk_id`` + ``content_hash`` → untouched.
- ``reordered`` — same ``chunk_id`` at a new position → ``set_payload`` metadata-only update.

Values are ``ChunkRef`` — the (pos_key, chunk_id, content_hash) identity triple. The state store's
chunk index and the freshly chunked pipeline output both produce them (a ``Chunk`` carries all
three fields).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = ["ChunkRef", "ChunkPair", "Diff", "diff_chunk_sets"]


@dataclass(frozen=True, slots=True)
class ChunkRef:
    """The immutable per-chunk identity the diff keys on."""

    pos_key: str
    chunk_id: str
    content_hash: str
    text: str = field(default="", compare=False)
    section: str = field(default="", compare=False)


@dataclass(frozen=True, slots=True)
class ChunkPair:
    """A ``changed`` entry: the old identity at this pos (to delete) and the new (to embed)."""

    old: ChunkRef
    new: ChunkRef


@dataclass(frozen=True, slots=True)
class Diff:
    """Result of ``diff_chunk_sets``. ``removed``/``changed.old`` carry the OLD side (needed to
    delete vectors); every other field carries the NEW side (needed to embed/upsert)."""

    added: dict[str, ChunkRef] = field(default_factory=dict)
    removed: dict[str, ChunkRef] = field(default_factory=dict)
    changed: dict[str, ChunkPair] = field(default_factory=dict)
    unchanged: dict[str, ChunkRef] = field(default_factory=dict)
    reordered: dict[str, ChunkRef] = field(default_factory=dict)


def diff_chunk_sets(old: Mapping[str, ChunkRef], new: Mapping[str, ChunkRef]) -> Diff:
    """Diff two chunk sets keyed on ``pos_key``. Pure; copies inputs into fresh result dicts."""
    old_by_id = {ref.chunk_id: ref for ref in old.values()}

    added: dict[str, ChunkRef] = {}
    changed: dict[str, ChunkPair] = {}
    unchanged: dict[str, ChunkRef] = {}
    reordered: dict[str, ChunkRef] = {}

    for pos, ref in new.items():
        if ref.chunk_id in old_by_id and pos != old_by_id[ref.chunk_id].pos_key:
            # Same chunk, new position — wins over "changed" (a pure position swap is
            # metadata-only; classifying it as changed would re-embed unchanged content).
            reordered[pos] = ref
        elif (prev := old.get(pos)) is None:
            added[pos] = ref
        elif prev.chunk_id == ref.chunk_id and prev.content_hash == ref.content_hash:
            unchanged[pos] = ref
        else:
            changed[pos] = ChunkPair(old=prev, new=ref)

    moved_ids = {ref.chunk_id for ref in reordered.values()}
    removed: dict[str, ChunkRef] = {
        pos: ref for pos, ref in old.items() if pos not in new and ref.chunk_id not in moved_ids
    }

    return Diff(
        added=added, removed=removed, changed=changed, unchanged=unchanged, reordered=reordered
    )

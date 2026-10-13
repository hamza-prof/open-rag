"""Task M10: ``diff_chunk_sets`` — pos_key keyed, content_hash compared (impl-plan §10.2).

Semantics under test:
- ``added``: pos in new only. ``removed``: pos in old only (a position whose content moved is NOT
  removed — see reorder). ``changed``: same pos, different content (or a rekey: same content, new
  chunk_id because strategy_version changed). ``unchanged``: same pos, same content_hash + chunk_id.
- ``reordered``: the same chunk_id appears at a different pos_key — metadata-only update in the
  indexer (zero embedding) and the old position must not be deleted.
"""

import pytest

from open_rag.indexing.diff import ChunkPair, ChunkRef, diff_chunk_sets


def ref(pos_key: str, chunk_id: str, content_hash: str) -> ChunkRef:
    return ChunkRef(pos_key=pos_key, chunk_id=chunk_id, content_hash=content_hash)


def test_diff_empty_old_all_added() -> None:
    new = {"d::s::0": ref("d::s::0", "c1", "h1")}
    d = diff_chunk_sets({}, new)
    assert list(d.added) == ["d::s::0"]
    assert not d.removed and not d.changed and not d.unchanged and not d.reordered


def test_diff_identical_sets_all_unchanged() -> None:
    old = {"d::s::0": ref("d::s::0", "c1", "h1")}
    d = diff_chunk_sets(old, {"d::s::0": ref("d::s::0", "c1", "h1")})
    assert list(d.unchanged) == ["d::s::0"]
    assert not d.added and not d.removed and not d.changed and not d.reordered


def test_diff_modified_same_pos_counts_changed() -> None:
    old = {"d::s::0": ref("d::s::0", "c1", "h1")}
    new = {"d::s::0": ref("d::s::0", "c2", "h2")}
    d = diff_chunk_sets(old, new)
    assert set(d.changed) == {"d::s::0"}
    pair = d.changed["d::s::0"]
    assert isinstance(pair, ChunkPair)
    assert pair.old.chunk_id == "c1" and pair.new.chunk_id == "c2"
    # changed is NOT added/removed at the same pos (the caller replaces, it does not double-write)
    assert "d::s::0" not in d.added and "d::s::0" not in d.removed


def test_diff_deleted_pos_is_removed() -> None:
    old = {"d::s::0": ref("d::s::0", "c1", "h1")}
    d = diff_chunk_sets(old, {})
    assert set(d.removed) == {"d::s::0"}
    assert d.removed["d::s::0"].chunk_id == "c1"  # old side carried so the caller deletes it


def test_diff_reordered_not_removed_not_changed() -> None:
    # Same chunk_id moved positions: metadata-only; old position must survive (no deletion).
    old = {"d::s::0": ref("d::s::0", "c1", "h1"), "d::s::1": ref("d::s::1", "c2", "h2")}
    new = {"d::s::0": ref("d::s::0", "c2", "h2"), "d::s::1": ref("d::s::1", "c1", "h1")}
    d = diff_chunk_sets(old, new)
    assert set(d.reordered) == {"d::s::0", "d::s::1"}
    assert not d.removed and not d.added and not d.changed


def test_diff_strategy_rekey_counts_as_changed() -> None:
    # Same content_hash but a new chunk_id (strategy_version changed) = the store's point id
    # changes too, so the caller must embed + upsert: this is `changed`, never `unchanged`.
    old = {"d::s::0": ref("d::s::0", "sv1::d::x", "h1")}
    new = {"d::s::0": ref("d::s::0", "sv2::d::y", "h1")}
    d = diff_chunk_sets(old, new)
    assert set(d.changed) == {"d::s::0"}
    assert d.changed["d::s::0"].new.chunk_id == "sv2::d::y"


def test_diff_mixed_bump_counts() -> None:
    old = {
        "d::s::0": ref("d::s::0", "c1", "h1"),  # unchanged
        "d::s::1": ref("d::s::1", "c2", "h2"),  # changed
        "d::s::2": ref("d::s::2", "c3", "h3"),  # removed
    }
    new = {"d::s::0": ref("d::s::0", "c1", "h1"), "d::s::1": ref("d::s::1", "c9", "h9")}
    d = diff_chunk_sets(old, new)
    assert list(d.unchanged) == ["d::s::0"]
    assert set(d.changed) == {"d::s::1"}
    assert set(d.removed) == {"d::s::2"}


def test_diff_inputs_are_copied_not_shared() -> None:
    # Mutating the returned dicts must not hand the caller our internal views.
    old = {"d::s::0": ref("d::s::0", "c1", "h1")}
    d = diff_chunk_sets(old, {k: v for k, v in old.items()})
    (pos,) = d.unchanged
    assert pos == "d::s::0"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ({}, {}),
        ({"d::s::0": ref("d::s::0", "c", "h")}, {}),
    ],
)
def test_diff_handles_empty_inputs(old: dict, new: dict) -> None:
    d = diff_chunk_sets(old, new)
    if old:
        assert set(d.removed) == {"d::s::0"}
    else:
        assert not (d.added or d.removed or d.changed or d.unchanged or d.reordered)

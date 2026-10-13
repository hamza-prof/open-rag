"""StateStore contract suite (M10). Any ``StateStore`` implementation must pass this.

Concrete implementations subclass it and override the ``state`` fixture (SQLite on ``tmp_path``
here; future Postgres/backend impls add their own subclass + fixture).
"""

from __future__ import annotations

import pytest

from open_rag.core import DocumentRecord
from open_rag.indexing.diff import ChunkRef

_DOC = "d-1"


def make_record(
    doc_id: str = _DOC,
    path: str = "/tmp/doc.md",
    status: str = "in_progress",
    chunk_ids: list[str] | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        path=path,
        content_hash=f"hash-{doc_id}",
        metadata_hash=f"mhash-{doc_id}",
        status=status,  # type: ignore[arg-type]
        updated_at="2026-10-14T00:00:00",
        chunk_ids=chunk_ids or [],
    )


class StateStoreContract:
    """Shared assertions for any ``StateStore``. Subclass + override ``state`` to run it."""

    @pytest.fixture
    def state(self):  # noqa: ANN202  -- overridden by the concrete subclass
        raise NotImplementedError

    # -- documents ------------------------------------------------------------

    def test_doc_roundtrip_get(self, state):
        rec = make_record()
        state.upsert_doc(rec)
        got = state.get(_DOC)
        assert got is not None
        assert got == rec  # frozen dataclass equality: every field survives the row

    def test_get_missing_returns_none(self, state):
        assert state.get("nope") is None

    def test_get_by_path_maps_via_doc_paths(self, state):
        state.upsert_doc(make_record(path="/data/a.md"))
        got = state.get_by_path("/data/a.md")
        assert got is not None
        assert got.doc_id == _DOC
        assert state.get_by_path("/data/absent.md") is None

    def test_multiple_paths_same_doc(self, state):
        # Edge 7.6 foundation: same content (-> same doc_id) at two paths; both resolvable;
        # deleting ONE path keeps the document (refcount > 0).
        rec = make_record(path="/data/a.md")
        state.upsert_doc(rec)  # upsert auto-registers its own path
        state.add_path(rec.doc_id, "/data/copy.md")  # edge 7.6: second path, same content
        assert state.get_by_path("/data/copy.md").doc_id == _DOC
        state.remove_path(rec.doc_id, "/data/copy.md")
        assert state.get_by_path("/data/copy.md") is None
        assert state.get_by_path("/data/a.md").doc_id == _DOC

    def test_all_doc_ids_and_not_in(self, state):
        state.upsert_doc(make_record("d-1"))
        state.upsert_doc(make_record("d-2"))
        assert set(state.all_doc_ids()) == {"d-1", "d-2"}
        # Empty keep-list -> whole index (the "everything is new" edge).
        assert set(state.all_doc_ids_not_in([])) == {"d-1", "d-2"}
        assert state.all_doc_ids_not_in(["d-1"]) == ["d-2"]

    def test_upsert_doc_overwrites_by_id(self, state):
        state.upsert_doc(make_record(status="in_progress"))
        state.upsert_doc(make_record(status="committed"))
        assert state.get(_DOC).status == "committed"

    def test_delete_doc_removes_record_chunks_paths(self, state):
        rec = make_record()
        state.upsert_doc(rec)
        state.add_path(rec.doc_id, rec.path)
        state.replace_chunks(
            rec.doc_id,
            [ChunkRef(pos_key=f"{_DOC}::s::0", chunk_id=f"sv::{_DOC}::x", content_hash="h")],
        )
        state.delete_doc(_DOC)
        assert state.get(_DOC) is None
        assert state.get_by_path(rec.path) is None  # path row gone with it
        assert state.chunk_index(_DOC) == {}

    def test_delete_missing_doc_is_noop(self, state):
        state.delete_doc("ghost")  # must not raise

    # -- chunks ---------------------------------------------------------------

    def test_chunk_index_roundtrip(self, state):
        state.upsert_doc(make_record())
        refs = [
            ChunkRef(pos_key=f"{_DOC}::s::0", chunk_id="sv::d-1::aaa", content_hash="h1"),
            ChunkRef(pos_key=f"{_DOC}::s::1", chunk_id="sv::d-1::bbb", content_hash="h2"),
        ]
        state.replace_chunks(_DOC, refs)
        idx = state.chunk_index(_DOC)
        assert idx == {r.pos_key: r for r in refs}
        assert state.get(_DOC).chunk_ids == ["sv::d-1::aaa", "sv::d-1::bbb"]

    def test_replace_chunks_is_replacement(self, state):
        # Second sync with a changed chunker: the previous chunk set is gone, not merged.
        state.upsert_doc(make_record())
        state.replace_chunks(_DOC, [ChunkRef(f"{_DOC}::s::0", "old", "h0")])
        state.replace_chunks(_DOC, [ChunkRef(f"{_DOC}::s::0", "new", "h1")])
        idx = state.chunk_index(_DOC)
        assert list(idx) == [f"{_DOC}::s::0"]
        assert idx[f"{_DOC}::s::0"].chunk_id == "new"

    # -- transactions ---------------------------------------------------------

    def test_transaction_rollback_leaves_no_partial_state(self, state):
        state.upsert_doc(make_record())
        with pytest.raises(RuntimeError), state.transaction():
            state.upsert_doc(make_record("d-9"))
            raise RuntimeError("boom")
        assert set(state.all_doc_ids()) == {_DOC}  # d-9 never existed

    def test_transaction_commits_on_success(self, state):
        with state.transaction():
            state.upsert_doc(make_record("d-3"))
        assert "d-3" in state.all_doc_ids()

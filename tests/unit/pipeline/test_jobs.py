"""Task M11 (Task 3): ``JobRunner`` / ``AsyncioJobRunner`` (design §5.4)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from open_rag.config.models import FakeEmbedderConfig, FakeStoreConfig
from open_rag.core import Vector
from open_rag.indexing._errors import CollectionLockedError, LargeDeletionRefusedError
from open_rag.indexing.events import Event, RunFinished, RunStarted
from open_rag.indexing.state import SQLiteStateStore
from open_rag.pipeline import AsyncioJobRunner, JobRunner
from tests.unit.indexing.test_incremental_sync import _CountingEmbedder, _CountingStore, _spec
from tests.unit.pipeline.test_pipeline import _pipeline


@pytest.fixture
def state(tmp_path: Path) -> SQLiteStateStore:
    store = SQLiteStateStore(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


class _GateEmbedder(_CountingEmbedder):
    """Blocks inside embed until ``release`` is set; ``entered`` fires once it is waiting."""

    def __init__(self, cfg: FakeEmbedderConfig) -> None:
        super().__init__(cfg)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def embed(self, texts: list[str]) -> list[Vector]:
        self.entered.set()
        await self.release.wait()
        return await super().embed(texts)


def test_asyncio_runner_is_a_job_runner() -> None:
    assert issubclass(AsyncioJobRunner, JobRunner)


async def test_submit_returns_then_succeeds(state) -> None:
    runner = AsyncioJobRunner()
    job = runner.submit(_pipeline(state, [_spec("a", "/d/a.md")]))
    assert job.state in {"queued", "running"}
    done = await runner.wait(job.id)
    assert done.state == "succeeded" and done.error is None
    assert done.report is not None and done.report.run_id == job.id and done.report.added == 1
    assert done.started is not None and done.finished is not None
    assert done.started <= done.finished
    assert runner.get(job.id) is done


async def test_subscribers_all_receive_events_in_order(state) -> None:
    runner = AsyncioJobRunner()
    a: list[Event] = []
    b: list[Event] = []
    runner.subscribe(a.append)
    runner.subscribe(b.append)
    job = runner.submit(_pipeline(state, [_spec("a", "/d/a.md")]))
    await runner.wait(job.id)
    assert a == b and len(a) > 2
    assert a[0] == RunStarted(job.id) and isinstance(a[-1], RunFinished)


async def test_raising_subscriber_does_not_stop_others_or_job(state) -> None:
    runner = AsyncioJobRunner()
    seen: list[Event] = []

    def bad(_e: Event) -> None:
        raise RuntimeError("printer bug")

    runner.subscribe(bad)
    runner.subscribe(seen.append)
    job = await runner.wait(runner.submit(_pipeline(state, [_spec("a", "/d/a.md")])).id)
    assert job.state == "succeeded"
    assert isinstance(seen[0], RunStarted) and isinstance(seen[-1], RunFinished)


async def test_failed_job_keeps_exception(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    runner = AsyncioJobRunner()
    await runner.wait(runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store)).id)
    job = await runner.wait(runner.submit(_pipeline(state, [], store=store)).id)
    assert job.state == "failed" and job.report is None
    assert isinstance(job.error, LargeDeletionRefusedError)


async def test_cancel_mid_run_releases_locks_and_next_run_completes(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    gate = _GateEmbedder(FakeEmbedderConfig(dim=2))
    runner = AsyncioJobRunner()
    job = runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store, embedder=gate))
    await asyncio.wait_for(gate.entered.wait(), 5)
    assert runner.get(job.id).state == "running"
    runner.cancel(job.id)
    done = await runner.wait(job.id)
    assert done.state == "cancelled" and done.finished is not None
    # locks were released: a fresh run gets in and completes the crashed doc (7.12 retry)
    again = await runner.wait(
        runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store)).id
    )
    assert again.state == "succeeded" and again.report is not None and again.report.added == 1


async def test_two_jobs_same_collection(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    gate = _GateEmbedder(FakeEmbedderConfig(dim=2))
    runner = AsyncioJobRunner()
    first = runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store, embedder=gate))
    await asyncio.wait_for(gate.entered.wait(), 5)
    second = await runner.wait(
        runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store)).id
    )
    assert second.state == "failed" and isinstance(second.error, CollectionLockedError)
    gate.release.set()
    assert (await runner.wait(first.id)).state == "succeeded"


async def test_get_unknown_job_is_none() -> None:
    assert AsyncioJobRunner().get("nope") is None


async def test_allow_wipe_is_passed_through(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    runner = AsyncioJobRunner()
    await runner.wait(runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store)).id)
    job = await runner.wait(runner.submit(_pipeline(state, [], store=store), allow_wipe=True).id)
    assert job.state == "succeeded" and job.report is not None and job.report.deleted == 1


async def test_failing_subscriber_warned_once(state, capfire) -> None:  # noqa: ANN001
    # Spec §5.2: a raising subscriber is logged ONCE — a broken stderr on a big ingest must
    # not flood Logfire with one warning per event.
    runner = AsyncioJobRunner()

    def bad(_e: Event) -> None:
        raise BrokenPipeError("stderr closed")

    runner.subscribe(bad)
    docs = [_spec(f"doc {i}", f"/d/{i}.md") for i in range(5)]
    job = await runner.wait(runner.submit(_pipeline(state, docs)).id)
    assert job.state == "succeeded"
    warns = [
        s
        for s in capfire.exporter.exported_spans_as_dict()
        if "progress subscriber failed" in s["attributes"].get("logfire.msg", "")
    ]
    assert len(warns) == 1


async def test_list_jobs_and_has_active_jobs(state) -> None:
    gate = _GateEmbedder(FakeEmbedderConfig(dim=2))
    runner = AsyncioJobRunner()
    assert runner.list_jobs() == []
    assert not runner.has_active_jobs()

    j1 = runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], embedder=gate))
    await asyncio.wait_for(gate.entered.wait(), 5)
    assert runner.has_active_jobs()

    gate.release.set()
    await runner.wait(j1.id)
    assert not runner.has_active_jobs()

    j2 = runner.submit(_pipeline(state, [_spec("b", "/d/b.md")]))
    await runner.wait(j2.id)
    listed = runner.list_jobs()
    assert [j.id for j in listed] == [j2.id, j1.id]


async def test_subscribe_job_events_and_done_callbacks(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    gate = _GateEmbedder(FakeEmbedderConfig(dim=2))
    runner = AsyncioJobRunner()
    tagged: list[tuple[str, Event]] = []
    done_states: list[tuple[str, str]] = []

    runner.subscribe_job_events(lambda jid, ev: tagged.append((jid, ev)))
    runner.subscribe_done(lambda j: done_states.append((j.id, j.state)))
    runner.subscribe_done(lambda _j: (_ for _ in ()).throw(RuntimeError("done cb boom")))

    j_ok = await runner.wait(
        runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store)).id
    )
    j_fail = await runner.wait(runner.submit(_pipeline(state, [], store=store)).id)
    j_cancel = runner.submit(
        _pipeline(state, [_spec("a", "/d/a.md"), _spec("b", "/d/b.md")], store=store, embedder=gate)
    )
    await asyncio.wait_for(gate.entered.wait(), 5)
    runner.cancel(j_cancel.id)
    await runner.wait(j_cancel.id)

    assert done_states == [
        (j_ok.id, "succeeded"),
        (j_fail.id, "failed"),
        (j_cancel.id, "cancelled"),
    ]
    assert any(jid == j_ok.id and isinstance(ev, RunStarted) for jid, ev in tagged)
    assert any(jid == j_ok.id and isinstance(ev, RunFinished) for jid, ev in tagged)


async def test_cancel_unknown_raises_and_done_is_noop(state) -> None:
    runner = AsyncioJobRunner()
    with pytest.raises(KeyError):
        runner.cancel("missing-job")

    job = await runner.wait(runner.submit(_pipeline(state, [_spec("a", "/d/a.md")])).id)
    runner.cancel(job.id)  # already succeeded -> safe no-op
    assert job.state == "succeeded"


async def test_shutdown_cancels_active_jobs_and_releases_locks(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    gate = _GateEmbedder(FakeEmbedderConfig(dim=2))
    runner = AsyncioJobRunner()
    job = runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store, embedder=gate))
    await asyncio.wait_for(gate.entered.wait(), 5)

    await runner.shutdown()
    assert job.state == "cancelled"
    assert not runner.has_active_jobs()

    # Collection & doc locks were released cleanly
    next_job = await runner.wait(
        runner.submit(_pipeline(state, [_spec("a", "/d/a.md")], store=store)).id
    )
    assert next_job.state == "succeeded"

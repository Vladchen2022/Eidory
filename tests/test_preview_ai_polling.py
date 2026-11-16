"""Queue polling should decode only jobs relevant to the next operation."""
import json

import pytest

from eidory.config import AppPaths
from eidory.core.metadata_store import MetadataStore
from eidory.core.preview_ai import PreviewAIJobs


@pytest.fixture
def jobs(tmp_path):
    root = tmp_path / 'data'
    paths = AppPaths(root, root / 'thumbs', root / 'db.sqlite3', root / 'logs')
    paths.ensure()
    store = MetadataStore(paths.database_path)
    store.initialize()
    return PreviewAIJobs(store, paths)


def add(jobs, key, *, age=1, **values):
    job = dict(id=key, project_id=0, origin='preview', mode='reference',
               state='ready', created_at=f'2026-11-14T00:00:{age:02d}+00:00',
               workflow={'large': 'workflow'})
    job.update(values)
    jobs.save(job)
    return job


def test_all_filters_preview_origin_image_and_mode(jobs):
    add(jobs, 'old', image_id=7)
    add(jobs, 'new', age=2, image_id=7, mode='edit')
    add(jobs, 'other-image', age=3, image_id=8)
    add(jobs, 'other-origin', origin='project', image_id=7)
    add(jobs, 'other-project', project_id=42, image_id=7)
    assert [j['id'] for j in jobs.all(image_id=7)] == ['new', 'old']
    assert [j['id'] for j in jobs.all(image_id=7, mode='edit')] == ['new']
    assert all('workflow' not in j for j in jobs.all())


def test_active_returns_oldest_eligible_job(jobs):
    add(jobs, 'done', age=1)
    add(jobs, 'later', age=3, state='running')
    add(jobs, 'earlier', age=2, state='offline')
    add(jobs, 'foreign', age=0, state='queued', origin='project')
    assert jobs.active()['id'] == 'earlier'


def test_pending_composite_returns_newest_unprocessed_edit(jobs):
    add(jobs, 'old', mode='edit')
    add(jobs, 'new', age=2, mode='edit', composited=False)
    add(jobs, 'finished', age=3, mode='edit', composited=True)
    add(jobs, 'reference', age=4)
    add(jobs, 'running', age=5, mode='edit', state='running')
    assert jobs.pending_composite()['id'] == 'new'


def test_tone_skips_failed_revision_but_allows_new_revision(jobs):
    add(jobs, 'old', mode='edit', tone_pending={'id': 'revision-1'})
    add(jobs, 'new', age=2, mode='edit', tone_pending={'id': 'revision-2'})
    add(jobs, 'empty', age=3, mode='edit', tone_pending={})
    add(jobs, 'unfinished', age=4, state='running', mode='edit', tone_pending={'id': 'revision-3'})
    assert jobs.pending_tone({'new': 'revision-2'})['id'] == 'old'
    assert jobs.pending_tone({'new': 'revision-1'})['id'] == 'new'
    assert jobs.pending_tone({'new': 'revision-2', 'old': 'revision-1'}) is None


def test_reference_waiting_order_is_chronological_then_batch_position(jobs):
    add(jobs, 'later-batch', age=2, state='waiting', batch_position=0)
    add(jobs, 'second', state='waiting', batch_position=2)
    add(jobs, 'first', state='waiting', batch_position=1)
    add(jobs, 'cancelled', age=0, state='cancelled')
    add(jobs, 'edit', age=0, state='waiting', mode='edit')
    assert jobs.next_waiting_reference()['id'] == 'first'


def test_polling_does_not_deserialize_completed_history(jobs, monkeypatch):
    for index in range(100):
        add(jobs, f'completed-{index}', state='accepted')
    add(jobs, 'next', state='waiting')
    original_loads = json.loads
    decoded = []
    def tracking_loads(value, *args, **kwargs):
        result = original_loads(value, *args, **kwargs)
        decoded.append(result)
        return result
    monkeypatch.setattr('eidory.core.preview_ai.json.loads', tracking_loads)
    assert jobs.active() is None
    assert jobs.pending_composite() is None
    assert jobs.pending_tone({}) is None
    assert jobs.next_waiting_reference()['id'] == 'next'
    assert len(decoded) == 1

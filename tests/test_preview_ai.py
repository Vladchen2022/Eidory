import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from test_filter_workflow import app, library, window
from test_image_upscale import annotate, annotations, restore_recycled
from eidory.core.comfy_reference import ComfyClient, GeneratedReferences, prepare_template, sampling_description
from eidory.core.comfy_workflows import official_turbo_graph
from eidory.core.image_upscale import ImageReplacement, UpscaleJobs, digest
from eidory.core.preview_ai import PreviewAIJobs, raster_mask
from eidory.core.time_utils import utc_now_iso
from eidory.ui.preview_ai import DEFAULT_EDIT_PROMPT, DEFAULT_WHOLE_EDIT_PROMPT, MaskCanvas

DRAWING = [dict(points=[[.35, .4], [.65, .6]], diameter=.3)]


@pytest.fixture(scope='module', autouse=True)
def suspend_qt_wrapper_cycle_collection():
    # PySide can collect a deleted widget wrapper during a subsequent Qt
    # constructor, returning NULL without an exception. Keep the UI tests in
    # this module deterministic; shared fixtures retain the QObject roots.
    import gc
    enabled = gc.isenabled()
    gc.disable()
    yield
    if enabled:
        gc.enable()


def candidate(library, *, drawing=DRAWING):
    paths, store, images = library
    repo = PreviewAIJobs(store, paths)
    job = repo.create(images[0].id, 'edit', '改成绿色', 'http://127.0.0.1:8188', drawing=drawing)
    target = repo.root/'candidates'/'0'/(job['id']+'.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (96, 64), 'green').save(target)
    job.update(state='ready', file_path=str(target), thumbnail_path=str(target.with_suffix('.webp')))
    repo.save(job)
    return repo, repo.composite(job), images[0]


def test_official_graph_uses_eight_step_schedule():
    template = prepare_template(official_turbo_graph())
    assert '8 步' in sampling_description(template)
    assert '11' not in template['graph']
    assert template['graph']['1']['inputs']['unet_name'] == 'qwen_image_2.1_turbo_bf16.safetensors'


def test_reference_batch_crops_originals_and_resumes_with_the_same_inputs(library):
    paths, store, images = library
    repo = PreviewAIJobs(store, paths)
    original = digest(Path(images[0].file_path))
    uploads, prompts = [], []

    def request(_client, method, route, **options):
        if route == '/upload/image':
            _, stream, _ = options['files']['image']
            with Image.open(stream) as image:
                uploads.append(image.size)
            return dict(name=options['files']['image'][0], subfolder=options['data']['subfolder'])
        assert (method, route) == ('POST', '/prompt')
        prompts.append(options['json']['prompt'])
        return dict(prompt_id=options['json']['prompt_id'])

    references = [dict(image_id=images[0].id, instruction='只参考第一张的轮廓', crop=(0, 0, .5, .5)),
                  dict(image_id=images[1].id, instruction='只参考第二张的颜色')]
    project = store.create_temporary_project('来源看板', [im.id for im in images[:2]])
    board = dict(kind='temporary', project_id=project)
    with patch.object(ComfyClient, 'request', request), patch.object(ComfyClient, 'validate'):
        first = repo.create_reference_batch('画一幅新图', 'http://127.0.0.1:8188',
                                             width=512, height=384, count=3, seed=42, references=references, board=board)
        waiting = sorted((j for j in repo.all() if j['state'] == 'waiting'), key=lambda j: j['batch_position'])
        assert repo.start_waiting_reference(waiting[0]['id']) is None
        first.update(state='ready')
        repo.save(first)
        repo.cancel_waiting_reference(waiting[1]['id'])
        assert repo.start_waiting_reference(waiting[1]['id']) is None
        second = PreviewAIJobs(store, paths).start_waiting_reference(waiting[0]['id'])
    assert first['seed'] == 42 and second['seed'] == 43
    assert first['board'] == second['board'] == board
    assert uploads == [(60, 40), (120, 80)] * 2
    assert digest(Path(images[0].file_path)) == original
    for graph in prompts:
        assert graph['5']['inputs'] == dict(width=512, height=384, batch_size=1)
        encoder = graph['4']['inputs']
        assert encoder['images.image_1'] == ['101', 0] and encoder['images.image_2'] == ['103', 0]
        assert '<image1>：只参考第一张的轮廓' in encoder['prompt']
        assert '<image2>：只参考第二张的颜色' in encoder['prompt']


@pytest.mark.parametrize('use_references', [False, True])
def test_preview_generation_uploads_optional_references_and_saves_to_library(library, tmp_path, use_references):
    paths, store, images = library
    repo = PreviewAIJobs(store, paths)
    references = [dict(image_id=images[0].id, instruction='构图', crop=(0, 0, .5, .5)),
                  dict(image_id=images[1].id, instruction='光线')] if use_references else []
    uploads, prompts = [], []

    def request(_client, method, route, **options):
        if (method, route) == ('POST', '/upload/image'):
            name, stream, _ = options['files']['image']
            with Image.open(stream) as image:
                uploads.append(image.size)
            return dict(name=name, subfolder=options['data']['subfolder'])
        assert (method, route) == ('POST', '/prompt')
        prompts.append(options['json']['prompt'])
        return dict(prompt_id=options['json']['prompt_id'])

    job = repo.create(images[0].id, 'generate', '日落', 'http://127.0.0.1:8188', references=references)
    with patch.object(ComfyClient, 'request', request), patch.object(ComfyClient, 'validate'):
        submitted = repo.submit(job['id'])
    assert submitted['state'] == 'queued'
    assert submitted['mode'] == 'generate' and 'board' not in submitted
    assert uploads == ([(60, 40), (120, 80)] if use_references else [])
    encoder = prompts[0]['4']['inputs']
    if use_references:
        assert '<image1>：构图' in encoder['prompt'] and '<image2>：光线' in encoder['prompt']
        for item in submitted['references']:
            assert prompts[0][item['load_node']]['inputs']['image'].startswith('EidoryReference/')
    else:
        assert encoder['prompt'] == '日落' and 'images.image_1' not in encoder
    candidate = tmp_path / 'candidate.png'
    Image.new('RGB', (512, 512), 'green').save(candidate)
    submitted.update(state='ready', file_path=str(candidate))
    repo.save(submitted)
    saved = repo.adopt(job['id'], tmp_path / 'library-export')
    assert Path(saved.file_path).is_file()
    assert saved.id in {image.id for image in store.list_images(limit=50)}
    assert bool(json.loads(Path(saved.file_path).with_suffix('.json').read_text()).get('references')) == use_references


def reference_candidate(repo, images, board=None):
    job_id = str(uuid4())
    target = repo.root/'candidates'/'0'/f'{job_id}.png'
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (96, 64), 'green').save(target)
    thumb = target.with_suffix('.webp')
    Image.new('RGB', (48, 32), 'green').save(thumb)
    job = dict(id=job_id, created_at=utc_now_iso(), project_id=0, mode='reference', origin='preview',
               state='ready', prompt='参考图生图', width=96, height=64, requested_width=96, requested_height=64,
               references=[dict(image_id=i.id, name=i.file_name, instruction='') for i in images],
               file_path=str(target), thumbnail_path=str(thumb))
    if board:
        job['board'] = board
    repo.save(job)
    return job


@pytest.mark.parametrize('kind', ['creative', 'temporary'])
def test_reference_stays_on_source_board_until_archived(library, tmp_path, kind):
    paths, store, images = library
    repo = PreviewAIJobs(store, paths)
    if kind == 'creative':
        project_id = store.create_creative_project(title='来源项目')
        node_id = store.creative_root_node_id(project_id)
        board = dict(kind=kind, project_id=project_id, node_id=node_id)
        def board_ids():
            return store.creative_node_branch_board_data(node_id)['image_ids']
    else:
        project_id = store.create_temporary_project('来源项目', [i.id for i in images[:2]])
        board = dict(kind=kind, project_id=project_id)
        def board_ids():
            return store.temporary_project_image_ids(project_id)
    job = reference_candidate(repo, images[:2], board)
    old_count = store.count_images()
    assert repo.resolve_board(job) == board
    with pytest.raises(ValueError, match='先加入看板'):
        repo.adopt(job['id'], tmp_path/'archive')
    saved = repo.add_to_board(job['id'], board)
    image_id = saved['saved_image_id']
    original = Path(saved['file_path'])
    original_digest = digest(original)
    assert saved['state'] == 'board'
    assert repo.add_to_board(job['id'], board)['saved_image_id'] == image_id
    assert image_id in board_ids()
    assert store.count_images() == old_count
    assert image_id not in {i.id for i in store.list_images()}
    assert image_id not in {i.id for i in store.list_images_without_collections()}
    reopened = PreviewAIJobs(store, paths)
    assert [i['id'] for i in reopened.pending_board_images()] == [job['id']]

    destination = tmp_path/'archive'
    destination.mkdir()
    collision = destination/f"AI-reference-{job['id']}.png"
    collision.write_bytes(b'keep this file')
    with pytest.raises(ValueError, match='同名文件'):
        reopened.archive_board_image(job['id'], destination)
    assert collision.read_bytes() == b'keep this file'
    assert original.is_file()
    collision.unlink()
    collection = store.create_collection('临时文件夹') if kind == 'creative' else None
    archived = reopened.archive_board_image(job['id'], destination, collection)
    assert archived['state'] == 'adopted'
    assert archived['saved_image_id'] == image_id
    assert image_id in board_ids()
    assert store.count_images() == old_count + 1
    assert Path(store.get_image(image_id).file_path) == collision
    assert digest(collision) == original_digest and not original.exists()
    if collection:
        assert image_id in store.image_ids_for_collection(collection)
    assert not reopened.pending_board_images()


def test_legacy_reference_uses_only_a_unique_matching_board(library):
    paths, store, images = library
    repo = PreviewAIJobs(store, paths)
    ids = [i.id for i in images[:2]]
    store.create_temporary_project('部分参考', ids[:1])
    target = store.create_temporary_project('来源看板', ids)
    store.create_temporary_project('旧收藏', ids, kind='quick')
    job = reference_candidate(repo, images[:2])
    assert repo.resolve_board(job) == dict(kind='temporary', project_id=target)
    store.create_temporary_project('另一个看板', ids)
    assert repo.resolve_board(job) is None


def test_archive_on_exit_can_cancel_defer_or_save_to_temporary_folder(window, library, app, tmp_path):
    _, store, images = library
    repo = window.preview_ai.repo
    project_id = store.create_temporary_project('来源看板', [images[0].id])
    board = dict(kind='temporary', project_id=project_id)
    job = reference_candidate(repo, images[:1], board)
    window._show_temporary_project_board(project_id)
    window.preview_ai.open(None, 'reference', job_id=job['id'])
    app.processEvents()
    panel = window.preview_ai.panel
    assert panel.save.text() == '加入项目看板' and panel.save.isEnabled()
    panel.save.click()
    app.processEvents()
    saved = repo.get(job['id'])
    assert saved['saved_image_id'] in window.project_board_view._image_items
    assert panel.save.text() == '已加入看板' and not panel.save.isEnabled()
    panel.close()

    def choose(text):
        def click():
            dialog = app.activeModalWidget()
            assert isinstance(dialog, QMessageBox)
            next(button for button in dialog.buttons() if button.text() == text).click()
        QTimer.singleShot(0, click)

    choose('取消退出')
    assert not window.close()
    assert not window._closing
    choose('保留在看板并退出')
    assert window.preview_ai.confirm_board_archive_on_exit()
    assert repo.pending_board_images()
    with patch('eidory.ui.preview_ai.QFileDialog.getExistingDirectory', return_value=''):
        choose('选择其他文件夹…')
        assert not window.preview_ai.confirm_board_archive_on_exit()
    with patch.object(window, '_collection_import_directory', return_value=tmp_path/'临时文件夹'):
        choose('存到暂时收藏')
        assert window.preview_ai.confirm_board_archive_on_exit()
    assert saved['saved_image_id'] in store.image_ids_for_collection(window._temporary_import_collection_id())
    assert saved['saved_image_id'] in store.image_ids_for_virtual_filter("temporary_favorites")
    assert Path(store.get_image(saved['saved_image_id']).file_path).parent == tmp_path / "临时文件夹"
    assert not repo.pending_board_images()

    second = reference_candidate(repo, images[:1], board)
    second_saved = repo.add_to_board(second['id'], board)
    other = tmp_path/'另选文件夹'
    other.mkdir()
    with patch('eidory.ui.preview_ai.QFileDialog.getExistingDirectory', return_value=str(other)):
        choose('选择其他文件夹…')
        assert window.preview_ai.confirm_board_archive_on_exit()
    assert Path(store.get_image(second_saved['saved_image_id']).file_path).parent == other
    assert not repo.pending_board_images()


def test_mask_erasing_and_inward_feather():
    strokes = DRAWING + [dict(points=[[.5, .5]], diameter=.1, erase=True)]
    hard = np.asarray(raster_mask(strokes, (120, 80)))
    feather = np.asarray(raster_mask(strokes, (120, 80), feather=8))
    assert hard[40, 60] == 0
    assert np.all(feather[hard==0]==0)
    assert np.any((feather > 0) & (feather < 255))
    with pytest.raises(ValueError):
        raster_mask([dict(points=[[float('nan'), .5]], diameter=.1)], (120, 80))


def test_edit_keeps_unselected_pixels_and_source_untouched(library):
    before = Path(library[2][0].file_path).read_bytes()
    repo, job, image = candidate(library)
    hard = np.asarray(raster_mask(DRAWING, (image.width, image.height)))
    original = np.asarray(Image.open(image.file_path).convert('RGB'))
    result = np.asarray(Image.open(job['file_path']).convert('RGB'))
    assert np.array_equal(result[hard==0], original[hard==0])
    assert np.any(result[hard==255] != original[hard==255])
    assert Path(image.file_path).read_bytes() == before
    assert result.shape == original.shape


def test_whole_image_edit_composites_to_the_edges(library):
    _, job, image = candidate(library, drawing=[])
    assert job['whole_image'] and not job['tone']['match']
    with Image.open(job['blend_path']) as blend:
        assert blend.getextrema() == (255, 255)
    with Image.open(job['file_path']) as result:
        assert result.size == (image.width, image.height)
        assert result.getpixel((0, 0)) == (0, 128, 0)
        assert result.getpixel((result.width - 1, result.height - 1)) == (0, 128, 0)


def test_edit_replace_restore_recovers_original_and_reindexes(library):
    repo, job, image = candidate(library)
    annotate(repo.store, image)
    before, sha = annotations(repo.store, image.id), digest(image.file_path)
    repo.replace(job['id'])
    assert repo.get(job['id'])['state']=='applied'
    with repo.store.connect(readonly=True) as conn:
        assert conn.execute('SELECT status FROM embeddings WHERE image_id=?', (image.id,)).fetchone()[0]=='stale'
    restore_recycled(ImageReplacement(repo.store, repo.paths), image.id)
    assert digest(image.file_path)==sha
    assert repo.get(job['id'])['state']=='restored'
    assert annotations(repo.store, image.id)['image_tags'] == before['image_tags']
    with repo.store.connect(readonly=True) as conn:
        assert conn.execute('SELECT status FROM embeddings WHERE image_id=?', (image.id,)).fetchone()[0] == 'stale'


def test_external_changes_block_replacement(library):
    repo, job, image = candidate(library)
    Image.new('RGB', (120,80), 'yellow').save(image.file_path)
    sha = digest(image.file_path)
    with pytest.raises(ValueError, match='变化'):
        repo.replace(job['id'])
    assert digest(image.file_path)==sha
    assert repo.get(job['id'])['state']=='ready'


def test_edit_recovery_finishes_interrupted_file_database_commit(library):
    repo, job, image = candidate(library)
    annotate(repo.store, image)
    before, sha = annotations(repo.store, image.id), digest(image.file_path)
    replacement = ImageReplacement(repo.store, repo.paths)
    finish = replacement._finish
    calls = []
    def interrupted(record, conn):
        calls.append(record['id'])
        if len(calls)==1:
            raise RuntimeError('simulated failure after rename')
        return finish(record, conn)
    with patch.object(replacement, '_finish', side_effect=interrupted):
        with pytest.raises(RuntimeError):
            replacement.replace(job)
    assert repo.get(job['id'])['state']=='applied'
    restore_recycled(replacement, image.id)
    assert digest(image.file_path)==sha
    assert annotations(repo.store, image.id)['image_tags'] == before['image_tags']


def test_save_copy_indexes_new_image_once_and_preserves_original(library, tmp_path):
    repo, job, source = candidate(library)
    sha = digest(source.file_path)
    collection = repo.store.create_collection('AI 测试')
    image = repo.adopt(job['id'], tmp_path/'saved', collection)
    assert image.id != source.id
    assert Path(image.file_path).is_file()
    assert digest(source.file_path)==sha
    assert repo.adopt(job['id'], tmp_path/'saved').id == image.id
    assert repo.store.count_images()==5
    with repo.store.connect(readonly=True) as conn:
        assert conn.execute('SELECT 1 FROM image_collections WHERE image_id=? AND collection_id=?', (image.id, collection)).fetchone()


def test_generation_needs_no_creative_project_and_locks_other_jobs(library):
    paths, store, images = library
    repo = PreviewAIJobs(store, paths)
    job = repo.create(images[0].id, 'generate', '一间厨房', 'http://127.0.0.1:8188', width=512, height=768)
    assert job['project_id']==0 and 'node_id' not in job
    assert job['workflow']['5']['inputs']['width']==512
    with pytest.raises(ValueError, match='等待'):
        UpscaleJobs(store, paths).create(images[1].id, 2, job['url'])
    with pytest.raises(ValueError, match='等待'):
        repo.create(images[1].id, 'generate', 'other', job['url'])
    reopened = PreviewAIJobs(store, paths)
    assert reopened.active()['id']==job['id']


@pytest.mark.parametrize('drawing', [DRAWING, None], ids=['masked', 'whole-image'])
def test_edit_graph_uploads_inputs_without_replacing_source(library, drawing):
    paths, store, images = library
    repo = PreviewAIJobs(store, paths)
    job = repo.create(images[0].id, 'edit', '去掉文字', 'http://127.0.0.1:8188', drawing=drawing)
    sha = digest(images[0].file_path)
    uploads = []
    def request(client, method, route, **kw):
        if route=='/upload/image':
            name = kw['files']['image'][0]
            uploads.append(name)
            return {'subfolder': 'EidoryEdit', 'name': name}
        assert route=='/prompt'
        graph = kw['json']['prompt']
        assert graph['6']['inputs']['latent_image']==['4',2]
        if drawing:
            assert graph['4']['inputs']['images.image_2']==['16',0]
            assert uploads == [job['id']+'-9.png', job['id']+'-16.png']
        else:
            assert '16' not in graph and 'images.image_2' not in graph['4']['inputs']
            assert uploads == [job['id']+'-9.png']
        assert graph['9']['inputs']['image'].startswith('EidoryEdit/')
        return {'prompt_id': job['id']}
    with patch.object(ComfyClient, 'validate'), patch.object(ComfyClient, 'request', request):
        assert repo.submit(job['id'])['state']=='queued'
    assert digest(images[0].file_path)==sha


def test_discard_is_reversible_and_does_not_touch_original(library):
    repo, job, image = candidate(library)
    sha = digest(image.file_path)
    assert repo.discard(job['id'])['state']=='discarded'
    restored = repo.discard(job['id'], undo=True)
    assert restored['state']=='ready'
    assert Path(restored['file_path']).is_file()
    assert digest(image.file_path)==sha


def test_composite_retry_is_idempotent_after_interrupted_commit(library):
    repo, job, _ = candidate(library)
    sha = digest(job['file_path'])
    job['composited'] = False
    repo.save(job)
    assert digest(repo.reconcile(job['id'])['file_path'])==sha


def test_lost_submit_response_preserves_identity_without_replay(library):
    import requests
    repo = PreviewAIJobs(library[1],library[0])
    job = repo.create(library[2][0].id, 'generate', 'one image', 'http://127.0.0.1:8188')
    with patch.object(ComfyClient,'validate'), patch.object(ComfyClient,'request',side_effect=requests.Timeout) as request:
        assert repo.submit(job['id'])['state']=='unknown'
        assert repo.submit(job['id'])['state']=='unknown'
    assert request.call_count==1
    assert repo.get(job['id'])['prompt_id']==job['id']


def test_project_controller_does_not_poll_preview_jobs(window, library):
    repo = window.preview_ai.repo
    job = repo.create(library[2][0].id, 'generate', 'image', 'http://127.0.0.1:8188')
    assert window.reference_generation.active() is None
    assert window.reference_generation.repo.active()['id']==job['id']
    with patch.object(window.reference_generation.repo,'reconcile') as reconcile:
        window.reference_generation.poll()
        reconcile.assert_not_called()


def test_grayscale_source_can_be_colorized_and_restored(library):
    paths, store, images = library
    image = images[0]
    Image.new('L',(120,80),128).save(image.file_path)
    repo, job, image = candidate(library)
    sha = digest(image.file_path)
    repo.replace(job['id'])
    assert Image.open(image.file_path).mode=='RGB'
    restore_recycled(ImageReplacement(store,paths), image.id)
    assert digest(image.file_path)==sha


def test_embedded_ready_result_keeps_new_candidates_after_return(window, library, app):
    repo, job, image = candidate(library)
    window._open_image_preview(image)
    preview = next(iter(window._preview_dialogs))
    preview.edit_button.click()
    app.processEvents()
    panel = window.preview_ai.panel
    assert panel.job_id==job['id']
    assert panel.save.isEnabled() and panel.replace.isEnabled()
    assert not panel.comparison.after.isNull()
    panel.back.click()
    app.processEvents()
    assert repo.get(job['id'])['state']=='ready'
    preview.edit_button.click()
    app.processEvents()
    assert window.preview_ai.panel.job_id==job['id']
    window.preview_ai.panel.back.click()
    preview.close()


def test_history_comparison_uses_snapshot_but_new_canvas_uses_current_source(window, library, app):
    repo, job, image = candidate(library)
    original = Image.open(image.file_path).convert('RGB').getpixel((0,0))
    Image.new('RGB', (120,80), 'yellow').save(image.file_path)
    window._open_image_preview(image)
    preview = next(iter(window._preview_dialogs))
    preview.edit_button.click()
    app.processEvents()
    panel = window.preview_ai.panel
    assert panel.canvas.before.pixelColor(0,0).name()=='#ffff00'
    assert panel.comparison.before.pixelColor(0,0).getRgb()[:3]==original
    panel.back.click()
    preview.close()


def test_mask_canvas_zoom_mapping_and_undo(app):
    canvas = MaskCanvas()
    canvas.resize(600,400)
    from PySide6.QtGui import QImage
    image = QImage(120,80,QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    canvas.set_image('before', image)
    canvas.show()
    app.processEvents()
    point = canvas.image_rect().center()
    assert canvas.point(point)==pytest.approx([.5,.5])
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point.toPoint())
    assert len(canvas.strokes)==1
    canvas.undo()
    assert not canvas.strokes
    canvas.redo()
    assert len(canvas.strokes)==1
    canvas.scale *= 2
    canvas.pan = QPointF(45,-20)
    assert canvas.point(canvas.image_rect().center())==pytest.approx([.5,.5])
    canvas.close()


def test_preview_pages_and_drafts_survive_close(window, library, app):
    image = library[2][0]
    window._open_image_preview(image)
    preview = next(iter(window._preview_dialogs))
    assert preview.generate_button.text()=='AI 生图'
    assert preview.edit_button.isEnabled()
    preview.edit_button.click()
    app.processEvents()
    panel = window.preview_ai.panel
    assert preview.pages.currentWidget() is panel
    panel.prompt.setPlainText('只修改局部')
    panel.canvas.strokes = DRAWING.copy()
    panel.back.click()
    app.processEvents()
    assert preview.pages.currentWidget() is preview.preview_page
    preview.edit_button.click()
    app.processEvents()
    panel = window.preview_ai.panel
    assert panel.prompt.toPlainText()=='只修改局部'
    assert panel.canvas.strokes==DRAWING
    panel.back.click()
    preview.close()


def test_edit_enter_uses_default_or_custom_prompt_with_or_without_mask(window, library, app):
    window._open_image_preview(library[2][0])
    preview = next(iter(window._preview_dialogs))
    preview.edit_button.click()
    app.processEvents()
    controller = window.preview_ai
    panel = controller.panel
    assert panel.prompt.placeholderText() == DEFAULT_WHOLE_EDIT_PROMPT
    submitted = []

    def submit(job_id):
        job = controller.repo.get(job_id)
        job['state'] = 'cancelled'
        controller.repo.save(job)
        submitted.append(job)
        return job

    with patch.object(controller.repo, 'submit', side_effect=submit):
        QTest.keyClick(panel.prompt, Qt.Key.Key_Return)
        assert submitted[0]['whole_image']
        panel.canvas.strokes = DRAWING.copy()
        panel.mask_changed()
        assert panel.prompt.placeholderText() == DEFAULT_EDIT_PROMPT
        QTest.keyClick(panel.canvas, Qt.Key.Key_Return)
        assert panel.prompt.toPlainText() == ''
        panel.prompt.setPlainText('把招牌改成蓝色')
        panel.prompt.moveCursor(panel.prompt.textCursor().MoveOperation.End)
        QTest.keyClick(panel.prompt, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        assert len(submitted) == 2 and panel.prompt.toPlainText().endswith('\n')
        panel.prompt.insertPlainText('保留边框')
        QTest.keyClick(panel.prompt, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)

    assert [job['prompt'] for job in submitted] == [
        DEFAULT_WHOLE_EDIT_PROMPT, DEFAULT_EDIT_PROMPT, '把招牌改成蓝色\n保留边框']
    assert [job['whole_image'] for job in submitted] == [True, False, False]
    for job in submitted:
        assert job['workflow']['4']['inputs']['prompt'].endswith('修改要求：' + job['prompt'])
        assert Path(job['mask_path']).is_file()
    preview.close()


def test_preview_generation_keeps_references_across_library_searches(window, library, app):
    images = {image.file_name: image for image in library[2]}
    window._open_image_preview(images['red-plane.png'])
    preview = next(iter(window._preview_dialogs))
    preview.generate_button.click()
    app.processEvents()
    controller = window.preview_ai
    panel = controller.panel
    assert not panel.references.values()
    panel.prompt.setPlainText('一架飞机划过日落天空')
    panel.width_box.setValue(768)
    panel.add_preview_reference.click()
    assert not panel.add_preview_reference.isEnabled()
    panel.references.cards[0][2].setText('飞机轮廓')
    panel.references.add_from_library.click()
    assert controller.picker_bar.isVisible() and not preview.isVisible()
    search = window.filter_panel.quick_fields['include']

    def semantic(query, **kwargs):
        match = replace(images[query + '.png'], score=.9)
        return SimpleNamespace(images=[match], searchable_count=len(images), candidate_limit=len(images))

    with patch.object(window.search_service, 'semantic_search', side_effect=semantic):
        for name in ('red-car', 'blue-boat', 'red-plane'):
            window.filter_panel.clear_button.click()
            search.setText(name)
            search.returnPressed.emit()
            window._poll_events()
            assert [im.file_name for im in window.grid_view.images()] == [name + '.png']
            window.grid_view.select_image_id(images[name + '.png'].id)
            controller.picker_add.click()
    controller.return_from_reference_picker()
    assert preview.isVisible() and preview.pages.currentWidget() is panel
    assert not controller.picker_bar.isVisible()
    expected = [images[name + '.png'].id for name in ('red-plane', 'red-car', 'blue-boat')]
    assert [ref['image_id'] for ref in panel.references.values()] == expected
    assert panel.references.values()[0]['instruction'] == '飞机轮廓'
    assert panel.prompt.toPlainText() == '一架飞机划过日落天空'
    assert panel.start.text() == '按参考图生图'
    panel.back.click()
    preview.generate_button.click()
    panel = controller.panel
    assert [ref['image_id'] for ref in panel.references.values()] == expected
    assert panel.width_box.value() == 768
    for image_id in expected:
        panel.references.remove(image_id)
    assert panel.start.text() == '开始生图' and panel.start.isEnabled()
    preview.close()

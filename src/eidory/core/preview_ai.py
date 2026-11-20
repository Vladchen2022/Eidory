"""Preview generation/editing, using the existing durable ComfyUI transport.

Candidates share the generated-reference store (project 0, origin preview), so
backup/migration includes them without creating a synthetic creative project.
"""
from __future__ import annotations

from copy import deepcopy
import errno
import json
import os
from pathlib import Path
import secrets
import shutil
import time
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eidory.core.comfy_reference import ACTIVE_STATES, ComfyClient, GeneratedReferences, local_url
from eidory.core.comfy_workflows import official_turbo_graph
from eidory.core.edit_tone import adjust_edit, tone_options, cached_analysis, analysis_signature, estimate_lightness
from eidory.core.image_loader import open_local_image, srgb_pixels
from eidory.core.media_types import is_supported_image
from eidory.core.image_upscale import ImageReplacement, UpscaleJobs, digest, source_info
from eidory.core.thumbnailer import Thumbnailer
from eidory.core.time_utils import timestamp_ns_to_iso, utc_now_iso

MAX_CREATION_REFERENCES = 6


def reference_crop(value):
    if value is None:
        return None
    if (not isinstance(value, (tuple, list)) or len(value) != 4
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in value)
            or value[0] >= value[2] or value[1] >= value[3]):
        raise ValueError('参考图框选范围无效。')
    return tuple(value)


def prepare_creation_references(store, folder, references, graph, prompt):
    ids = [item['image_id'] for item in references]
    if not 1 <= len(ids) <= MAX_CREATION_REFERENCES or len(ids) != len(set(ids)):
        raise ValueError(f'请选择 1–{MAX_CREATION_REFERENCES} 张不同的参考图。')
    images = {image.id: image for image in store.images_by_ids(ids)}
    folder.mkdir(parents=True, exist_ok=True)
    prepared, roles = [], []
    encoder = graph['4']['inputs']
    encoder.update(vae=['3', 0], resolution=768)
    for index, ref in enumerate(references, 1):
        image = images.get(ref['image_id'])
        if not image or image.is_missing or not is_supported_image(image.file_path):
            raise ValueError(f'第 {index} 张参考图不可用，请更换这张参考图。')
        crop = reference_crop(ref.get('crop'))
        instruction = str(ref.get('instruction', '')).strip()
        target = folder / f'{index}.png'
        try:
            with open_local_image(image.file_path) as source:
                pixels = srgb_pixels(source, strict=False)
                if crop:
                    left, top, right, bottom = crop
                    box = (int(left * pixels.width), int(top * pixels.height),
                           round(right * pixels.width), round(bottom * pixels.height))
                    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                        raise ValueError('框选范围太小。')
                    pixels = pixels.crop(box)
                pixels.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                if 'A' in pixels.getbands():
                    background = Image.new('RGB', pixels.size, 'white')
                    background.paste(pixels, mask=pixels.getchannel('A'))
                    pixels = background
                pixels.save(target)
        except (OSError, ValueError) as exc:
            raise ValueError(f'无法准备参考图「{image.file_name}」：{exc}') from exc
        load_node, alpha_node = str(98 + 2 * index), str(99 + 2 * index)
        graph[load_node] = {'class_type': 'LoadImage', 'inputs': {'image': ''}}
        graph[alpha_node] = {'class_type': 'JoinImageWithAlpha', 'inputs': {
            'image': [load_node, 0], 'alpha': [load_node, 1]}}
        encoder[f'images.image_{index}'] = [alpha_node, 0]
        prepared.append(dict(image_id=image.id, name=image.file_name, instruction=instruction,
                             crop=crop, input_file=target.name, load_node=load_node))
        roles.append(f'<image{index}>：{instruction or "参考这张图中与新画面要求相符的元素。"}')
    encoder['prompt'] = ('生成一张新图，将各参考图中指定的元素自然地融合到同一个场景。\n\n'
                         f'画面要求\n{prompt}\n\n参考图分工\n' + '\n'.join(roles)
                         + '\n\n按画面要求重新构建场景，统一透视、光线和画风。')
    return prepared


def raster_mask(drawing, size, *, feather=0):
    w, h = size
    if min(size) < 1 or max(size) > 32768 or w*h > 64_000_000:
        raise ValueError('遮罩支持最多 6400 万像素的图片。')
    if not 0 <= feather <= 64 or len(drawing) > 4000:
        raise ValueError('遮罩参数无效。')
    mask = Image.new('L', size)
    painter = ImageDraw.Draw(mask)
    count = 0
    for stroke in drawing:
        points, diameter = stroke['points'], stroke['diameter']
        count += len(points)
        if (count > 100_000 or not points or not .001 <= diameter <= 2
                or any(not 0 <= p <= 1 for point in points for p in point)):
            raise ValueError('遮罩笔画无效或过多，请清空后重画。')
        radius = max(.5, diameter*min(size)/2)
        xy = [(x*(w-1), y*(h-1)) for x, y in points]
        color = 0 if stroke.get('erase') else 255
        if len(xy) > 1:
            painter.line(xy, fill=color, width=max(1, round(2*radius)), joint='curve')
        for x, y in xy:
            painter.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    if feather:
        # Padding includes the image boundary. Distance is zero outside selected
        # pixels: feathering can never leak a model edit into unpainted areas.
        binary = np.pad(np.asarray(mask), 1)
        distance = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        mask = Image.fromarray(np.rint(np.minimum(distance/feather, 1)*255).astype('uint8'))
    return mask


class PreviewAIJobs(GeneratedReferences):
    def all(self, image_id=None, mode=None):
        predicates = ["project_id=0", "json_extract(payload, '$.origin')='preview'"]
        args = []
        if image_id is not None:
            predicates.append("json_extract(payload, '$.image_id')=?")
            args.append(image_id)
        if mode is not None:
            predicates.append("json_extract(payload, '$.mode')=?")
            args.append(mode)
        return self._matching_jobs(predicates, args)

    def _matching_jobs(self, predicates, args=(), *, order='created_at DESC,id DESC', limit=None):
        query = ("SELECT json_remove(payload, '$.workflow') FROM generated_reference_jobs WHERE "
                 + ' AND '.join(predicates) + ' ORDER BY ' + order)
        if limit is not None:
            query += ' LIMIT ?'
            args = (*args, limit)
        with self.store.connect(readonly=True) as conn:
            return [json.loads(row[0]) for row in conn.execute(query, args)]

    def _pending_jobs(self, predicates, *, order='created_at DESC,id DESC', limit=None):
        return self._matching_jobs(
            ["project_id=0", "json_extract(payload, '$.origin')='preview'", *predicates],
            order=order, limit=limit)

    def active(self):
        placeholders = ','.join('?' for _ in ACTIVE_STATES)
        jobs = self._matching_jobs(
            ["project_id=0", "json_extract(payload, '$.origin')='preview'",
             f"json_extract(payload, '$.state') IN ({placeholders})"], tuple(ACTIVE_STATES),
            order='created_at ASC,id ASC', limit=1)
        return next(iter(jobs), None)

    def pending_composite(self):
        jobs = self._pending_jobs([
            "json_extract(payload, '$.state')='ready'",
            "json_extract(payload, '$.mode')='edit'",
            "NOT COALESCE(json_extract(payload, '$.composited'), 0)"], limit=1)
        return next(iter(jobs), None)

    def pending_tone(self, failed):
        jobs = self._pending_jobs([
            "json_extract(payload, '$.state')='ready'",
            "json_type(payload, '$.tone_pending')='object'"])
        return next((job for job in jobs if job.get('tone_pending')
                     and failed.get(job['id']) != job['tone_pending']['id']), None)

    def next_waiting_reference(self):
        jobs = self._pending_jobs([
            "json_extract(payload, '$.state')='waiting'",
            "json_extract(payload, '$.mode')='reference'"],
            order="created_at ASC,COALESCE(json_extract(payload, '$.batch_position'), 0) ASC,id DESC",
            limit=1)
        return next(iter(jobs), None)

    def create_reference_batch(self, prompt, url, *, references, width, height, count, seed, board=None):
        if not 1 <= count <= 8:
            raise ValueError('一次可生成 1–8 张图片。')
        first = self.create(None, 'reference', prompt, url, references=references,
                            width=width, height=height, seed=seed, board=board)
        with self.store.connect() as conn:
            for index in range(1, count):
                job = deepcopy(first)
                key = str(uuid.uuid4())
                next_seed = secrets.randbelow(2**53) if seed is None else (seed + index) % 2**64
                job.update(id=key, prompt_id=key, client_id='eidory-'+key, seed=next_seed,
                           state='waiting', reference_input_id=first['id'], batch_position=index + 1)
                job['workflow']['13']['inputs']['noise_seed'] = next_seed
                self.save(job, conn)
        return self.submit(first['id'])

    def start_waiting_reference(self, job_id):
        with self.store.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            if any(conn.execute(f"""SELECT 1 FROM {table} WHERE json_extract(payload, '$.state')
                               IN ('submitting','unknown','queued','running','downloading','offline') LIMIT 1""").fetchone()
                   for table in ('generated_reference_jobs', 'image_upscale_jobs')):
                return None
            row = conn.execute('SELECT payload FROM generated_reference_jobs WHERE id=?', (job_id,)).fetchone()
            if not row:
                return None
            job = json.loads(row[0])
            if job['state'] != 'waiting' or job['mode'] != 'reference':
                return None
            job.update(state='submitting', submitted_at=time.time())
            self.save(job, conn)
        return self.submit(job_id)

    def cancel_waiting_reference(self, job_id):
        job = self.get(job_id)
        if job['state'] == 'waiting' and job['mode'] == 'reference':
            job.update(state='cancelled', error='')
            self.save(job)
        return job

    def create(self, image_id, mode, prompt, url, *, drawing=None, feather=8, width=1024, height=1024,
               references=(), seed=None, board=None):
        if mode not in {'generate', 'edit', 'reference'} or not prompt.strip():
            raise ValueError('请填写要生成的画面或修改要求。')
        use_references = mode == 'reference' or (mode == 'generate' and bool(references))
        if GeneratedReferences(self.store, self.paths).active() or UpscaleJobs(self.store, self.paths).active():
            raise ValueError('请等待当前生图、编辑或放大任务完成。')
        if min(width, height) < 256 or max(width, height) > 2048 or width % 32 or height % 32:
            raise ValueError('生图尺寸需为 256–2048 之间的 32 的倍数。')
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError('种子须是 0 至 18446744073709551615 之间的整数。')
        key = str(uuid.uuid4())
        seed = secrets.randbelow(2**53) if seed is None else seed
        job = dict(id=key, prompt_id=key, client_id='eidory-'+key, project_id=0,
                   origin='preview', mode=mode, image_id=image_id,
                   prompt=prompt.strip(), seed=seed, url=local_url(url),
                   workflow_id='qwen21-official-turbo-'+mode, workflow_name='千问官方 Turbo · 8 步',
                   created_at=utc_now_iso(), submitted_at=time.time(), state='submitting', error='',
                   project_title='看板' if mode == 'reference' else '预览',
                   node_title={'edit': 'AI 编辑', 'generate': 'AI 生图', 'reference': '多图参考'}[mode],
                   output_node='8', requested_width=width, requested_height=height)
        if mode == 'reference' and board:
            job['board'] = dict(board)
        self.save(job)
        try:
            graph = official_turbo_graph()
            graph['13']['inputs']['noise_seed'] = seed
            graph['4']['inputs']['prompt'] = prompt.strip()
            graph['5']['inputs'].update(width=width, height=height)
            if use_references:
                job['references'] = prepare_creation_references(
                    self.store, self.root / 'inputs' / key, references, graph, prompt.strip())
            if mode == 'edit':
                whole_image = not drawing
                job['tone'] = tone_options(new=not whole_image)
                image = self.store.get_image(image_id)
                if not image or image.is_missing:
                    raise ValueError('原图不存在。')
                source = Path(image.file_path)
                info, sha = source_info(source), digest(source)
                folder = self.root / 'inputs' / key
                folder.mkdir(parents=True, exist_ok=True)
                backup = folder / ('original'+source.suffix)
                shutil.copy2(source, backup)
                if digest(backup) != sha or digest(source) != sha:
                    raise ValueError('准备期间原图发生变化，请重试。')
                with open_local_image(backup) as original:
                    pixels = srgb_pixels(original)
                    hard = raster_mask(drawing or [], pixels.size)
                    if whole_image:
                        hard.paste(255, (0, 0, *pixels.size))
                        blend = hard
                    else:
                        if not hard.getbbox():
                            raise ValueError('蒙版已擦空。请清空蒙版以编辑整张图，或重新涂选局部。')
                        blend = raster_mask(drawing, pixels.size, feather=feather)
                    pixels.save(folder / 'input.png')
                    (hard if whole_image else hard.convert('RGB')).save(folder / 'mask.png')
                    blend.save(folder / 'blend.png')
                job.update(source_path=str(source), source_digest=sha, source_info=info,
                           original_path=str(backup), input_path=str(folder/'input.png'),
                           mask_path=str(folder/'mask.png'), blend_path=str(folder/'blend.png'),
                           whole_image=whole_image, drawing=deepcopy(drawing), feather=feather,
                           target_width=info['width'], target_height=info['height'])
                del graph['5']
                graph['9'] = {'class_type': 'LoadImage', 'inputs': {'image': ''}}
                encoder = graph['4']['inputs']
                encoder.update(vae=['3', 0], **{'images.image_1': ['9', 0]})
                if whole_image:
                    instruction = '<image1> 是要编辑的原图。按要求修改，保留未指定的细节。'
                else:
                    graph['16'] = {'class_type': 'LoadImage', 'inputs': {'image': ''}}
                    encoder['images.image_2'] = ['16', 0]
                    instruction = ('<image1> 是原图。<image2> 是对齐的黑白区域遮罩，不是图片内容。'
                                   '只在白色区域执行修改，黑色区域保持原样，不要画出遮罩。保持原有构图、光照和未指定的细节。')
                encoder['prompt'] = instruction + '修改要求：' + prompt.strip()
                graph['6']['inputs']['latent_image'] = ['4', 2]
            job['workflow'] = graph
            self.save(job)
        except Exception as exc:
            if use_references:
                shutil.rmtree(self.root / 'inputs' / key, ignore_errors=True)
            job.update(state='failed', error=str(exc))
            self.save(job)
            raise
        return job

    def submit(self, job_id):
        job = self.get(job_id)
        has_references = job['mode'] == 'reference' or bool(job.get('references'))
        if job['state'] == 'submitting' and (job['mode'] == 'edit' or has_references):
            try:
                client = ComfyClient(job['url'])
                if has_references:
                    folder = self.root / 'inputs' / job.get('reference_input_id', job['id'])
                    uploads = [(item['load_node'], folder / item['input_file']) for item in job['references']]
                    subfolder = 'EidoryReference/' + job['id']
                else:
                    uploads = [('9', job['input_path'])]
                    if not job.get('whole_image'):
                        uploads.append(('16', job['mask_path']))
                    subfolder = 'EidoryEdit'
                for node, path in uploads:
                    with open(path, 'rb') as stream:
                        uploaded = client.request('POST', '/upload/image',
                            files={'image': (job['id']+'-'+node+'.png', stream, 'image/png')},
                            data={'subfolder': subfolder, 'type': 'input', 'overwrite': 'false'})
                    job['workflow'][node]['inputs']['image'] = '/'.join(
                        p for p in (uploaded.get('subfolder'), uploaded['name']) if p)
                self.save(job)
            except Exception as exc:
                label = '参考图' if has_references else '编辑图片'
                job.update(state='failed', error=f'上传{label}失败：{exc}')
                self.save(job)
                return job
        return super().submit(job_id)

    def reconcile(self, job_id):
        job = super().reconcile(job_id)
        if job['state'] == 'ready' and job['mode'] == 'edit' and not job.get('composited'):
            try:
                job = self.composite(job)
            except (OSError, ValueError) as exc:
                job['error'] = '合成编辑结果失败，候选保留，可重试：'+str(exc)
                self.save(job)
                raise
        return job

    def composite(self, job, analysis=None):
        candidate = Path(job['file_path'])
        stage = candidate.with_suffix('.composite.png')
        # Retain the decoded output so a crash before the job commit cannot
        # composite an already blended image a second time.
        raw = candidate.with_suffix('.raw.png')
        if not raw.exists():
            if job.get('composited'):
                raise ValueError('原始 AI 结果缓存缺失，不能重复调整已合成的图片。')
            raw_stage = raw.with_suffix('.part')
            shutil.copyfile(candidate, raw_stage)
            os.replace(raw_stage, raw)
        pending = job.get('tone_pending')
        options = tone_options(pending['options'] if pending else job.get('tone'))
        with Image.open(job['input_path']) as original, Image.open(job['blend_path']) as mask, Image.open(raw) as result, Image.open(job['mask_path']) as hard:
            analysis = cached_analysis(job, analysis)
            if options['match'] and options['strength'] and not analysis:
                analysis = dict(signature=analysis_signature(job), report=estimate_lightness(original, result, hard))
            edited = result.convert('RGB').resize(original.size, Image.Resampling.LANCZOS)
            edited, report = adjust_edit(edited, original, hard, mask, options, analysis['report'] if analysis else None)
            combined = Image.composite(edited, original.convert('RGB'), mask)
            if 'A' in original.getbands():
                combined.putalpha(original.getchannel('A'))
            combined.save(stage, icc_profile=original.info.get('icc_profile'))
            combined.thumbnail((480, 480))
            combined.convert('RGB').save(job['thumbnail_path'], 'WEBP', quality=85)
        os.replace(stage, candidate)
        with self.store.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            current = json.loads(conn.execute('SELECT payload FROM generated_reference_jobs WHERE id=?', (job['id'],)).fetchone()[0])
            # A newer slider request can arrive while a previous render runs.
            # Keep that request durable rather than overwriting it with old settings.
            if current.get('tone_pending') == pending:
                current.pop('tone_pending', None)
            current.update(composited=True, width=job['target_width'], height=job['target_height'],
                           tone=options, tone_report=report, render_id=str(uuid.uuid4()), error='')
            if analysis:
                current['tone_analysis'] = analysis
            self.save(current, conn)
        return current

    def queue_tone(self, job_id, options):
        options = tone_options(options)
        with self.store.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT payload FROM generated_reference_jobs WHERE id=?', (job_id,)).fetchone()
            if not row:
                raise ValueError('编辑结果不存在。')
            job = json.loads(row[0])
            if job['mode'] != 'edit' or job['state'] != 'ready' or not job.get('composited'):
                raise ValueError('只能调整尚未采用的编辑结果。')
            if not Path(job['file_path']).with_suffix('.raw.png').is_file():
                raise ValueError('原始 AI 结果缓存缺失，无法无损重调。')
            if options != tone_options(job.get('tone')) or job.get('tone_pending'):
                job['tone_pending'] = dict(id=str(uuid.uuid4()), options=options)
                self.save(job, conn)
        return job

    def render_tone(self, job_id, analysis=None):
        job = self.get(job_id)
        if job['mode'] != 'edit' or job['state'] != 'ready':
            raise ValueError('当前结果已采用或放弃，未修改。')
        return self.composite(job, analysis) if job.get('tone_pending') else job

    def _settled(self, job_id):
        job = self.get(job_id)
        return self.render_tone(job_id) if job.get('tone_pending') else job

    def replace(self, job_id, *, origin=None):
        job = self._settled(job_id)
        if job['mode'] != 'edit' or not job.get('composited'):
            raise ValueError('只有已完成的编辑结果可以替换原图。')
        return ImageReplacement(self.store, self.paths).replace(job,origin=origin)

    @staticmethod
    def board_title(conn, board):
        if board.get('kind') == 'creative':
            row = conn.execute("""SELECT p.title, n.title FROM creative_nodes n
                JOIN creative_projects p ON p.id=n.project_id WHERE p.id=? AND n.id=?""",
                (board.get('project_id'), board.get('node_id'))).fetchone()
            return (row[0] if row[0] == row[1] else f'{row[0]} / {row[1]}') if row else None
        if board.get('kind') == 'temporary':
            row = conn.execute("SELECT name FROM temporary_projects WHERE id=? AND kind='semantic'",
                               (board.get('project_id'),)).fetchone()
            return row[0] if row else None
        return None

    def resolve_board(self, job):
        """Find the source of a legacy job when its reference membership is unambiguous."""
        if job.get('board'):
            with self.store.connect(readonly=True) as conn:
                return job['board'] if self.board_title(conn, job['board']) else None
        image_ids = {item['image_id'] for item in job.get('references', ())}
        if not image_ids:
            return None
        placeholders = ','.join('?' for _ in image_ids)
        with self.store.connect(readonly=True) as conn:
            temporary = conn.execute(f"""SELECT p.id FROM temporary_projects p
                JOIN temporary_project_images t ON t.project_id=p.id
                WHERE p.kind='semantic' AND t.image_id IN ({placeholders})
                GROUP BY p.id HAVING COUNT(DISTINCT t.image_id)=?""", (*image_ids, len(image_ids))).fetchall()
            creative = conn.execute(f"""WITH RECURSIVE matches(node_id,image_id) AS (
                SELECT node_id,image_id FROM creative_node_images WHERE image_id IN ({placeholders})
                UNION
                SELECT n.parent_id,m.image_id FROM matches m JOIN creative_nodes n ON n.id=m.node_id
                WHERE n.parent_id IS NOT NULL
                ) SELECT n.id,n.project_id,n.parent_id FROM matches m JOIN creative_nodes n ON n.id=m.node_id
                GROUP BY n.id HAVING COUNT(*)=?""", (*image_ids, len(image_ids))).fetchall()
        parents = {row['parent_id'] for row in creative}
        boards = [dict(kind='creative', project_id=row['project_id'], node_id=row['id'])
                  for row in creative if row['id'] not in parents]
        boards.extend(dict(kind='temporary', project_id=row['id']) for row in temporary)
        return boards[0] if len(boards) == 1 else None

    def add_to_board(self, job_id, board):
        with self.store.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            job = self.get(job_id, conn)
            if job['state'] == 'board':
                return job
            if job['mode'] != 'reference' or job['state'] != 'ready':
                raise ValueError('只能将已完成的多图生图结果加入看板。')
            title = self.board_title(conn, board)
            if not title:
                raise ValueError('目标看板已不存在，结果仍可重新选择看板。')
            source = Path(job['file_path'])
            stat = source.stat()
            now = utc_now_iso()
            # Internal image records give the board normal stable IDs without
            # exposing this directory to the file watcher or library sidebar.
            conn.execute("INSERT OR IGNORE INTO folders(folder_path, added_at, is_active) VALUES(?,?,0)",
                         (str(source.parent), now))
            folder_id = conn.execute("SELECT id FROM folders WHERE folder_path=?", (str(source.parent),)).fetchone()[0]
            image_id, _ = self.store._upsert_image_on_connection(
                conn, now=now, folder_id=folder_id, file_path=str(source), file_size=stat.st_size,
                width=job['width'], height=job['height'], created_time_ns=None,
                modified_time_ns=stat.st_mtime_ns, duration_ms=None)
            conn.execute("""UPDATE images SET board_only=1, note='AI 多图参考',
                thumbnail_path=?, thumbnail_status='ready' WHERE id=?""", (job['thumbnail_path'], image_id))
            if board['kind'] == 'creative':
                table, key, owner = 'creative_node_images', 'node_id', board['node_id']
                project_table = 'creative_projects'
            else:
                table, key, owner = 'temporary_project_images', 'project_id', board['project_id']
                project_table = 'temporary_projects'
            conn.execute(f"""INSERT INTO {table}({key},image_id,sort_order,created_at,intent_label)
                VALUES(?,?,(SELECT COALESCE(MAX(sort_order),-1)+1 FROM {table} WHERE {key}=?),?,?)""",
                (owner, image_id, owner, now, 'AI 生成'))
            conn.execute(f'UPDATE {project_table} SET updated_at=? WHERE id=?', (now, board['project_id']))
            job.update(state='board', board=dict(board), board_title=title, saved_image_id=image_id, saved_at=utc_now_iso(), error='')
            self.save(job, conn)
        return job

    def pending_board_images(self):
        with self.store.connect(readonly=True) as conn:
            rows = conn.execute("""SELECT j.id, i.file_name, json_extract(j.payload,'$.board_title') AS board_title
                FROM generated_reference_jobs j
                JOIN images i ON i.id=json_extract(j.payload,'$.saved_image_id')
                WHERE json_extract(j.payload,'$.state')='board' AND i.board_only=1
                  AND (EXISTS(SELECT 1 FROM creative_node_images c WHERE c.image_id=i.id)
                    OR EXISTS(SELECT 1 FROM temporary_project_images t WHERE t.image_id=i.id))
                ORDER BY j.created_at, j.id""").fetchall()
        return [dict(row) for row in rows]

    def archive_board_image(self, job_id, directory, collection_id=None):
        directory = Path(directory).expanduser().resolve()
        if directory.is_relative_to(self.paths.data_dir.resolve()):
            raise ValueError('请选择 Eidory 数据目录以外的保存位置。')
        with self.store.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            job = self.get(job_id, conn)
            if job['state'] == 'adopted':
                return job
            if job['state'] != 'board':
                raise ValueError('此结果未加入看板。')
            image_id = job['saved_image_id']
            row = conn.execute("SELECT file_path FROM images WHERE id=? AND board_only=1", (image_id,)).fetchone()
            if not row:
                raise ValueError('看板图片已不存在。')
            source = Path(row['file_path'])
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f'AI-reference-{job_id}.png'
            if conn.execute('SELECT 1 FROM images WHERE file_path=? AND id<>?', (str(target), image_id)).fetchone():
                raise ValueError(f'已有图库图片使用文件名「{target.name}」。')
            if not target.exists():
                stage = target.with_suffix(f'.{uuid.uuid4().hex}.part')
                try:
                    shutil.copy2(source, stage)
                    try:
                        os.link(stage, target)
                    except OSError as exc:
                        if exc.errno not in {errno.EPERM, errno.ENOSYS, errno.ENOTSUP}:
                            raise
                        output = target.open('xb')
                        try:
                            with output:
                                with stage.open('rb') as prepared:
                                    shutil.copyfileobj(prepared, output)
                            shutil.copystat(stage, target)
                        except OSError:
                            target.unlink(missing_ok=True)
                            raise
                finally:
                    stage.unlink(missing_ok=True)
            elif digest(target) != digest(source):
                raise ValueError(f'保存位置有不同内容的同名文件「{target.name}」。')
            stat = target.stat()
            now = utc_now_iso()
            conn.execute("""INSERT INTO folders(folder_path, added_at, is_active) VALUES(?,?,1)
                ON CONFLICT(folder_path) DO UPDATE SET is_active=1""", (str(directory), now))
            folder_id = conn.execute('SELECT id FROM folders WHERE folder_path=?', (str(directory),)).fetchone()[0]
            conn.execute("""UPDATE images SET folder_id=?, file_path=?, file_name=?, file_size=?,
                modified_at=?, modified_time_ns=?, last_seen_at=?, is_missing=0, board_only=0 WHERE id=?""",
                (folder_id, str(target), target.name, stat.st_size, timestamp_ns_to_iso(stat.st_mtime_ns),
                 stat.st_mtime_ns, now, image_id))
            if collection_id is not None:
                self.store._assign_collection_images(conn, [image_id], collection_id, now)
            job.update(state='adopted', saved_path=str(target), file_path=str(target), error='')
            self.save(job, conn)
        try:
            source.unlink(missing_ok=True)
        except OSError:
            pass  # The archived file and stable board record are already committed.
        return job

    def adopt(self, job_id, directory, collection_id=None):
        job = self._settled(job_id)
        if job['state'] == 'adopted':
            return self.store.get_image(job['saved_image_id'])
        if job['mode'] == 'reference':
            raise ValueError('多图生图结果须先加入看板。')
        if job['state'] != 'ready' or (job['mode'] == 'edit' and not job.get('composited')):
            raise ValueError('请先等待结果完成。')
        directory = Path(directory).expanduser().resolve()
        if directory == self.root or self.root in directory.parents:
            raise ValueError('请选择候选缓存之外的永久保存位置。')
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / ('AI-'+job['mode']+'-'+job['id']+'.png')
        source = Path(job['file_path'])
        if target.exists() and digest(target) != digest(source):
            raise ValueError('目标存在不同内容的同名文件，未覆盖。')
        if not target.exists():
            stage = target.with_suffix('.part')
            shutil.copyfile(source, stage)
            os.replace(stage, target)
        sidecar = target.with_suffix('.json')
        sidecar.write_text(json.dumps({k: job[k] for k in ('prompt', 'seed', 'workflow', 'created_at', 'mode', 'tone', 'references') if k in job}, ensure_ascii=False, indent=2), encoding='utf-8')
        folder_id, now = self.store.add_folder(str(directory)), utc_now_iso()
        stat = target.stat()
        with Image.open(target) as image:
            width, height = image.size
        with self.store.connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            image_id, _ = self.store._upsert_image_on_connection(conn, now=now, folder_id=folder_id,
                file_path=str(target), file_size=stat.st_size, width=width, height=height,
                created_time_ns=getattr(stat, 'st_birthtime_ns', None), modified_time_ns=stat.st_mtime_ns, duration_ms=None)
            if collection_id:
                self.store._assign_collection_images(conn, [image_id], collection_id, now)
            label = {'generate': 'AI 生图', 'edit': 'AI 编辑副本'}[job['mode']]
            conn.execute('UPDATE images SET note=? WHERE id=?', (label, image_id))
            from eidory.core.library_records import record_copy
            record_copy(conn,job,image_id,target,'另存编辑副本' if job['mode']=='edit' else '保存生成结果',now)
            job.update(state='adopted', saved_image_id=image_id, saved_path=str(target), saved_at=now)
            self.save(job, conn)
        try:
            thumbnail = Thumbnailer(self.paths.thumbnail_dir).generate(image_id, str(target))
            self.store.update_thumbnail(image_id, str(thumbnail), 'ready')
        except (OSError, ValueError):
            pass
        return self.store.get_image(image_id)

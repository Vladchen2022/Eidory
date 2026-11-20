"""SeedVR2 candidates and crash-recoverable, identity-preserving media replacement."""
from __future__ import annotations

import hashlib
import base64
import io
import json
import math
import logging
import traceback
import os
from pathlib import Path
import shutil
import time
import uuid

from PIL import ExifTags, Image, ImageCms
from PIL.PngImagePlugin import PngInfo

from eidory.core.comfy_reference import ACTIVE_STATES, TASK_ISSUE_STATES, ComfyClient, GeneratedReferences, local_url, connection_message
from eidory.core.image_loader import open_local_image, oriented_pixels, srgb_pixels
from eidory.core.recycle_bin import RecycleBin
from eidory.core.thumbnailer import Thumbnailer
from eidory.core.time_utils import utc_now_iso, timestamp_ns_to_iso

FORMATS = {'JPEG', 'PNG', 'WEBP'}
REDUCED_INPUT_MAX_EDGE = 2048


def digest(path):
    with open(path, 'rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def output_size(width, height, factor):
    if not math.isfinite(factor) or factor <= 1 or factor > 8:
        raise ValueError('目标尺寸必须大于 AI 输入尺寸，放大倍数最多 8 倍。')
    if max(width, height) * factor > 4096:
        raise ValueError('输出长边最多 4096 像素，请降低倍数或指定长边。')
    size = tuple(round(n * factor) // 2 * 2 for n in (width, height))
    if min(size) < 2 or max(size) <= max(width, height):
        raise ValueError('按偶数像素对齐后，目标尺寸必须大于 AI 输入尺寸。')
    return size


def processing_input_size(width, height, *, reduce_input=False):
    """Reduce only the model input; the source and its backup keep their pixels."""
    if not reduce_input or max(width, height) <= REDUCED_INPUT_MAX_EDGE:
        return width, height
    scale = REDUCED_INPUT_MAX_EDGE / max(width, height)
    return tuple(max(1, round(n * scale)) for n in (width, height))


def source_info(path, *, ai_input=True):
    if Path(path).is_symlink():
        raise ValueError('请使用源文件，暂不替换符号链接图片。')
    with open_local_image(path) as image:
        if ai_input and (image.format not in FORMATS or getattr(image, 'n_frames', 1) != 1):
            raise ValueError('目前支持单帧 JPG、PNG 和 WebP 图片。')
        w, h = image.size
        if image.getexif().get(274, 1) in (5, 6, 7, 8):
            w, h = h, w
        return {'width': w, 'height': h, 'format': image.format}


def _color_profile(data):
    profile = ImageCms.ImageCmsProfile(io.BytesIO(data))
    space = profile.profile.xcolor_space.strip()
    mode = {'RGB': 'RGB', 'GRAY': 'L', 'CMYK': 'CMYK'}.get(space)
    if mode is None:
        raise ValueError(f'暂不支持图片的 {space} 色彩配置。')
    return profile, mode


def _srgb_input(original):
    return srgb_pixels(original)


def _replacement_colors(result, original, fmt, *, preserve_gray=True):
    alpha = result.getchannel('A') if 'A' in result.getbands() else None
    result = result.convert('RGB')
    profile_data = original.info.get('icc_profile')
    if profile_data:
        profile, mode = _color_profile(profile_data)
        supported = {'JPEG': {'L', 'RGB', 'CMYK'}, 'PNG': {'L', 'RGB'}, 'WEBP': {'RGB'}}
        if not preserve_gray:
            supported = {key: modes - {'L'} for key, modes in supported.items()}
        if mode in supported[fmt]:
            result = ImageCms.profileToProfile(result, ImageCms.createProfile('sRGB'), profile, outputMode=mode)
        else:
            # WebP always encodes RGB; attaching a GRAY profile would mislabel it.
            profile_data = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    elif preserve_gray and original.mode in {'L', 'LA'} and fmt != 'WEBP':
        result = result.convert('L')
    result.info.clear()
    if alpha is not None and fmt != 'JPEG':
        result.putalpha(alpha)
    return result, profile_data


def _replacement_exif(original, size):
    exif = original.getexif()
    if not exif:
        return None, []
    values = dict(exif)
    for tag in (ExifTags.IFD.Exif, ExifTags.IFD.GPSInfo):
        if tag in values:
            values[tag] = dict(exif.get_ifd(tag))
    details = values.get(ExifTags.IFD.Exif, {})
    if ExifTags.IFD.Interop in details:
        details[ExifTags.IFD.Interop] = dict(exif.get_ifd(ExifTags.IFD.Interop))

    omitted = []

    def finite(value):
        if isinstance(value, (tuple, list)):
            return all(finite(item) for item in value)
        if getattr(value, 'denominator', 1) == 0:
            return False
        return not isinstance(value, float) or math.isfinite(value)

    def clean(fields, prefix='IFD0'):
        result = {}
        for tag, value in fields.items():
            path = f'{prefix}/{int(tag)}'
            if isinstance(value, dict):
                result[tag] = clean(value, path)
            elif finite(value):
                result[tag] = value
            else:
                # Undefined rationals such as -32768/0 cannot be written by
                # Pillow. Omit only that field; the byte-for-byte backup retains it.
                omitted.append(path)
        return result

    values = clean(values)
    values[274] = 1
    for fields in (values, values.get(ExifTags.IFD.Exif, {})):
        for tag, value in ((256, size[0]), (257, size[1]), (40962, size[0]), (40963, size[1])):
            if tag in fields:
                fields[tag] = value
    prepared = Image.Exif()
    prepared.endian = exif.endian
    for tag, value in values.items():
        prepared[tag] = value
    return prepared.tobytes(), omitted


def seedvr_graph(input_name, factor, seed):
    def n(kind, **inputs):
        return {'class_type': kind, 'inputs': inputs}
    return {
        '1': n('LoadImage', image=input_name),
        '2': n('JoinImageWithAlpha', image=['1', 0], alpha=['1', 1]),
        '3': n('ResizeImageMaskNode', input=['2', 0], resize_type='scale by multiplier',
               **{'resize_type.multiplier': factor, 'scale_method': 'lanczos'}),
        '4': n('SeedVR2Preprocess', resized_images=['3', 0]),
        '5': n('UNETLoader', unet_name='seedvr2_7b_fp16.safetensors', weight_dtype='default'),
        '6': n('VAELoader', vae_name='seedvr2_ema_vae_fp16.safetensors'),
        '7': n('VAEEncodeTiled', pixels=['4', 0], vae=['6', 0], tile_size=512, overlap=128,
               temporal_size=4096, temporal_overlap=8),
        '8': n('SeedVR2Conditioning', model=['5', 0], vae_conditioning=['7', 0]),
        '9': n('KSampler', model=['5', 0], positive=['8', 0], negative=['8', 1], latent_image=['7', 0],
               seed=seed, steps=1, cfg=1.0, sampler_name='euler', scheduler='simple', denoise=1.0),
        '10': n('VAEDecodeTiled', samples=['9', 0], vae=['6', 0], tile_size=512, overlap=128,
                temporal_size=4096, temporal_overlap=8),
        '11': n('SeedVR2PostProcessing', images=['10', 0], original_resized_images=['3', 0], color_correction_method='lab'),
        '12': n('PreviewImage', images=['11', 0]),
    }


class UpscaleJobs(GeneratedReferences):
    def __init__(self, store, paths):
        self.store, self.paths = store, paths
        self.root = paths.data_dir / 'image-upscale'

    def all(self, image_id=None, *, states=None):
        sql, args = "SELECT json_remove(payload, '$.workflow') FROM image_upscale_jobs", ()
        conditions = []
        if image_id is not None:
            conditions.append('image_id=?')
            args += (image_id,)
        if states is not None:
            states = tuple(states)
            if not states:
                return []
            conditions.append("json_extract(payload, '$.state') IN (" + ','.join('?' for _ in states) + ')')
            args += states
        if conditions:
            sql += ' WHERE ' + ' AND '.join(conditions)
        with self.store.connect(readonly=True) as conn:
            return [json.loads(r[0]) for r in conn.execute(sql + ' ORDER BY created_at DESC, rowid DESC', args)]

    def task_counts(self):
        return self.poll_status()[:2]

    def poll_status(self):
        with self.store.connect(readonly=True) as conn:
            conn.execute("BEGIN")
            counted = ('ready', *TASK_ISSUE_STATES)
            placeholders = ','.join('?' for _ in counted)
            rows = dict(conn.execute(f"""SELECT json_extract(payload, '$.state'), COUNT(*)
                FROM image_upscale_jobs WHERE json_extract(payload, '$.state') IN
                ({placeholders}) GROUP BY 1""", counted))
            waiting = conn.execute("""SELECT EXISTS(SELECT 1 FROM image_upscale_jobs
                WHERE json_extract(payload, '$.state') = 'waiting')""").fetchone()[0]
            states = tuple(sorted(ACTIVE_STATES))
            row = conn.execute(
                "SELECT payload FROM image_upscale_jobs WHERE json_extract(payload, '$.state') IN ("
                + ",".join("?" for _ in states) + ") ORDER BY created_at, rowid LIMIT 1", states
            ).fetchone()
        active = json.loads(row[0]) if row else None
        failed = sum(rows.get(state, 0) for state in TASK_ISSUE_STATES)
        return rows.get('ready', 0), failed, bool(waiting), active

    def active(self):
        with self.store.connect(readonly=True) as conn:
            row = conn.execute("SELECT payload FROM image_upscale_jobs WHERE json_extract(payload,'$.state') IN ('submitting','unknown','queued','running','downloading','offline') ORDER BY created_at LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None

    def get(self, job_id):
        with self.store.connect(readonly=True) as conn:
            row = conn.execute('SELECT payload FROM image_upscale_jobs WHERE id=?', (job_id,)).fetchone()
        if not row:
            raise ValueError('放大任务不存在。')
        return json.loads(row[0])

    def save(self, job, conn=None):
        sql = '''INSERT INTO image_upscale_jobs(id,image_id,created_at,payload) VALUES(?,?,?,?)
                 ON CONFLICT(id) DO UPDATE SET payload=excluded.payload'''
        values = (job['id'], job['image_id'], job['created_at'], json.dumps(job, ensure_ascii=False))
        if conn is not None:
            conn.execute(sql, values)
        else:
            with self.store.connect() as conn:
                conn.execute(sql, values)

    def create(self, image_id, factor, url, *, reduce_input=False, queue_id=None):
        if self.active() or GeneratedReferences(self.store, self.paths).active():
            raise ValueError('请等待当前生图或放大任务完成。')
        key = queue_id or str(uuid.uuid4())
        job = self.get(key) if queue_id else dict(id=key, image_id=image_id, created_at=utc_now_iso())
        job.update(state='submitting', stage='准备图片', factor=factor, url=url,
                   reduce_input=reduce_input, error='')
        self.save(job)
        try:
            image = self.store.get_image(image_id)
            if image:
                job.update(file_name=image.file_name, source_path=image.file_path)
                self.save(job)
            expected = job.get('queued_source')
            if expected and (not image or [image.file_path, image.file_size, image.modified_time_ns] != expected):
                raise ValueError('排队后原图发生变化，请核对图片后重新加入队列。')
            return self._prepare(job)
        except Exception as exc:
            job.update(state='failed', error=f"{job['stage']}失败：{connection_message(exc)}",
                       diagnostic=traceback.format_exc(), failed_at=utc_now_iso())
            self.save(job)
            logging.getLogger('eidory.runtime').exception('Upscale %s failed during %s', key, job['stage'])
            raise ValueError(job['error']) from exc

    def _prepare(self, job):
        key, image_id, factor, reduce_input = job['id'], job['image_id'], job['factor'], job['reduce_input']
        url = job['url']
        image = self.store.get_image(image_id)
        if not image or image.is_missing:
            raise ValueError('原图已不在图库中。')
        source = Path(image.file_path)
        if job.get('queued_source'):
            queued_path, queued_size, queued_mtime = job['queued_source']
            stat = source.stat()
            if str(source) != queued_path or (stat.st_size, stat.st_mtime_ns) != (queued_size, queued_mtime):
                raise ValueError('排队后源文件发生变化，请核对图片后重新加入队列。')
        info = source_info(source)
        input_width, input_height = processing_input_size(info['width'], info['height'], reduce_input=reduce_input)
        width, height = output_size(input_width, input_height, factor)
        input_reduced = (input_width, input_height) != (info['width'], info['height'])
        directory = self.root / 'sources' / key
        directory.mkdir(parents=True, exist_ok=True)
        backup = directory / ('original' + source.suffix)
        shutil.copy2(source, backup)
        source_digest = digest(backup)
        if digest(source) != source_digest or source_info(backup) != info:
            raise ValueError('读取期间原图发生变化，请重试。')
        snapshot = directory / 'input.png'
        comparison = directory / 'comparison.png' if input_reduced else snapshot
        job.update(stage='转换色彩与尺寸')
        self.save(job)
        with open_local_image(backup) as original:
            rgb = _srgb_input(original)
            if input_reduced:
                # Compare against the full-size, correctly oriented/color-managed
                # source rather than the reduced model input.
                rgb.save(comparison, 'PNG')
                rgb = rgb.resize((input_width, input_height), Image.Resampling.LANCZOS)
            rgb.save(snapshot, 'PNG')
        job.update(id=key, prompt_id=key, client_id='eidory-upscale-' + key, image_id=image_id,
                   project_id=0, source_path=str(source), source_digest=source_digest,
                   original_path=str(backup), input_path=str(snapshot), source_info=info,
                   comparison_path=str(comparison),
                   input_info=dict(width=input_width, height=input_height, format='PNG'),
                   input_reduced=input_reduced,
                   target_width=width, target_height=height, factor=factor, seed=2026092701,
                   created_at=utc_now_iso(), submitted_at=time.time(), state='submitting', stage='上传输入', error='',
                   output_node='12', url=local_url(url))
        # Input upload is idempotent; the prompt identity is durable before POST /prompt.
        self.save(job)
        client = ComfyClient(job['url'])
        with snapshot.open('rb') as stream:
            uploaded = client.request('POST', '/upload/image', files={'image': (key + '.png', stream, 'image/png')},
                                      data={'type': 'input', 'subfolder': 'EidoryUpscale', 'overwrite': 'true'})
        name = '/'.join(filter(None, [uploaded.get('subfolder'), uploaded['name']]))
        job['workflow'] = seedvr_graph(name, factor, job['seed'])
        job['stage'] = '提交任务'
        self.save(job)
        return job

    def reconcile(self, job_id):
        job = self.get(job_id)
        if job['state'] == 'submitting' and not job.get('workflow'):
            job.update(state='failed', error='准备或上传被中断，任务尚未提交。可在任务中心重试。')
            self.save(job)
            return job
        job = super().reconcile(job_id)
        if job['state'] == 'ready' and (job['width'], job['height']) != (job['target_width'], job['target_height']):
            job.update(state='failed', error='服务返回的尺寸与目标不符，结果未替换原图。')
            self.save(job)
        return job

    def discard(self, job_id, *, undo=False):
        job = self.get(job_id)
        if job.get('purged_at'):
            raise ValueError('此任务的临时文件已清理，不能撤销丢弃。')
        if job['state'] != ('discarded' if undo else 'ready'):
            raise ValueError('只能丢弃尚未替换的结果。')
        # A recoverable discard, like reference candidates; never delete the source.
        job.update(state='ready' if undo else 'discarded', error='')
        self.save(job)
        return job


class ImageReplacement:
    def __init__(self, store, paths):
        self.store, self.paths = store, paths
        self.root = paths.data_dir / 'image-upscale' / 'replacements'
        self.recycle = RecycleBin(store, paths.data_dir, paths.thumbnail_dir)

    def latest(self, image_id):
        with self.store.connect(readonly=True) as conn:
            row = conn.execute("SELECT payload FROM image_replacements WHERE image_id=? AND state='applied' ORDER BY rowid DESC LIMIT 1", (image_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def restorable_web_hd(self, image_id):
        with self.store.connect(readonly=True) as conn:
            event = conn.execute('''SELECT payload FROM image_replacements WHERE image_id=?
                AND state IN ('applied','restored') ORDER BY rowid DESC LIMIT 1''', (image_id,)).fetchone()
        if event and json.loads(event[0]).get('kind') == 'recycle_restore':
            return None
        previous = self.latest(image_id)
        if previous and previous.get('kind') == 'web_hd' and previous.get('backup'):
            return previous
        return None

    def _save(self, record, conn):
        conn.execute('''INSERT INTO image_replacements(id,image_id,state,created_at,payload) VALUES(?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET state=excluded.state,payload=excluded.payload''',
            (record['id'], record['image_id'], record['state'], record['created_at'], json.dumps(record, ensure_ascii=False)))

    def replace(self, job, *, origin=None):
        if job['state'] != 'ready':
            raise ValueError('放大结果尚未准备好。')
        image = self.store.get_image(job['image_id'])
        if not image or image.file_path != job['source_path']:
            raise ValueError('原图已移动或移出图库，未进行替换。')
        source = Path(image.file_path)
        if source.is_symlink() or digest(source) != job['source_digest']:
            raise ValueError('原图已在外部发生变化，未覆盖；放大结果仍保留。')
        key = str(uuid.uuid4())
        directory = self.root / key
        directory.mkdir(parents=True, exist_ok=True)
        prepared = directory / ('replacement' + source.suffix)
        with open_local_image(source) as original, open_local_image(job['file_path']) as result:
            if result.size != (job['target_width'], job['target_height']):
                raise ValueError('结果尺寸不正确。')
            result = result.convert('RGBA' if 'A' in result.getbands() else 'RGB')
            omitted = self._write_replacement(
                original, result, prepared, preserve_gray=job.get('origin') != 'preview')
        kind = 'ai_edit' if job.get('origin') == 'preview' else 'ai_upscale'
        return self._apply(image.id, prepared, job['source_digest'], key=key, job_id=job['id'],
                           kind=kind, expected_path=str(source), metadata_omissions=omitted, origin=origin)

    @staticmethod
    def _write_replacement(original, result, prepared, *, preserve_gray=True, preserve_alpha=True):
        if preserve_alpha and ('A' in original.getbands() or 'transparency' in original.info):
            alpha = oriented_pixels(original).convert('RGBA').getchannel('A')
            result.putalpha(alpha.resize(result.size, Image.Resampling.LANCZOS))
        fmt = original.format
        result, profile = _replacement_colors(result, original, fmt, preserve_gray=preserve_gray)
        options = {}
        if profile:
            options['icc_profile'] = profile
        exif, omitted = _replacement_exif(original, result.size)
        if exif:
            options['exif'] = exif
        if fmt == 'JPEG':
            options.update(quality=98, subsampling=0)
        elif fmt == 'WEBP':
            options['lossless'] = True
            if original.info.get('xmp'):
                options['xmp'] = original.info['xmp']
        if fmt == 'PNG':
            text = PngInfo()
            for name, value in original.info.items():
                if isinstance(value, str):
                    text.add_text(name, value)
            options['pnginfo'] = text
        if original.info.get('dpi'):
            options['dpi'] = original.info['dpi']
        result.save(prepared, fmt, **options)
        return omitted

    def replace_import(self, image, incoming):
        source = Path(image.file_path)
        before = source.stat()
        signature = (before.st_size, before.st_mtime_ns)
        if signature != (image.file_size, image.modified_time_ns):
            raise ValueError('图库中的原图已变化，请刷新后重试。')
        original_digest = digest(source)
        candidate_digest = digest(incoming)
        if original_digest == candidate_digest:
            return image
        return self._apply(image.id, incoming, original_digest, expected_path=image.file_path,
                           indexed_signature=signature, candidate_digest=candidate_digest,
                           kind='import', semantic_edit=True)

    def replace_web_hd(self, image_id, source, candidate, prepared, expected_digest, indexed_signature):
        if source.is_symlink() or digest(source) != expected_digest:
            raise ValueError('原图已在外部发生变化，请重新打开搜索。')
        with open_local_image(source) as original, open_local_image(candidate) as downloaded:
            omitted = self._write_replacement(original, srgb_pixels(downloaded, strict=False), prepared,
                                              preserve_alpha=False)
        return self._apply(image_id, prepared, expected_digest, expected_path=str(source),
                           indexed_signature=indexed_signature, kind='web_hd', metadata_omissions=omitted)

    def restore(self, image_id, *, kind=None):
        previous = self.restorable_web_hd(image_id)
        if not previous or kind not in (None, 'web_hd'):
            raise ValueError('AI 替换只能从回收站确认恢复。')
        return self._apply(image_id, Path(previous['backup']), previous['after_digest'], restore_of=previous['id'])

    def restore_from_recycle(self, entry_id, image_id, expected_path, expected_digest, *, origin=None):
        entry = self.recycle.replacement_entry(entry_id)
        if entry is None or entry['image_id'] != image_id:
            raise ValueError('回收站里的原图已被移除。')
        previous = json.loads(entry['payload'])
        original = self.recycle.replacement_path(entry['stored_path'])
        if digest(original) != previous['before_digest']:
            raise ValueError('回收站中的原图内容已经变化。')
        return self._apply(image_id, original, expected_digest, expected_path=expected_path,
                           restore_of=previous['id'], kind='recycle_restore', recycle_entry_id=entry_id, origin=origin,
                           candidate_digest=previous['before_digest'], semantic_edit=(
                               previous.get('semantic_edit') or previous['after_digest'] != expected_digest))

    def _apply(self, image_id, candidate, expected_digest, *, key=None, job_id=None, restore_of=None,
               metadata_omissions=None, expected_path=None, indexed_signature=None, kind=None,
               recycle_entry_id=None, candidate_digest=None, semantic_edit=False, origin=None):
        image = self.store.get_image(image_id)
        if image is None or (expected_path is not None and image.file_path != expected_path):
            raise ValueError('图片已移动或移出图库。')
        source = Path(image.file_path)
        if source.is_symlink() or digest(source) != expected_digest:
            raise ValueError('原图已在外部发生变化，操作已停止。')
        key = key or str(uuid.uuid4())
        directory = self.root / key
        directory.mkdir(parents=True, exist_ok=True)
        ai_replacement = kind in {'ai_edit', 'ai_upscale'}
        recycle_original = ai_replacement or kind == 'import'
        before_stat = source.stat()
        backup = directory / ('original' + source.suffix) if not recycle_original and recycle_entry_id is None else None
        # Stage on the destination filesystem; rename must be atomic, even across volumes.
        stage = source.with_name('.eidory-upscale-' + key + '.part')
        record = dict(id=key, image_id=image_id, source=str(source), backup=str(backup) if backup else None, stage=str(stage),
                      before_digest=expected_digest, after_digest=digest(candidate), state='prepared',
                      action_origin=origin or '替换服务，未记录界面操作',
                      created_at=utc_now_iso(), job_id=job_id, restore_of=restore_of,
                      metadata_omissions=metadata_omissions or [])
        if kind:
            record['kind'] = kind
        if recycle_original:
            record['recycle_path'] = str(self.recycle.directory / 'replaced' / key / source.name)
        if semantic_edit:
            record['semantic_edit'] = True
        if ai_replacement:
            record.update(applied_result_path=str(candidate), retire_ai_input=True)
        if recycle_entry_id is not None:
            record.update(recycle_entry_id=recycle_entry_id, recycle_cleanup_path=str(candidate),
                          semantic_edit=bool(semantic_edit))
        if job_id:
            with self.store.connect(readonly=True) as conn:
                row = conn.execute('SELECT payload FROM generated_reference_jobs WHERE id=?', (job_id,)).fetchone()
            if row and json.loads(row[0]).get('origin') == 'preview':
                record['job_table'] = 'generated_reference_jobs'
                record['semantic_edit'] = True
        record.update(before_file_size=before_stat.st_size, before_modified_time_ns=before_stat.st_mtime_ns)
        journaled = False
        try:
            shutil.copyfile(candidate, stage)
            if restore_of:
                shutil.copystat(candidate, stage)
            else:
                shutil.copymode(source, stage)
            with stage.open('rb') as f:
                os.fsync(f.fileno())
            if digest(stage) != (candidate_digest or record['after_digest']):
                raise ValueError('替换文件在读取过程中发生变化。')
            if record['after_digest'] == expected_digest:
                raise ValueError('替换结果与当前位置的图片相同。')
            info = source_info(stage, ai_input=kind not in {'import', 'recycle_restore'})
            record['width'], record['height'] = info['width'], info['height']
            if recycle_original:
                record['original_size'] = source_info(source, ai_input=ai_replacement)
            with self.store.connect() as conn:
                conn.execute('PRAGMA synchronous=FULL')
                conn.execute('BEGIN IMMEDIATE')
                if conn.execute("SELECT 1 FROM image_replacements WHERE image_id=? AND state='prepared'",
                                (image_id,)).fetchone():
                    raise ValueError('此图片正在替换，请等当前操作结束。')
                self._save(record, conn)  # Durable recovery intent, before touching the source.
            journaled = True
            with self.store.connect() as conn:
                conn.execute('PRAGMA synchronous=FULL')
                conn.execute('BEGIN IMMEDIATE')
                current = conn.execute('SELECT file_path,file_size,modified_time_ns FROM images WHERE id=?',
                                       (image_id,)).fetchone()
                if not current or current[0] != str(source) or digest(source) != expected_digest:
                    raise ValueError('原图已改变，未替换。')
                if indexed_signature is not None and tuple(current)[1:] != indexed_signature:
                    raise ValueError('原图的图库记录与磁盘不同步，请重新扫描后再替换。')
                processing = conn.execute("SELECT 1 FROM embeddings WHERE image_id=? AND status='processing' UNION ALL SELECT 1 FROM ai_vision_tags WHERE image_id=? AND status='processing' LIMIT 1", (image_id, image_id)).fetchone()
                if processing:
                    raise ValueError('此图正在建立 AI 索引，请等索引完成后再替换。')
                if recycle_entry_id is not None:
                    entry = self.recycle.replacement_entry(recycle_entry_id, connection=conn)
                    if entry is None or (entry['replacement_id'], entry['stored_path']) != (restore_of, str(candidate)):
                        raise ValueError('回收站中的原图已被移除。')
                archive = Path(record['recycle_path']) if recycle_original else backup
                if archive is not None:
                    self._archive_original(source, archive, expected_digest)
                # Update the still-uncommitted database transaction before the rename.
                # An index/recycle failure leaves the source intact. A crash after the
                # rename is completed from the previously committed recovery journal.
                if kind == "import":
                    self._finish(record, conn, media_path=stage)
                os.replace(stage, source)
                RecycleBin._sync_directory(source.parent)
                if kind != "import":
                    self._finish(record, conn)
        except Exception:
            # If rename succeeded but the DB commit did not, recovery finishes the recorded
            # update. If no rename happened the candidate and original both remain intact.
            if journaled:
                self.recover(replacement_id=key)
                if kind == 'import':
                    with self.store.connect(readonly=True) as conn:
                        state = conn.execute('SELECT state FROM image_replacements WHERE id=?', (key,)).fetchone()
                    if state and state[0] == 'applied':
                        return self.store.get_image(image_id)
            raise
        finally:
            stage.unlink(missing_ok=True)
        self._cleanup(record)
        self._thumbnail(image_id)
        return self.store.get_image(image_id)

    @staticmethod
    def _archive_original(source, archive, expected_digest):
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, archive)
        with archive.open('rb') as stream:
            os.fsync(stream.fileno())
        if digest(archive) != expected_digest or source.is_symlink() or digest(source) != expected_digest:
            raise ValueError('存入原图时源文件已变化，操作已停止。')
        RecycleBin._sync_directory(archive.parent)
        RecycleBin._sync_directory(archive.parent.parent)

    def _finish(self, record, conn, *, media_path=None):
        stat = (media_path or Path(record['source'])).stat()
        if record.get('recycle_path'):
            image = dict(conn.execute('SELECT * FROM images WHERE id=?', (record['image_id'],)).fetchone())
            info = record['original_size']
            image.update(width=info['width'], height=info['height'], file_size=record['before_file_size'],
                         modified_time_ns=record['before_modified_time_ns'], thumbnail_path=None)
            self.recycle.add_replacement(record, image, conn)
        if record.get('recycle_entry_id') is not None:
            conn.execute('DELETE FROM replacement_trash WHERE id=?', (-record['recycle_entry_id'],))
        conn.execute('''UPDATE images SET file_size=?,width=?,height=?,modified_time_ns=?,modified_at=?,
                        thumbnail_status='pending',thumbnail_path=NULL,is_missing=0 WHERE id=?''',
                     (stat.st_size, record['width'], record['height'], stat.st_mtime_ns,
                      timestamp_ns_to_iso(stat.st_mtime_ns), record['image_id']))
        conn.execute('DELETE FROM image_hashes WHERE image_id=?', (record['image_id'],))
        conn.execute('INSERT OR REPLACE INTO media_fingerprints VALUES(?,?,?,?)',
                     (record['image_id'],stat.st_size,stat.st_mtime_ns,record['after_digest']))
        conn.execute('DELETE FROM research_features WHERE image_id=?',(record['image_id'],))
        # Same-framing replacements retain relative ink geometry.
        conn.execute('''UPDATE image_preview_annotations SET file_size=?,modified_time_ns=? WHERE image_id=?
                        AND file_size=? AND modified_time_ns=?''',
                     (stat.st_size, stat.st_mtime_ns, record['image_id'],
                      record.get('before_file_size'), record.get('before_modified_time_ns')))
        # Upscaling keeps semantic identity. Generative edits can change content;
        # invalidate machine-derived data while preserving manual tags and links.
        if record.get('semantic_edit'):
            self.store._mark_image_media_stale(conn, record['image_id'], utc_now_iso())
            if self.store._table_exists(conn, 'ai_vision_profile_results'):
                conn.execute("UPDATE ai_vision_profile_results SET status='stale' WHERE image_id=?", (record['image_id'],))
        record['state'] = 'restored' if record['restore_of'] else 'applied'
        self._save(record, conn)
        if record['restore_of']:
            row = conn.execute('SELECT payload FROM image_replacements WHERE id=?', (record['restore_of'],)).fetchone()
            previous = json.loads(row[0])
            if previous.get('semantic_snapshot') and record.get('kind') != 'recycle_restore':
                self._restore_semantics(conn, record['image_id'], previous['semantic_snapshot'])
            previous['state'] = 'restored'
            self._save(previous, conn)
            if previous.get('job_id'):
                table = previous.get('job_table', 'image_upscale_jobs')
                row = conn.execute(f'SELECT payload FROM {table} WHERE id=?', (previous['job_id'],)).fetchone()
                if row:
                    job = json.loads(row[0])
                    job.update(state='restored', error='')
                    conn.execute(f'UPDATE {table} SET payload=? WHERE id=?', (json.dumps(job, ensure_ascii=False), job['id']))
        if record['job_id']:
            table = record.get('job_table', 'image_upscale_jobs')
            row = conn.execute(f'SELECT payload FROM {table} WHERE id=?', (record['job_id'],)).fetchone()
            if row:
                job = json.loads(row[0])
                job.update(state='applied', error='')
                if record.get('applied_result_path'):
                    job['applied_result_path'] = record['applied_result_path']
                conn.execute(f'UPDATE {table} SET payload=? WHERE id=?', (json.dumps(job, ensure_ascii=False), job['id']))

    @staticmethod
    def _restore_semantics(conn, image_id, snapshot):
        conn.execute('UPDATE images SET embedding_status=? WHERE id=?', (snapshot['embedding_status'], image_id))
        for table in ('embeddings', 'color_features', 'ai_vision_tags', 'ai_vision_profile_results'):
            if table not in snapshot:
                continue
            conn.execute(f'DELETE FROM {table} WHERE image_id=?', (image_id,))
            for raw in snapshot[table]:
                row = {k: base64.b64decode(v['bytes']) if isinstance(v, dict) and 'bytes' in v else v for k, v in raw.items()}
                conn.execute(f'INSERT INTO {table} ('+','.join(row)+') VALUES ('+','.join('?' for _ in row)+')', tuple(row.values()))

    def _cleanup(self, record):
        if record['state'] == 'restored' and record.get('recycle_cleanup_path'):
            try:
                path = self.recycle.replacement_path(record['recycle_cleanup_path'])
                path.unlink(missing_ok=True)
                self.recycle._remove_empty_directory(path.parent)
            except (OSError, ValueError):
                logging.getLogger('eidory.runtime').exception('Could not remove restored recycle entry %s', record['id'])
                return
            record.pop('recycle_cleanup_path')
            with self.store.connect() as conn:
                self._save(record, conn)
        self._retire_ai_input(record)

    def _retire_ai_input(self, record):
        if record['state'] != 'applied' or not record.get('retire_ai_input') or not record.get('job_id'):
            return
        key = record['job_id']
        try:
            if str(uuid.UUID(key)) != key:
                return
        except ValueError:
            return
        subdir = 'generated-references/inputs' if record.get('semantic_edit') else 'image-upscale/sources'
        directory = self.paths.data_dir / subdir / key
        if directory.resolve() != self.paths.data_dir.resolve() / subdir / key:
            return
        try:
            if directory.exists():
                shutil.rmtree(directory)
        except OSError:
            logging.getLogger('eidory.runtime').exception('Could not retire temporary AI input %s', key)
            return
        record.pop('retire_ai_input')
        with self.store.connect() as conn:
            self._save(record, conn)

    def _thumbnail(self, image_id):
        image = self.store.get_image(image_id)
        if image:
            try:
                thumb = Thumbnailer(self.paths.thumbnail_dir).generate(image_id, image.file_path)
                self.store.update_thumbnail(image_id, str(thumb), 'ready')
            except (OSError, ValueError):
                pass  # Pending thumbnail can be rebuilt without losing the replacement.

    def recover(self, *, replacement_id=None):
        """Run before scanners/workers start; resolves a crash between rename and DB commit."""
        with self.store.connect(readonly=True) as conn:
            pending = [json.loads(r[0]) for r in conn.execute(
                "SELECT payload FROM image_replacements WHERE state='prepared' AND (? IS NULL OR id=?)",
                (replacement_id, replacement_id))]
        for record in pending:
            source = Path(record['source'])
            with self.store.connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                actual = digest(source) if source.is_file() else None
                row = conn.execute('SELECT file_path FROM images WHERE id=?', (record['image_id'],)).fetchone()
                if row and row[0] == str(source) and actual == record['after_digest']:
                    record['recovery_finalized'] = True
                    self._finish(record, conn)
                else:
                    record['state'] = 'aborted' if actual == record['before_digest'] else 'conflict'
                    self._save(record, conn)
            Path(record['stage']).unlink(missing_ok=True)
            if record['state'] == 'aborted' and record.get('recycle_path'):
                path = self.recycle.replacement_path(record['recycle_path'])
                path.unlink(missing_ok=True)
                self.recycle._remove_empty_directory(path.parent)
            if record['state'] in {'applied', 'restored'}:
                self._thumbnail(record['image_id'])
        with self.store.connect(readonly=True) as conn:
            retire = [json.loads(row[0]) for row in conn.execute(
                """SELECT payload FROM image_replacements WHERE (? IS NULL OR id=?) AND
                    ((state='applied' AND json_extract(payload,'$.retire_ai_input')=1) OR
                     (state='restored' AND json_extract(payload,'$.recycle_cleanup_path') IS NOT NULL))""",
                (replacement_id, replacement_id)
            )]
        for record in retire:
            self._cleanup(record)

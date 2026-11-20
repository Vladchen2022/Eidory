"""Find larger web copies and verify the frame before preserving library identity."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import http.client
import io
import ipaddress
from pathlib import Path
import socket
import time
from urllib.parse import quote, urljoin, urlsplit
from uuid import uuid4

import numpy as np
from PIL import Image
import requests

from eidory.core.duplicate_detection import comparison_scores
from eidory.core.image_loader import open_local_image, srgb_pixels
from eidory.core.image_upscale import FORMATS, digest, source_info
from eidory.core.web_search_credentials import vision_key


MAX_DOWNLOAD = 28 * 1024 * 1024
MAX_PIXELS = 32_000_000
MAX_CANDIDATES = 18
GOOGLE_VISION = 'https://vision.googleapis.com/v1/images:annotate'
WEB_FORMATS = FORMATS | {'AVIF'}


@dataclass(frozen=True)
class SearchImage:
    path: Path
    size: tuple[int, int]
    checksum: str
    signature: np.ndarray
    upload: bytes
    file_size: int
    modified_time_ns: int


@dataclass(frozen=True)
class HDCandidate:
    path: Path
    size: tuple[int, int]
    checksum: str
    source: str
    page: str = ''


def format_dimensions(size):
    return f'{size[0]:,} × {size[1]:,}'


def _signature(pixels):
    small = pixels.resize((32, 32), Image.Resampling.LANCZOS)
    if 'A' in small.getbands():
        background = Image.new('RGBA', small.size, 'white')
        small = Image.alpha_composite(background, small)
        # Include alpha in the comparison even for nominally white backgrounds.
        alpha = np.asarray(pixels.getchannel('A').resize(small.size), dtype=np.uint8)
    else:
        alpha = np.full((32, 32), 255, dtype=np.uint8)
    return np.dstack((np.asarray(small.convert('RGB')), alpha))


def _same_frame(left, right):
    left_rgb, right_rgb = left[:, :, :3], right[:, :, :3]
    alpha_error = np.abs(left[:, :, 3].astype(np.int16) - right[:, :, 3]).mean()
    if alpha_error > 8:
        return False
    structural, color_error = comparison_scores(left_rgb, right_rgb)
    if structural >= .90 and color_error <= .065:
        return True
    if color_error > .12:
        return False

    # Different scans of the same artwork can have a different white balance.
    # Allow a tonal difference only when the normalized structure and edges agree.
    normalized, edges = [], []
    for rgb in (left_rgb, right_rgb):
        rgb = rgb.astype(np.float32)
        normalized.append(np.clip((rgb - rgb.mean(axis=(0, 1))) /
                                  np.maximum(rgb.std(axis=(0, 1)), 8) * 48 + 128, 0, 255))
        luma = rgb @ np.array([.299, .587, .114], dtype=np.float32)
        edges.append(np.concatenate([np.diff(luma, axis=axis).ravel() for axis in (0, 1)]))
    structure, error = comparison_scores(*normalized)
    edge_strength = np.linalg.norm(edges[0]) * np.linalg.norm(edges[1])
    return (structure >= .86 and error <= .060 and edge_strength > 0
            and np.dot(*edges) / edge_strength >= .85)


def prepare_query(path):
    path = Path(path)
    original_stat = path.stat()
    info = source_info(path)
    checksum = digest(path)
    with open_local_image(path) as original:
        pixels = srgb_pixels(original, strict=False)
    current_stat = path.stat()
    if (digest(path) != checksum or current_stat.st_size != original_stat.st_size
            or current_stat.st_mtime_ns != original_stat.st_mtime_ns):
        raise ValueError('原图在读取期间发生变化，请重新打开搜索。')
    size = info['width'], info['height']
    signature = _signature(pixels)
    pixels.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    if 'A' in pixels.getbands():
        background = Image.new('RGB', pixels.size, 'white')
        background.paste(pixels, mask=pixels.getchannel('A'))
        pixels = background
    pixels.info.clear()
    stream = io.BytesIO()
    pixels.save(stream, 'JPEG', quality=92)
    return SearchImage(path, size, checksum, signature, stream.getvalue(),
                       original_stat.st_size, original_stat.st_mtime_ns)


def candidate_info(query, path):
    """Reject thumbnails, crops and visually similar pictures before comparison."""
    with open_local_image(path) as image:
        if image.format not in WEB_FORMATS:
            raise ValueError('候选须为单帧 JPG、PNG、WebP 或 AVIF 图片。')
        if image.width * image.height > MAX_PIXELS:
            raise ValueError('候选超过 3200 万像素。')
        if image.format == 'PNG':
            image.verify()
    with open_local_image(path) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('候选须为单帧 JPG、PNG、WebP 或 AVIF 图片。')
        width, height = image.size
        if image.getexif().get(274, 1) in (5, 6, 7, 8):
            width, height = height, width
        size = width, height
        comparison = f'候选 {format_dimensions(size)}，原图 {format_dimensions(query.size)}。'
        if width < query.size[0] or height < query.size[1] or size == query.size:
            raise ValueError(f'{comparison} 候选尺寸不足，请从来源网站下载原尺寸图片。')
        ratio = (width * query.size[1]) / (height * query.size[0])
        if min(ratio, 1 / ratio) < .985:
            raise ValueError(f'{comparison} 候选的画面比例与原图不符。')
        signature = _signature(srgb_pixels(image, strict=False))
    if not _same_frame(query.signature, signature):
        raise ValueError(f'{comparison} 候选与原图的完整画面不够一致。')
    return size


def _links(annotation):
    # A full-image match still has to pass a local pixel comparison.
    pages = {}
    for page in annotation.get('pagesWithMatchingImages', ()):
        page_url = page.get('url', '')
        for item in page.get('fullMatchingImages', ()):
            pages.setdefault(item.get('url'), page_url)
    urls = dict.fromkeys(item.get('url') for item in annotation.get('fullMatchingImages', ()))
    return [(url, pages.get(url, '')) for url in dict.fromkeys([*urls, *pages]) if url]


def _google_matches(query, api_key):
    body = {'requests': [{'image': {'content': base64.b64encode(query.upload).decode('ascii')},
                          'features': [{'type': 'WEB_DETECTION', 'maxResults': MAX_CANDIDATES}]}]}
    try:
        response = requests.post(GOOGLE_VISION, headers={'X-Goog-Api-Key': api_key}, json=body,
                                 timeout=(6, 25), allow_redirects=False)
    except requests.RequestException:
        raise ValueError('无法连接 Google Cloud Vision，请检查网络后重试。') from None
    if response.status_code in (400, 401, 403):
        raise ValueError('Google Cloud Vision 拒绝了请求。请在「设置 → 模型」核对密钥，并确认 Vision API 已启用、结算已开通。')
    if response.status_code == 429:
        raise ValueError('Google Cloud Vision 请求次数超限，请稍后重试。')
    if not 200 <= response.status_code < 300:
        raise ValueError(f'Google Cloud Vision 请求失败（HTTP {response.status_code}）。')
    try:
        result = response.json()['responses'][0]
        if result.get('error'):
            raise ValueError('Google Cloud Vision 未能分析这张图片。')
        return _links(result.get('webDetection', {}))
    except (KeyError, IndexError, TypeError):
        raise ValueError('Google Cloud Vision 返回了无法读取的结果。') from None


def _connect_public(url, timeout):
    url_parts = urlsplit(url)
    if (url_parts.scheme not in {'http', 'https'} or not url_parts.hostname
            or url_parts.username is not None or url_parts.password is not None):
        raise ValueError('请输入公开网页上的图片直链。')
    host = url_parts.hostname
    https = url_parts.scheme == 'https'
    port = url_parts.port or (443 if https else 80)
    if port != (443 if https else 80):
        raise ValueError('候选地址需要使用标准的 HTTP 或 HTTPS 端口。')
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    public = [address[4][0] for address in addresses if ipaddress.ip_address(address[4][0]).is_global]
    if not public or len(public) != len(addresses):
        raise ValueError('候选地址需要指向公开网站。')
    cls = http.client.HTTPSConnection if https else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout)
    # Pin the validated address. HTTPS still checks the certificate against the hostname.
    def connect(_, connect_timeout, source_address):
        for address in public:
            try:
                return socket.create_connection((address, port), connect_timeout, source_address)
            except OSError as exc:
                last_error = exc
        raise last_error

    conn._create_connection = connect
    target = quote(url_parts.path or '/', safe="/%:@!$&'()*+,;=-._~")
    if url_parts.query:
        target += '?' + quote(url_parts.query, safe="/?%:@!$&'()*+,;=-._~")
    return conn, target


def download_candidate(url, destination, *, deadline, cancelled):
    for _ in range(5):
        if cancelled():
            raise InterruptedError()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError()
        conn, target = _connect_public(url, min(5, remaining))
        try:
            conn.request('GET', target, headers={'User-Agent': 'Eidory/1.0 (image reference preview)',
                                                 'Accept': 'image/*'})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308) and response.getheader('Location'):
                url = urljoin(url, response.getheader('Location'))
                continue
            if response.status != 200:
                raise ValueError(f'图片网站未提供文件（HTTP {response.status}）。')
            media = response.getheader('Content-Type', '').split(';', 1)[0].lower()
            if media and not media.startswith('image/') and media != 'application/octet-stream':
                raise ValueError('该地址返回的是网页，请粘贴图片直链。')
            length = response.getheader('Content-Length')
            if length and length.isdigit() and int(length) > MAX_DOWNLOAD:
                raise ValueError('候选文件超过 28 MB。')
            with destination.open('wb') as stream:
                total = 0
                while chunk := response.read1(128 * 1024):
                    if cancelled():
                        raise InterruptedError()
                    if time.monotonic() >= deadline:
                        raise TimeoutError()
                    total += len(chunk)
                    if total > MAX_DOWNLOAD:
                        raise ValueError('候选文件超过 28 MB。')
                    stream.write(chunk)
                if length and length.isdigit() and total != int(length):
                    raise ValueError('候选图片下载不完整。')
            return url
        finally:
            conn.close()
    raise ValueError('候选链接重定向次数过多。')


def load_candidate(query, directory, *, url='', file=None, page='', deadline=None, cancelled=lambda: False):
    destination = directory / f'{uuid4().hex}.image'
    try:
        if file is not None:
            file = Path(file)
            if not file.is_file() or file.stat().st_size > MAX_DOWNLOAD:
                raise ValueError('请选择不超过 28 MB 的图片文件。')
            with file.open('rb') as original, destination.open('wb') as copy:
                copy.write(original.read(MAX_DOWNLOAD + 1))
            if destination.stat().st_size > MAX_DOWNLOAD:
                raise ValueError('候选文件超过 28 MB。')
            source = file.name
        else:
            source = download_candidate(url, destination, deadline=deadline or time.monotonic() + 16,
                                        cancelled=cancelled)
        size = candidate_info(query, destination)
        return HDCandidate(destination, size, digest(destination), source, page)
    except (OSError, ValueError, SyntaxError, http.client.HTTPException, Image.DecompressionBombError) as exc:
        destination.unlink(missing_ok=True)
        if isinstance(exc, (ValueError, InterruptedError)):
            raise
        raise ValueError('无法读取候选图片，文件可能不可访问、下载超时或格式有误。') from None


def search_google(query, directory, api_key, cancelled):
    matches = _google_matches(query, api_key)
    candidates = {}
    checked = 0
    deadline = time.monotonic() + 45
    for url, page in matches[:MAX_CANDIDATES]:
        if cancelled() or time.monotonic() >= deadline:
            break
        checked += 1
        try:
            item = load_candidate(query, directory, url=url, page=page, deadline=deadline, cancelled=cancelled)
        except (ValueError, InterruptedError):
            continue
        if item.checksum in candidates:
            item.path.unlink(missing_ok=True)
        else:
            candidates[item.checksum] = item
    return list(candidates.values()), checked


def search_configured_provider(query, directory, cancelled):
    if cancelled():
        raise InterruptedError()
    key = vision_key()
    if not key:
        raise ValueError('首次使用请在「设置 → 模型 → 高清搜图」配置 Google Cloud Vision 密钥。')
    if cancelled():
        raise InterruptedError()
    return search_google(query, directory, key, cancelled)


def replace_with_candidate(replacement, image_id, query, candidate, directory):
    if digest(candidate.path) != candidate.checksum:
        raise ValueError('候选文件已改变，请重新导入。')
    candidate_info(query, candidate.path)
    prepared = directory / ('replacement' + query.path.suffix)
    try:
        return replacement.replace_web_hd(
            image_id, query.path, candidate.path, prepared, query.checksum,
            (query.file_size, query.modified_time_ns))
    finally:
        prepared.unlink(missing_ok=True)

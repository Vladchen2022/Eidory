"""Content-based searches shared by the library tools and image-to-image search."""

from contextlib import ExitStack, contextmanager
from itertools import islice
import json
from pathlib import Path
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unicodedata

import cv2
import numpy as np
from PIL import ImageOps

from eidory.core.art_analysis import _detail_metrics
from eidory.core.file_identity import signature
from eidory.core.image_loader import open_local_image


def pixels(image, limit, *, original=False, mode="RGB"):
    paths = [image.file_path] if original else [image.thumbnail_path, image.file_path]
    for path in dict.fromkeys(p for p in paths if p):
        try:
            with open_local_image(path) as src:
                if src.format == "JPEG":
                    src.draft("RGB", (limit, limit))
                src.thumbnail((limit, limit))
                return np.asarray(ImageOps.exif_transpose(src).convert(mode))
        except (ValueError, OSError):
            continue
    raise ValueError("无法读取图像")


def feature_rows(store, images, kind, compute, stopped=lambda: False, *, compute_ids=None):
    stream = iter(images)
    while batch := list(islice(stream, 64)):
        ids = [i.id for i in batch]
        with store.connect(readonly=True) as conn:
            cached = {
                r[0]: tuple(r[1:])
                for r in conn.execute(
                    f"SELECT image_id,file_size,modified_time_ns,value FROM research_features WHERE kind=? AND image_id IN ({','.join('?' for _ in ids)})",
                    (kind, *ids),
                )
            }
        updates = []
        try:
            for image in batch:
                if stopped():
                    return
                expected = image.file_size, image.modified_time_ns
                found = cached.get(image.id)
                current = found is not None and found[:2] == expected
                if not current and compute_ids is not None and image.id not in compute_ids:
                    continue
                value = None
                try:
                    if signature(image.file_path) != expected:
                        raise ValueError("文件已更改，请先重新扫描")
                    if current:
                        value = found[2]
                    else:
                        value = compute(image)
                        if signature(image.file_path) != expected:
                            raise ValueError("读取期间文件已变化")
                        updates.append((kind, value, image.id, image.file_path, *expected))
                    yield image, value, ""
                except (OSError, ValueError, cv2.error) as e:
                    yield image, None, str(e)
        finally:
            if updates:
                with store.connect() as conn:
                    conn.executemany(
                        """INSERT OR REPLACE INTO research_features(image_id,file_size,modified_time_ns,kind,value)
                        SELECT id,file_size,modified_time_ns,?,? FROM images WHERE id=? AND file_path=? AND file_size=? AND modified_time_ns=?""",
                        updates,
                    )


def windows(w, h):
    yield (0, 0, w, h)
    for scale in (0.75, 0.5, 0.32):
        ww, hh = max(2, round(w * scale)), max(2, round(h * scale))
        for y in np.linspace(0, max(0, h - hh), 3).astype(int):
            for x in np.linspace(0, max(0, w - ww), 3).astype(int):
                yield (x, y, x + ww, y + hh)


def signatures(rgb):
    gray = cv2.cvtColor(cv2.resize(rgb, (36, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    low = cv2.resize(gray, (6, 6), interpolation=cv2.INTER_AREA).astype("float32").ravel()
    low -= low.mean()
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, angle = cv2.cartToPolar(gx, gy)
    bins = (angle * (4 / np.pi)).astype(int) % 4
    hist = np.stack(
        [cv2.resize(np.where(bins == b, mag, 0), (4, 4), interpolation=cv2.INTER_AREA) for b in range(4)]
    ).ravel()
    # Floor avoids amplifying tiny gradients in a uniform background.
    return np.concatenate([low / max(np.linalg.norm(low), 30), hist / max(np.linalg.norm(hist), 70)])


def window_features(image):
    img = pixels(image, 240)
    h, w = img.shape[:2]
    features = [signatures(img[y:b, x:r]) for x, y, r, b in windows(w, h)]
    return np.asarray(features, dtype=np.float16).tobytes()


def local_scores(
    store, reference, candidates, *, rect=None, stopped=lambda: False, progress=None, unreadable=None,
    compute_ids=None,
):
    source = pixels(reference, 640, original=True)
    if rect:
        h, w = source.shape[:2]
        x, y, r, b = rect
        source = source[
            round(y * h) : max(round(b * h), round(y * h) + 1),
            round(x * w) : max(round(r * w), round(x * w) + 1),
        ]
    h, w = source.shape[:2]
    if h < 2 or w < 2:
        raise ValueError("框选范围太小")
    boxes = [(0, 0, w, h)] if rect else list(windows(w, h))[:10]
    refs = np.stack([signatures(source[y:b, x:r]) for x, y, r, b in boxes])
    ranks = []
    unknown = 0
    for index, (img, blob, error) in enumerate(
        feature_rows(store, candidates, "shape-1", window_features, stopped, compute_ids=compute_ids), 1
    ):
        if blob is None:
            unknown += 1
            if unreadable:
                unreadable(img, error)
        else:
            desc = np.frombuffer(blob, np.float16).reshape(-1, 100).astype(np.float32)
            # A cropped query can match anywhere. For source retrieval one side must
            # describe the whole picture to avoid matching arbitrary small details.
            match = refs[:1] @ desc.T
            score = (
                float(match.max()) if rect else max(float(match.max()), float((refs @ desc[0]).max()))
            )
            ranks.append((score / 2, img))
        if progress:
            progress(index)
    ranks.sort(key=lambda i: (-i[0], i[1].id))
    return ranks, unknown


def keypoints(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    keys, desc = cv2.SIFT_create(nfeatures=650).detectAndCompute(gray, None)
    return gray, np.array([k.pt for k in keys], dtype=np.float32), desc


def aligned_score(source, candidate):
    gray, p1, d1 = source
    other, p2, d2 = keypoints(pixels(candidate, 640, original=True))
    if d1 is None or d2 is None or min(len(d1), len(d2)) < 10:
        return None
    pairs = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < 0.73 * b.distance]
    if len(pairs) < 10:
        return None
    a = p1[[m.queryIdx for m in pairs]]
    b = p2[[m.trainIdx for m in pairs]]
    affine, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
    if affine is None or mask.sum() < 10 or mask.mean() < 0.48:
        return None
    good = mask.ravel().astype(bool)
    if (
        max(
            cv2.contourArea(cv2.convexHull(a[good])) / gray.size,
            cv2.contourArea(cv2.convexHull(b[good])) / other.size,
        )
        < 0.06
    ):
        return None
    sz = other.shape[1], other.shape[0]
    overlap = cv2.warpAffine(np.ones_like(gray), affine, sz).astype(bool)
    area_scale = abs(np.linalg.det(affine[:, :2]))
    if overlap.sum() / max(1, min(gray.size * area_scale, other.size)) < 0.65:
        return None
    warp = cv2.warpAffine(gray, affine, sz)
    agreement = float(np.mean(np.abs(warp[overlap].astype(float) - other[overlap]) < 24))
    return 0.94 + 0.045 * agreement if agreement >= 0.73 else None


def source_matches(store, reference, candidates, stopped, vector_ids=()):
    # Search cached shapes across the entire scope, and only compute fresh descriptors
    # for the most promising candidates during an interactive similarity search.
    vector_ids = [iid for iid in vector_ids if iid in candidates]
    limit = 160
    compute_ids = None
    if len(candidates) > limit:
        chosen = dict.fromkeys(vector_ids[:limit])
        if len(chosen) < limit:
            ratio = (reference.width or 1) / (reference.height or 1)
            by_shape = sorted(
                candidates.values(),
                key=lambda image: abs((image.width or 1) / (image.height or 1) - ratio),
            )
            for image in by_shape:
                chosen[image.id] = None
                if len(chosen) >= limit:
                    break
        compute_ids = set(chosen)
    ranked, _ = local_scores(store, reference, candidates.values(), stopped=stopped, compute_ids=compute_ids)
    if stopped():
        return {}
    src = keypoints(pixels(reference, 640, original=True))
    if src[2] is None:
        return {}
    matches = {}
    ids = dict.fromkeys([im.id for _, im in ranked[:90]] + list(vector_ids)[:50])
    for iid in ids:
        if stopped():
            break
        try:
            score = aligned_score(src, candidates[iid])
            if score is not None:
                matches[iid] = score
        except (ValueError, OSError, cv2.error):
            continue
    return matches


def composition(image):
    rgba = pixels(image, 256, original=True, mode="RGBA")
    rgb, visible = rgba[:, :, :3], rgba[:, :, 3] >= 16
    if not visible.any():
        raise ValueError("图片没有可见像素")
    _, _, cells, center_x, center_y, balance = _detail_metrics(rgb, visible)
    luma = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[:, :, 0][visible]
    return json.dumps(
        dict(
            cells=cells,
            center_x=center_x,
            center_y=center_y,
            balance=balance,
            dark=float((luma < 32).mean()),
            light=float((luma >= 68).mean()),
        )
    ).encode()


def composition_match(blob, focus="", sparse="", tone="", center="", balance=""):
    data = json.loads(blob)
    bands = dict(zip(("左", "中", "右"), np.asarray(data["cells"]).reshape(3, 3).sum(axis=0)))
    weight = data["center_x"]
    centers = {"左": weight < 0.4, "中": 0.4 <= weight <= 0.6, "右": weight > 0.6}
    balance_ok = not balance or (
        data["balance"] >= 0.8 if balance == "symmetric" else data["balance"] < 0.65
    )
    return (
        balance_ok
        and (not center or centers[center])
        and (not focus or bands[focus] >= 0.44)
        and (not sparse or bands[sparse] <= 0.22)
        and (not tone or data[tone] >= 0.50)
    )


def normalized_text(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


@contextmanager
def text_reader(stopped=lambda: False):
    with ExitStack() as resources:
        bundle = getattr(sys, "_MEIPASS", None)
        root = Path(__file__).resolve().parents[3]
        helper = Path(bundle) / "EidoryText" if bundle else root / "build/helpers/EidoryText"
        if not helper.is_file():
            source = root / "tools/vision_text/EidoryText.swift"
            if bundle or sys.platform != "darwin" or not source.is_file():
                raise RuntimeError("未找到 macOS 文字识别组件")
            helper = Path(resources.enter_context(TemporaryDirectory())) / "EidoryText"
            subprocess.run(["xcrun", "swiftc", str(source), "-O", "-o", str(helper)], check=True)
        with _native_text_reader(helper, stopped) as recognize:
            yield recognize


@contextmanager
def _native_text_reader(helper, stopped):
    process = subprocess.Popen(
        [str(helper.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    try:

        def recognize(image):
            process.stdin.write((json.dumps(image.file_path) + "\n").encode())
            process.stdin.flush()
            start = time.monotonic()
            while not select.select([process.stdout], [], [], 0.15)[0]:
                if stopped() or time.monotonic() - start > 90:
                    raise RuntimeError("文字识别已停止或超时")
            reply = json.loads(process.stdout.readline())
            if "error" in reply:
                raise ValueError(reply["error"])
            return reply["text"].encode("utf-8")

        yield recognize
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdin.close()
        process.stdout.close()

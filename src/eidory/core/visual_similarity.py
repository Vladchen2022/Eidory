"""Compare spatial layout and contours of image-search candidates."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from eidory.core.image_loader import open_local_image
from eidory.models import ImageItem


def visual_signature(
    image: ImageItem, *, source_pixel_limit: int = 4_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    for path in dict.fromkeys((image.thumbnail_path, image.file_path)):
        if not path:
            continue
        try:
            with open_local_image(path) as pixels:
                if path == image.file_path and pixels.width * pixels.height > source_pixel_limit:
                    continue
                if pixels.format == "JPEG":
                    pixels.draft("RGB", (96, 96))
                ImageOps.exif_transpose(pixels, in_place=True)
                small = pixels.resize((48, 48), Image.Resampling.BILINEAR)
                if "A" in small.getbands() or "transparency" in small.info:
                    background = Image.new("RGBA", small.size, (128, 128, 128, 255))
                    small = Image.alpha_composite(background, small.convert("RGBA"))
                gray = small.convert("L").filter(ImageFilter.GaussianBlur(1))
                break
        except (OSError, ValueError):
            continue
    else:
        return None

    luma = np.asarray(gray, dtype=np.float32) / 255
    if np.std(luma) < .015:
        return None
    vertical, horizontal = np.gradient(luma)

    def cells(field: np.ndarray) -> np.ndarray:
        # Coarse spatial cells tolerate small shifts and suppress fine text and texture.
        pooled = field.reshape(8, 6, 8, 6).mean(axis=(1, 3)).ravel()
        return pooled - pooled.mean()

    layout = cells(luma)
    contours = np.concatenate((cells(horizontal), cells(vertical)))
    density = np.concatenate((cells(abs(horizontal)), cells(abs(vertical))))
    return (
        layout / max(np.linalg.norm(layout), 1e-6),
        contours / max(np.linalg.norm(contours), 1e-6),
        density / max(np.linalg.norm(density), 1e-6),
    )


def visual_similarity_score(
    reference: ImageItem,
    signature: tuple[np.ndarray, np.ndarray, np.ndarray],
    candidate: ImageItem,
    cosine: float,
) -> float:
    score = .74 * cosine
    if other := visual_signature(candidate):
        layout, contours, density = (
            max(0.0, float(left @ right)) for left, right in zip(signature, other)
        )
        score += .06 * layout + .12 * contours + .08 * density
    if reference.width and reference.height and candidate.width and candidate.height:
        ratio = (reference.width * candidate.height) / (candidate.width * reference.height)
        score *= .88 + .12 * min(ratio, 1 / ratio)
    return score

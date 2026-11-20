from __future__ import annotations

import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from eidory.core.metadata_store import MetadataStore
from eidory.models import ImageItem


UNASSIGNED_EXPORT_FOLDER = "未归类"


@dataclass
class ExportResult:
    target_dir: Path
    copied: int = 0
    skipped_missing: int = 0
    failed: int = 0
    directories: int = 0
    issues: list[str] = field(default_factory=list)


def export_images_to_directory(
    images: Iterable[ImageItem],
    target_dir: Path | str,
    *, store=None, metadata=False,
) -> ExportResult:
    target = Path(target_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    result = ExportResult(target, directories=1)
    from eidory.core import media_manifest
    from eidory.core.library_records import record_exports
    if metadata and store is None:
        raise ValueError("导出资料需要图库连接")
    entries = []
    exported = []
    for image in images:
        destination = _copy_image_file(image, target, result)
        if destination and store is not None:
            exported.append((image.id, destination))
            if metadata:
                try:
                    entries.append(media_manifest.entry(store, image, destination))
                except (OSError, ValueError, sqlite3.Error) as exc:
                    result.failed += 1
                    result.issues.append(f"{destination.name} · 图片已复制，资料未导出：{exc}")
    if exported:
        try:
            record_exports(store, exported)
        except sqlite3.Error as exc:
            result.issues.append(f"图片已复制，导出记录未写入：{exc}")
    if entries:
        try:
            media_manifest.write_manifest(target, entries)
        except OSError as exc:
            result.failed += len(entries)
            result.issues.append(f"图片已复制，资料清单未写入：{exc}")
    return result


def export_library_to_directory(
    store: MetadataStore,
    target_dir: Path | str,
) -> ExportResult:
    target = Path(target_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    result = ExportResult(target)

    def export_folder(directory, images):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            result.issues.append(f"{directory} · {exc}")
            for image in images:
                result.failed += 1
                result.issues.append(f"{image.file_path} · 无法创建导出目录 {directory.name}")
            return
        result.directories += 1
        for image in images:
            _copy_image_file(image, directory, result)

    for collection, segments in store.collection_export_paths():
        export_folder(target.joinpath(*safe_export_segments(segments)),
                      store.list_images_for_collection_direct(collection.id))
    unassigned = store.list_images_without_collections()
    if unassigned:
        export_folder(target / UNASSIGNED_EXPORT_FOLDER, unassigned)
    return result


def _copy_image_file(image: ImageItem, target_dir: Path, result: ExportResult) -> Path | None:
    source = Path(image.file_path)
    destination = None
    try:
        if image.is_missing or not source.is_file():
            result.skipped_missing += 1
            result.issues.append(f"{source} · 找不到源文件")
            return
        # Reserve the name before copying; a failed copy must not leave a partial export.
        while True:
            path = _unique_destination_path(target_dir / _safe_filename(image.file_name, image.id, image.file_ext))
            try:
                path.touch(exist_ok=False)
            except FileExistsError:
                continue
            destination = path
            break
        shutil.copy2(source, destination)
        result.copied += 1
        return destination
    except OSError as exc:
        result.failed += 1
        result.issues.append(f"{source} · {exc}")
        if destination is not None:
            try:
                destination.unlink(missing_ok=True)
            except OSError as cleanup_error:
                result.issues.append(f"{destination} · 无法清理未完成的副本（{cleanup_error}）")


def _unique_destination_path(path: Path) -> Path:
    if not path.exists() and not path.is_symlink():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    index = 2
    while True:
        candidate = parent / f"{stem}-{index}{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        index += 1


def safe_export_segments(names: Iterable[str]) -> tuple[str, ...]:
    segments = tuple(_safe_path_segment(name) for name in names)
    return segments or (UNASSIGNED_EXPORT_FOLDER,)


def _safe_path_segment(name: str) -> str:
    clean = re.sub(r"[\x00/]+", "_", name.strip())
    clean = clean.strip(" .")
    return clean[:120] or "未命名"


def _safe_filename(file_name: str, image_id: int, file_ext: str) -> str:
    clean = re.sub(r"[\x00/]+", "_", file_name.strip())
    clean = clean.strip(" .")
    if clean:
        return clean[:180]
    suffix = file_ext if file_ext.startswith(".") else f".{file_ext}" if file_ext else ""
    return f"image-{image_id}{suffix}"

"""Portable tags, logical folder chains and notes for ordinary file exports."""

from collections import defaultdict
import json
import os
from pathlib import Path
from stat import S_ISREG
from string import hexdigits
from uuid import uuid4

from eidory.core.file_identity import hash_file
from eidory.core.library_records import combined
from eidory.core.media_types import is_supported_media
from eidory.core.time_utils import utc_now_iso


def entry(store, image, destination):
    current = store.get_image(image.id)
    if current is None:
        raise ValueError("导出过程中图库记录已移除")
    digest = hash_file(destination)
    if hash_file(current.file_path, (current.file_size, current.modified_time_ns)) != digest:
        raise ValueError("复制期间源文件发生变化，请重新导出")
    return dict(
        name=destination.name,
        sha256=digest,
        size=destination.stat().st_size,
        tags=store.get_image_tags(image.id),
        note=current.note or "",
        folders=[[c.name for c in chain] for chain in store.collection_chains_for_image(image.id)],
    )


def write_manifest(directory, entries):
    path = directory / ("Eidory-" + uuid4().hex + ".eidory.json")
    stage = path.with_suffix(".part")
    try:
        with stage.open("x", encoding="utf-8") as f:
            json.dump(dict(format="eidory.media/1", images=entries), f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)
    return path


def _media_hash(path, sizes):
    if not is_supported_media(str(path)):
        return None
    try:
        stat = path.lstat()
        if S_ISREG(stat.st_mode) and stat.st_size in sizes:
            return hash_file(path, (stat.st_size, stat.st_mtime_ns))
    except (OSError, ValueError):
        pass
    return None


def import_manifest(store, scanner, path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("format") != "eidory.media/1"
        or not isinstance(data.get("images"), list)
    ):
        raise ValueError("不支持的图片清单")
    entries = data["images"]
    for e in entries:
        if (
            not isinstance(e, dict)
            or not isinstance(e.get("name"), str)
            or e["name"] in {"", ".", ".."}
            or Path(e["name"]).name != e["name"]
            or not isinstance(e.get("sha256"), str)
            or len(e["sha256"]) != 64
            or any(char not in hexdigits for char in e["sha256"])
            or type(e.get("size")) is not int
            or e["size"] < 0
            or not isinstance(e.get("tags"), list)
            or not all(isinstance(t, str) for t in e["tags"])
            or not isinstance(e.get("note"), str)
            or not isinstance(e.get("folders"), list)
            or not all(
                isinstance(c, list) and all(isinstance(n, str) and n.strip() for n in c)
                for c in e["folders"]
            )
        ):
            raise ValueError("图片清单有无效条目")
        e["sha256"] = e["sha256"].lower()
    if not entries:
        return 0, 0

    sizes = {e["size"] for e in entries}
    pool = defaultdict(list)
    for p in path.parent.iterdir():
        digest = _media_hash(p, sizes)
        if digest is not None:
            pool[digest].append(p)
    matched = {}
    pending = defaultdict(list)
    # Reserve exact filenames first so a renamed copy cannot steal another entry.
    for e in entries:
        p = path.parent / e["name"]
        digest = e["sha256"]
        if p not in matched and p in pool[digest]:
            matched[p] = e
        else:
            pending[digest].append(e)
    for digest, group in pending.items():
        options = [p for p in pool[digest] if p not in matched]
        if len(options) == len(group) == 1:
            matched[options[0]] = group[0]
    if not matched:
        return 0, len(entries)
    try:
        accepted = set(scanner.import_files([str(p) for p in matched]).image_ids)
    except FileNotFoundError:
        return 0, len(entries)
    count = 0
    for p, e in matched.items():
        image = store.get_image_by_path(p)
        if (
            not image
            or image.is_missing
            or image.id not in accepted
        ):
            continue
        try:
            if image.file_size != e["size"] or hash_file(p, (image.file_size, image.modified_time_ns)) != e["sha256"]:
                continue
        except (OSError, ValueError):
            continue
        with store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            live = conn.execute(
                "SELECT note FROM images WHERE id=? AND file_path=? AND modified_time_ns=? AND file_size=?",
                (image.id, str(p), image.modified_time_ns, image.file_size),
            ).fetchone()
            if live is None:
                continue
            now = utc_now_iso()
            conn.execute("UPDATE images SET note=? WHERE id=?", (combined(live[0], e["note"]), image.id))
            for tag in e["tags"]:
                conn.execute("INSERT OR IGNORE INTO tags(tag_name,created_at) VALUES(?,?)", (tag, now))
                conn.execute(
                    "INSERT OR IGNORE INTO image_tags(image_id,tag_id,created_at) SELECT ?,id,? FROM tags WHERE tag_name=?",
                    (image.id, now, tag),
                )
            for chain in e["folders"]:
                parent = None
                for name in chain:
                    conn.execute(
                        "INSERT OR IGNORE INTO collections(parent_id,name,created_at,updated_at) VALUES(?,?,?,?)",
                        (parent, name, now, now),
                    )
                    parent = conn.execute(
                        "SELECT id FROM collections WHERE parent_id IS ? AND name=? COLLATE NOCASE",
                        (parent, name),
                    ).fetchone()[0]
                if parent is not None:
                    conn.execute(
                        "INSERT OR IGNORE INTO image_collections VALUES(?,?,?)", (image.id, parent, now)
                    )
        count += 1
    return count, len(entries) - count

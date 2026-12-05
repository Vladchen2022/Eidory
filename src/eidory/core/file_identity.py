"""Identity survives renames. An ambiguous match is always left for manual review."""

from collections import defaultdict
import hashlib
import os
from pathlib import Path
from stat import S_ISREG
from eidory.core.time_utils import utc_now_iso, timestamp_ns_to_iso


def signature(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def _file_stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def hash_file(path, expected=None):
    path = Path(path)
    initial = path.lstat()
    if not S_ISREG(initial.st_mode):
        raise ValueError(f"请选择普通文件：{path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        if _file_stamp(before) != _file_stamp(initial):
            raise ValueError("读取时文件发生变化")
        if expected and (before.st_size, before.st_mtime_ns) != tuple(expected):
            raise ValueError("文件已变化，请重新扫描")
        if flags & getattr(os, "O_NONBLOCK", 0):
            os.set_blocking(stream.fileno(), True)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _file_stamp(before) != _file_stamp(path.lstat()):
            raise ValueError("读取时文件发生变化")
    return digest


def record_batch(store, items):
    items = list(items)
    if not items:
        return
    if len(items) > 500:
        for start in range(0, len(items), 500):
            record_batch(store, items[start : start + 500])
        return
    ids = [item[0] for item in items]
    with store.connect(readonly=True) as conn:
        known = {
            r[0]: tuple(r[1:])
            for r in conn.execute(
                f"SELECT image_id,file_size,modified_time_ns FROM media_fingerprints WHERE image_id IN ({','.join('?' for _ in ids)})",
                ids,
            )
        }
    fresh = []
    for iid, path, size, mtime in items:
        if known.get(iid) == (size, mtime):
            continue
        try:
            fresh.append((hash_file(path, (size, mtime)), iid, str(path), size, mtime))
        except (OSError, ValueError):
            continue
    if fresh:
        with store.connect() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO media_fingerprints
                SELECT id,file_size,modified_time_ns,? FROM images WHERE id=? AND file_path=?
                AND file_size=? AND modified_time_ns=?""",
                fresh,
            )


def known_hash(conn, image):
    for table, column in [("media_fingerprints", "sha256"), ("image_hashes", "file_sha256")]:
        row = conn.execute(
            f"SELECT {column} FROM {table} WHERE image_id=? AND file_size=? AND modified_time_ns=?",
            (image["id"], image["file_size"], image["modified_time_ns"]),
        ).fetchone()
        if row and row[0]:
            return row[0]
    return None


def _paths_by_size(root, sizes):
    paths = defaultdict(list)
    for directory, _, names in os.walk(root):
        for name in names:
            path = Path(directory, name)
            try:
                stat = path.lstat()
            except OSError:
                continue
            if stat.st_size in sizes and S_ISREG(stat.st_mode):
                paths[stat.st_size].append(path)
    return paths


def remap(store, old_root, new_root):
    old, new = (
        Path(os.path.abspath(os.path.expanduser(old_root))),
        Path(os.path.abspath(os.path.expanduser(new_root))),
    )
    new_resolved = new.resolve()
    if old.resolve() == new_resolved or not new.is_dir():
        raise ValueError("请选择不同且存在的新目录")
    with store.connect(readonly=True) as conn:
        rows = [
            dict(row)
            for row in conn.execute(
                """SELECT i.id, i.file_path, i.folder_id, i.file_size, i.modified_time_ns, f.folder_path,
                          COALESCE(NULLIF(m.sha256, ''), h.file_sha256) AS sha256
                   FROM images i JOIN folders f ON f.id=i.folder_id
                   LEFT JOIN media_fingerprints m ON m.image_id=i.id
                        AND m.file_size=i.file_size AND m.modified_time_ns=i.modified_time_ns
                   LEFT JOIN image_hashes h ON h.image_id=i.id
                        AND h.file_size=i.file_size AND h.modified_time_ns=i.modified_time_ns
                   WHERE i.file_path LIKE ? ESCAPE char(92)""",
                (store._folder_path_like(str(old)),),
            )
            if Path(row["file_path"]).is_relative_to(old)
        ]
    sizes = {r["file_size"] for r in rows}
    pool = None
    cache = {}

    def digest(p):
        if p not in cache:
            try:
                stat = p.lstat()
                if not S_ISREG(stat.st_mode) or not p.resolve().is_relative_to(new_resolved):
                    raise ValueError("文件不在新目录内")
                cache[p] = (_file_stamp(stat), hash_file(p, (stat.st_size, stat.st_mtime_ns)))
            except (OSError, ValueError, RuntimeError):
                cache[p] = (None, None)
        return cache[p][1]

    digest_by_size = {}
    matches = {}
    counts = dict(
        folders_updated=0, folders_merged=0, images_updated=0, relinked=0, still_missing=0, conflicts=0
    )
    for row in rows:
        source = Path(row["file_path"])
        expected = row["sha256"]
        if not expected and source.is_file():
            try:
                expected = hash_file(source, (row["file_size"], row["modified_time_ns"]))
            except (OSError, ValueError):
                pass
        relative = new / source.relative_to(old)
        if expected and digest(relative) == expected:
            selected = [relative]
        else:
            size = row["file_size"]
            if expected and size not in digest_by_size:
                if pool is None:
                    pool = _paths_by_size(new, sizes)
                hashes = defaultdict(list)
                for p in pool[size]:
                    hashes[digest(p)].append(p)
                digest_by_size[size] = hashes
            selected = digest_by_size.get(size, {}).get(expected, []) if expected else []
        if len(selected) == 1:
            matches[row["id"]] = selected[0]
        elif relative.exists() or len(selected) > 1 or not expected:
            counts["conflicts"] += 1
    used = defaultdict(int)
    for p in matches.values():
        used[p] += 1
    relocated_by_folder = defaultdict(list)
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for row in rows:
            p = matches.get(row["id"])
            if (
                not p
                or used[p] != 1
                or conn.execute(
                    "SELECT 1 FROM images WHERE file_path=? AND id!=?", (str(p), row["id"])
                ).fetchone()
            ):
                counts["conflicts"] += int(bool(p))
                counts["still_missing"] += int(not Path(row["file_path"]).is_file())
                continue
            try:
                stat = p.lstat()
                if cache[p][0] != _file_stamp(stat) or not p.resolve().is_relative_to(new_resolved):
                    raise ValueError()
            except (ValueError, OSError, RuntimeError):
                counts["conflicts"] += 1
                counts["still_missing"] += 1
                continue
            size, mtime = stat.st_size, stat.st_mtime_ns
            now = utc_now_iso()
            changed = conn.execute(
                """UPDATE images SET file_path=?,file_name=?,file_ext=?,file_size=?,modified_time_ns=?,
                modified_at=?,last_seen_at=?,is_missing=0 WHERE id=? AND file_path=? AND file_size=? AND modified_time_ns=?""",
                (
                    str(p),
                    p.name,
                    p.suffix.lower(),
                    size,
                    mtime,
                    timestamp_ns_to_iso(mtime),
                    now,
                    row["id"],
                    row["file_path"],
                    row["file_size"],
                    row["modified_time_ns"],
                ),
            ).rowcount
            if changed:
                conn.execute(
                    "INSERT OR REPLACE INTO media_fingerprints VALUES(?,?,?,?)",
                    (row["id"], size, mtime, cache[p][1]),
                )
                counts["images_updated"] += 1
                counts["relinked"] += 1
                relocated_by_folder[row["folder_id"]].append(row["id"])
        for fid, root in {(r["folder_id"], Path(r["folder_path"])) for r in rows}:
            if not root.is_relative_to(old):
                continue
            target = str(new / root.relative_to(old))
            relocated = relocated_by_folder[fid]
            if not relocated:
                continue
            total = conn.execute("SELECT count(*) FROM images WHERE folder_id=?", (fid,)).fetchone()[0]
            other = conn.execute("SELECT id FROM folders WHERE folder_path=?", (target,)).fetchone()
            if len(relocated) == total and not other:
                conn.execute("UPDATE folders SET folder_path=?,is_active=1 WHERE id=?", (target, fid))
                counts["folders_updated"] += 1
            else:
                conn.execute(
                    "INSERT OR IGNORE INTO folders(folder_path,added_at) VALUES(?,?)",
                    (target, utc_now_iso()),
                )
                conn.executemany(
                    "UPDATE images SET folder_id=(SELECT id FROM folders WHERE folder_path=?) WHERE id=?",
                    ((target, iid) for iid in relocated),
                )
                if len(relocated) == total:
                    conn.execute("DELETE FROM folders WHERE id=?", (fid,))
                    counts["folders_merged"] += 1
    return counts

"""Move library records and source files through Eidory's recycle bin."""
from __future__ import annotations

import filecmp
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
from uuid import uuid4


@dataclass
class RecycleResult:
    image_ids: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class RecycleBin:
    def __init__(self, store, data_dir: Path, thumbnail_dir: Path):
        self.store = store
        self.directory = data_dir / "recycle-bin"
        self.thumbnail_dir = thumbnail_dir.resolve()

    @staticmethod
    def _source_stat(path: Path):
        value = path.lstat()
        if not stat.S_ISREG(value.st_mode):
            raise ValueError("源文件不是普通文件")
        return value

    @staticmethod
    def _signature(value):
        return value.st_size, value.st_mtime_ns

    def replacement_path(self, stored_path: str) -> Path:
        path = Path(stored_path)
        root = (self.directory / 'replaced').resolve()
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('被替换原图的回收路径无效。')
        return path

    def replacement_entry(self, entry_id: int, *, connection=None):
        if entry_id >= 0:
            return None
        if connection is None:
            with self.store.connect(readonly=True) as conn:
                return self.replacement_entry(entry_id, connection=conn)
        return connection.execute('''SELECT t.*, r.image_id, r.payload FROM replacement_trash t
            JOIN image_replacements r ON r.id=t.replacement_id WHERE t.id=?''', (-entry_id,)).fetchone()

    @staticmethod
    def add_replacement(record, image, conn):
        conn.execute('''INSERT INTO replacement_trash (replacement_id,stored_path,image_json,deleted_at)
            VALUES (?,?,?,?)''', (record['id'], record['recycle_path'], json.dumps(image, ensure_ascii=False),
                                  record['created_at']))

    def move(self, images, *, move_source: bool, batch_id: str, prepare_merge=None) -> RecycleResult:
        result = RecycleResult()
        if not move_source:
            result.image_ids = self.store.trash_images([image.id for image in images], batch_id)
            return result

        prepared = {}
        eligible = []
        staging = self.directory / batch_id
        for image in images:
            original = Path(image.file_path)
            backup = staging / f"{image.id}{original.suffix.lower()}"
            try:
                before = self._source_stat(original)
            except FileNotFoundError:
                eligible.append(image.id)
                continue
            except (OSError, ValueError) as error:
                result.errors.append(f"{image.file_name}：{error}")
                continue
            try:
                staging.mkdir(parents=True, exist_ok=True)
                if self._signature(before) != (image.file_size, image.modified_time_ns):
                    raise ValueError("源文件已变化，请更新图库后重试")
                shutil.copy2(original, backup, follow_symlinks=False)
                after = self._source_stat(original)
                saved = self._source_stat(backup)
                if (after.st_dev, after.st_ino, self._signature(after)) != (
                    before.st_dev, before.st_ino, self._signature(before)
                ) or self._signature(saved) != self._signature(before):
                    raise ValueError("复制时源文件发生变化")
                with backup.open("rb") as file:
                    os.fsync(file.fileno())
                eligible.append(image.id)
                prepared[image.id] = (original, backup, after)
            except (OSError, ValueError) as error:
                backup.unlink(missing_ok=True)
                result.errors.append(f"{image.file_name}：{error}")

        try:
            if staging.is_dir():
                for directory in (staging, self.directory, self.directory.parent):
                    self._sync_directory(directory)
            stored = {key: (str(backup), *self._signature(source_stat))
                      for key, (_, backup, source_stat) in prepared.items()}
            if prepare_merge is None:
                result.image_ids = self.store.trash_images(eligible, batch_id, stored_sources=stored)
            else:
                if len(prepared) != len(images):
                    raise ValueError("部分副本无法安全移入回收站，本组未合并")
                with self.store.connect() as conn:
                    conn.execute("PRAGMA synchronous=FULL")
                    conn.execute("BEGIN IMMEDIATE")
                    prepare_merge(conn, stored)
                    result.image_ids = self.store._trash_images(conn, eligible, batch_id, stored_sources=stored)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        moved = set(result.image_ids)
        for image_id, (original, backup, previous) in prepared.items():
            if image_id not in moved:
                backup.unlink(missing_ok=True)
                continue
            try:
                # Serialize the final unlink with restore and permanent deletion.
                with self.store.connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    record = self.store.trash_record(image_id, connection=conn)
                    if record is None or record["batch_id"] != batch_id:
                        continue
                    try:
                        current = self._source_stat(original)
                    except FileNotFoundError:
                        pass
                    else:
                        if (current.st_dev, current.st_ino, self._signature(current)) != (
                            previous.st_dev, previous.st_ino, self._signature(previous)
                        ):
                            raise ValueError("原路径内容已变化，保留当前文件")
                        original.unlink()
                        self._sync_directory(original.parent)
                    conn.execute("UPDATE library_trash SET source_pending=0 WHERE image_id=?", (image_id,))
            except (OSError, ValueError, sqlite3.Error) as error:
                result.errors.append(f"{original.name}：已保存回收副本，原路径处理失败（{error}）")
        self._remove_empty_directory(staging)
        return result

    def restore(self, image_ids) -> RecycleResult:
        result = RecycleResult()
        for image_id in dict.fromkeys(image_ids):
            record = None
            try:
                with self.store.connect() as conn:
                    conn.execute("PRAGMA synchronous=FULL")
                    conn.execute("BEGIN IMMEDIATE")
                    record = self.store.trash_record(image_id, connection=conn)
                    if record is None:
                        continue
                    original = Path(record["file_path"])
                    backup = self._backup_path(record)
                    if backup is not None:
                        self._restore_source(original, backup, record)
                    self.store.restore_trash_record(image_id, conn)
                result.image_ids.append(image_id)
                if backup is not None:
                    backup.unlink(missing_ok=True)
                    self._remove_empty_directory(backup.parent)
            except (OSError, ValueError, sqlite3.Error) as error:
                result.errors.append(f"{Path(record['file_path']).name if record else image_id}：{error}")
        return result

    def purge(self, image_ids) -> RecycleResult:
        result = RecycleResult()
        for image_id in dict.fromkeys(image_ids):
            if image_id < 0:
                try:
                    with self.store.connect() as conn:
                        conn.execute('BEGIN IMMEDIATE')
                        entry = self.replacement_entry(image_id, connection=conn)
                        if entry is None:
                            continue
                        path = self.replacement_path(entry['stored_path'])
                        path.unlink(missing_ok=True)
                        self._remove_empty_directory(path.parent)
                        conn.execute('DELETE FROM replacement_trash WHERE id=?', (-image_id,))
                    result.image_ids.append(image_id)
                except (OSError, ValueError, sqlite3.Error) as error:
                    result.errors.append(str(error))
                continue
            record = None
            try:
                with self.store.connect() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    record = self.store.trash_record(image_id, connection=conn)
                    if record is None:
                        continue
                    backup = self._backup_path(record)
                    if backup is not None:
                        original = Path(record["file_path"])
                        # If an interrupted move left the original in place,
                        # delete it only when it still matches the archived file.
                        if record["source_pending"] and self._same_source(original, backup, record):
                            original.unlink()
                        backup.unlink(missing_ok=True)
                        self._remove_empty_directory(backup.parent)
                    conn.execute("DELETE FROM library_trash WHERE image_id=?", (image_id,))
                result.image_ids.append(image_id)
                thumbnail = record["thumbnail_path"]
                if thumbnail:
                    path = Path(thumbnail).resolve()
                    if path.is_relative_to(self.thumbnail_dir) and not self.store.thumbnail_path_in_use(str(path)):
                        path.unlink(missing_ok=True)
            except (OSError, ValueError, sqlite3.Error) as error:
                result.errors.append(f"{Path(record['file_path']).name if record else image_id}：{error}")
        return result

    def _backup_path(self, record) -> Path | None:
        if not record["stored_path"]:
            return None
        path = Path(record["stored_path"])
        if path.is_symlink() or not path.resolve().is_relative_to(self.directory.resolve()):
            raise ValueError("回收副本路径无效")
        return path

    def _same_source(self, original: Path, backup: Path, record) -> bool:
        if not original.is_file() or original.is_symlink() or not backup.is_file():
            return False
        saved = json.loads(record["snapshot_json"])["images"][0]
        return (
            self._signature(original.stat()) == (saved["file_size"], saved["modified_time_ns"])
            and filecmp.cmp(original, backup, shallow=False)
        )

    def _restore_source(self, original: Path, backup: Path, record) -> None:
        if original.exists() or original.is_symlink():
            if not self._same_source(original, backup, record):
                raise ValueError("原路径已有其他文件，已保留回收副本")
            return
        if not backup.is_file():
            raise ValueError("找不到回收副本")
        saved = json.loads(record["snapshot_json"])["images"][0]
        if self._signature(self._source_stat(backup)) != (saved["file_size"], saved["modified_time_ns"]):
            raise ValueError("回收副本已变化")
        original.parent.mkdir(parents=True, exist_ok=True)
        stage = original.parent / f".eidory-restore-{uuid4().hex}.tmp"
        try:
            shutil.copy2(backup, stage)
            with stage.open("rb") as file:
                os.fsync(file.fileno())
            # Linking a complete copy commits without replacing an occupant.
            os.link(stage, original)
            self._sync_directory(original.parent)
        finally:
            stage.unlink(missing_ok=True)

    @staticmethod
    def _sync_directory(directory: Path) -> None:
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _remove_empty_directory(directory: Path) -> None:
        try:
            directory.rmdir()
        except OSError:
            pass

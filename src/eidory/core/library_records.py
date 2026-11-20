"""Library references, edit records and content-checked consolidation."""

import json
from uuid import uuid4

from eidory.core.file_identity import hash_file
from eidory.core.project_state import REFERENCE_STATUSES
from eidory.core.time_utils import utc_now_iso


def combined(*parts):
    result = ""
    for part in parts:
        if not part or part == result or part in result.split("\n\n"):
            continue
        result = result + "\n\n" + part if result else part
    return result


def project_usage(store, iid):
    with store.connect(readonly=True) as conn:
        rows = conn.execute(
            """WITH RECURSIVE paths(id,label) AS (
                SELECT id,title FROM creative_nodes WHERE parent_id IS NULL
                UNION ALL SELECT child.id,paths.label || ' / ' || child.title FROM creative_nodes child
                JOIN paths ON child.parent_id=paths.id)
            SELECT p.title, paths.label, d.status, d.purpose, i.intent_label, r.note
            FROM creative_node_images i JOIN creative_nodes n ON n.id=i.node_id
            JOIN creative_projects p ON p.id=n.project_id JOIN paths ON paths.id=n.id
            LEFT JOIN creative_reference_decisions d USING(node_id,image_id)
            LEFT JOIN creative_reference_notes r USING(node_id,image_id)
            WHERE i.image_id=? ORDER BY p.title,n.sort_order,n.id""",
            (iid,),
        )
        result = [
            (
                p,
                n,
                REFERENCE_STATUSES.get(status or "candidate", status),
                combined(purpose, intent, note),
            )
            for p, n, status, purpose, intent, note in rows
        ]
        result.extend(
            (name, "", kind or "项目", combined(label, query))
            for name, kind, label, query in conn.execute(
                """SELECT p.name,CASE p.kind WHEN 'semantic' THEN '语义探针' WHEN 'search' THEN '搜索结果集'
               ELSE p.kind END,i.intent_label,i.intent_query FROM temporary_project_images i
               JOIN temporary_projects p ON p.id=i.project_id WHERE i.image_id=? ORDER BY p.name""",
                (iid,),
            )
        )
        return result


def record_copy(conn, job, result_id, destination, action, timestamp):
    conn.execute(
        """INSERT OR IGNORE INTO media_derivations
        (operation_id,source_image_id,result_image_id,operation,source_path,result_path,created_at)
        VALUES(?,?,?,?,?,?,?)""",
        (
            f"{job['id']}:{result_id}:{action}",
            job.get("image_id"),
            result_id,
            action,
            job.get("source_path"),
            str(destination),
            timestamp,
        ),
    )


def history(store, iid):
    events = []
    with store.connect(readonly=True) as conn:
        copy_ids = set()
        for row in conn.execute(
            """SELECT * FROM media_derivations WHERE source_image_id=? OR result_image_id=?""",
            (iid, iid),
        ):
            copy_ids.add(row["operation_id"])
            events.append(
                (
                    row["created_at"],
                    row["operation"],
                    "已保存",
                    combined(row["source_path"], row["result_path"]),
                )
            )
        for (raw,) in conn.execute("SELECT payload FROM image_replacements WHERE image_id=?", (iid,)):
            r = json.loads(raw)
            label = (
                "从回收站换回"
                if r.get("kind") == "recycle_restore"
                else "恢复先前版本"
                if r.get("restore_of")
                else "导入替换"
                if r.get("kind") == "import"
                else "AI 编辑替换"
                if r.get("semantic_edit")
                else "高清图替换"
                if r.get("kind") == "web_hd"
                else "图片替换"
            )
            if (
                r.get("job_table") != "generated_reference_jobs"
                and r.get("job_id")
                and not r.get("restore_of")
            ):
                label = "AI 放大替换"
            status = {
                "prepared": "未完成",
                "aborted": "已中止",
                "conflict": "文件冲突",
                "applied": "已应用",
                "restored": "已完成",
            }.get(r.get("state"), "未知")
            events.append(
                (
                    r["created_at"],
                    label,
                    status,
                    combined(
                        r.get("source"),
                        r.get("action_origin", "旧记录未记载操作来源"),
                        "中断后补记完成" if r.get("recovery_finalized") else "",
                    ),
                )
            )
        for (raw,) in conn.execute(
            """SELECT payload FROM image_upscale_jobs WHERE image_id=? OR EXISTS
                (SELECT 1 FROM json_each(payload,'$.copies') WHERE json_extract(value,'$.image_id')=?)""",
            (iid, iid),
        ):
            job = json.loads(raw)
            events.append(
                (job["created_at"], "创建放大任务", job.get("state", ""), job.get("source_path", ""))
            )
            for c in job.get("copies", []):
                if (
                    job.get("image_id") == iid or c.get("image_id") == iid
                ) and f"{job['id']}:{c.get('image_id')}:放大结果另存副本" not in copy_ids:
                    events.append(
                        (
                            c.get("created_at", ""),
                            "放大结果另存副本",
                            "已导出",
                            combined(job.get("source_path"), c.get("path")),
                        )
                    )
        for (raw,) in conn.execute(
            """SELECT payload FROM generated_reference_jobs WHERE
                json_extract(payload,'$.image_id')=? OR json_extract(payload,'$.saved_image_id')=?""",
            (iid, iid),
        ):
            job = json.loads(raw)
            events.append(
                (
                    job.get("created_at", ""),
                    "AI 编辑任务" if job.get("mode") == "edit" else "AI 生成任务",
                    job.get("state", ""),
                    combined(job.get("source_path"), job.get("prompt"), job.get("saved_path")),
                )
            )
            action = "另存编辑副本" if job.get("mode") == "edit" else "保存生成结果"
            if (
                job.get("saved_image_id")
                and f"{job['id']}:{job['saved_image_id']}:{action}" not in copy_ids
            ):
                events.append(
                    (
                        job.get("saved_at", "时间未记录"),
                        "另存编辑副本" if job.get("mode") == "edit" else "保存生成结果",
                        "已保存",
                        job.get("saved_path") or job.get("board_title") or "",
                    )
                )
        events.extend(
            tuple(r)
            for r in conn.execute(
                """SELECT created_at,'导出图片','已复制',destination
                                                      FROM media_exports WHERE image_id=?""",
                (iid,),
            )
        )
    return sorted(events, key=lambda e: e[0], reverse=True)


def merge_exact(store, keeper, copies, *, recycle=None):
    copies = list(dict.fromkeys(i for i in copies if i != keeper))
    ids = [keeper, *copies]
    if not copies:
        raise ValueError("至少选择两张图片")

    def consolidate(conn, stored):
        images = [
            conn.execute("SELECT * FROM images WHERE id=? AND is_missing=0", (i,)).fetchone()
            for i in ids
        ]
        if not all(images):
            raise ValueError("部分图片已移除或丢失")
        digests = {hash_file(r["file_path"], (r["file_size"], r["modified_time_ns"])) for r in images}
        digests.update(hash_file(path, (size, mtime)) for path, size, mtime in stored.values())
        if len(digests) != 1:
            raise ValueError("文件内容不同，无法合并")
        for r in images[1:]:
            old = r["id"]
            for table, fields in (
                ("image_tags", "tag_id,source,confirmed_by_user,created_at"),
                ("image_collections", "collection_id,created_at"),
                (
                    "temporary_project_images",
                    "project_id,sort_order,created_at,intent_label,intent_query",
                ),
                ("creative_node_images", "node_id,sort_order,created_at,intent_label,intent_query"),
            ):
                conn.execute(
                    f"INSERT OR IGNORE INTO {table}(image_id,{fields}) SELECT ?,{fields} FROM {table} WHERE image_id=?",
                    (keeper, old),
                )
            for table, key in [
                ("temporary_project_images", "project_id"),
                ("creative_node_images", "node_id"),
            ]:
                for node, label, query in conn.execute(
                    f"SELECT {key},intent_label,intent_query FROM {table} WHERE image_id=?", (old,)
                ).fetchall():
                    current = conn.execute(
                        f"SELECT intent_label,intent_query FROM {table} WHERE image_id=? AND {key}=?",
                        (keeper, node),
                    ).fetchone()
                    conn.execute(
                        f"UPDATE {table} SET intent_label=?,intent_query=? WHERE image_id=? AND {key}=?",
                        (combined(current[0], label), combined(current[1], query), keeper, node),
                    )
            for node, note in conn.execute(
                "SELECT node_id,note FROM creative_reference_notes WHERE image_id=?", (old,)
            ).fetchall():
                previous = conn.execute(
                    "SELECT note FROM creative_reference_notes WHERE node_id=? AND image_id=?",
                    (node, keeper),
                ).fetchone()
                conn.execute(
                    "INSERT OR REPLACE INTO creative_reference_notes VALUES(?,?,?)",
                    (node, keeper, combined(previous[0] if previous else "", note)),
                )
            for node, status, purpose in conn.execute(
                "SELECT node_id,status,purpose FROM creative_reference_decisions WHERE image_id=?",
                (old,),
            ).fetchall():
                previous = conn.execute(
                    "SELECT status,purpose FROM creative_reference_decisions WHERE node_id=? AND image_id=?",
                    (node, keeper),
                ).fetchone()
                grades = ["unused", "candidate", "primary"]
                grade = max([status, previous[0]] if previous else [status], key=grades.index)
                conn.execute(
                    "INSERT OR REPLACE INTO creative_reference_decisions VALUES(?,?,?,?)",
                    (node, keeper, grade, combined(previous[1] if previous else "", purpose)),
                )
            conn.execute(
                "INSERT OR IGNORE INTO temporary_favorites SELECT ? FROM temporary_favorites WHERE image_id=?",
                (keeper, old),
            )
        for table in (
            "creative_board_layouts",
            "creative_node_board_layouts",
            "temporary_project_board_layouts",
        ):
            for rid, raw in conn.execute(f"SELECT rowid,payload_json FROM {table}").fetchall():
                layout = json.loads(raw)
                items = layout.get("items", {})
                changed = False
                for old in copies:
                    if str(old) in items:
                        items.setdefault(str(keeper), items.pop(str(old)))
                        changed = True
                for section in layout.get("sections", []):
                    numbers = section.get("image_ids", [])
                    if any(i in copies for i in numbers):
                        section["image_ids"] = list(
                            dict.fromkeys(keeper if i in copies else i for i in numbers)
                        )
                        changed = True
                if changed:
                    conn.execute(
                        f"UPDATE {table} SET payload_json=?,updated_at=? WHERE rowid=?",
                        (json.dumps(layout, ensure_ascii=False), utc_now_iso(), rid),
                    )
        conn.execute(
            "UPDATE images SET note=?,is_favorite=? WHERE id=?",
            (combined(*(r["note"] for r in images)), max(r["is_favorite"] for r in images), keeper),
        )

    batch = "merge-" + uuid4().hex
    if recycle is not None:
        images = store.images_by_ids(copies)
        if len(images) != len(copies):
            raise ValueError("部分图片已移除")
        result = recycle.move(images, move_source=True, batch_id=batch, prepare_merge=consolidate)
        if result.errors:
            raise OSError("图库已合并，部分源文件仍待处理：" + "，".join(result.errors))
        return result.image_ids
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        consolidate(conn, {})
        return store._trash_images(conn, copies, batch)


def record_exports(store, exports):
    now = utc_now_iso()
    with store.connect() as conn:
        conn.executemany(
            "INSERT INTO media_exports(image_id,destination,created_at) VALUES(?,?,?)",
            ((image_id, str(path), now) for image_id, path in exports),
        )

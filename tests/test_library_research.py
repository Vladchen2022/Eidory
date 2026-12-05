from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
from eidory.core.scanner import ImageScanner
from eidory.core.thumbnailer import Thumbnailer
from eidory.core.metadata_store import MetadataStore
from eidory.core import visual_research as visual
from eidory.core import library_records as records
from eidory.core import file_identity
from eidory.core.scene_verification import verdict, location_tags
from eidory.core.exporter import export_images_to_directory
from eidory.core.media_manifest import import_manifest


@pytest.fixture
def lib(tmp_path):
    s = MetadataStore(tmp_path / "data/library.sqlite3")
    s.initialize()
    scanner = ImageScanner(s, Thumbnailer(tmp_path / "thumb"))

    def add(name, pic):
        path = tmp_path / "media" / name
        path.parent.mkdir(exist_ok=True)
        pic.save(path)
        return s.get_image(scanner.import_files([str(path)]).image_ids[0])

    return s, scanner, add


def pattern():
    rng = np.random.default_rng(4107)
    canvas = Image.new("RGB", (500, 320), "#395265")
    draw = ImageDraw.Draw(canvas)
    for _ in range(160):
        x, y = rng.integers([0, 0], [480, 305])
        w, h = rng.integers([4, 4], [50, 40])
        draw.ellipse((x, y, x + w, y + h), fill=tuple(map(int, rng.integers(30, 255, 3))))
    return canvas


def test_identity_matches_renamed_and_refuses_same_name(lib, tmp_path):
    store, scanner, add = lib
    a = add("a.png", pattern())
    b = add("b.png", Image.new("RGB", (80, 60), "red"))
    store.add_tags_to_images([a.id], ["原关联"])
    old = Path(a.file_path).parent
    new = tmp_path / "relocated"
    new.mkdir()
    Path(a.file_path).rename(new / "renamed.png")
    Path(b.file_path).unlink()
    Image.new("RGB", (80, 60), "tan").save(new / "b.png")
    scanner.scan_folder(str(old))
    result = store.remap_path_prefix(str(old), str(new))
    assert (result["relinked"], result["conflicts"]) == (1, 1)
    assert store.get_image(a.id).file_path == str(new / "renamed.png")
    assert store.get_image(b.id).file_path == b.file_path and store.get_image(b.id).is_missing
    assert store.get_image_tags(a.id) == ["原关联"]


def test_ambiguous_and_legacy_identity(lib, tmp_path):
    store, scanner, add = lib
    a = add("old.png", pattern())
    old = Path(a.file_path).parent
    new = tmp_path / "elsewhere"
    new.mkdir()
    Path(a.file_path).rename(new / "new.png")
    shutil.copy2(new / "new.png", new / "also.png")
    scanner.scan_folder(str(old))
    assert store.remap_path_prefix(str(old), str(new))["relinked"] == 0
    with store.connect() as c:
        c.execute("DELETE FROM media_fingerprints")
    (new / "new.png").rename(new / "old.png")
    assert store.remap_path_prefix(str(old), str(new))["relinked"] == 0


def test_relative_remap_avoids_directory_walk(lib, tmp_path, monkeypatch):
    store, _, add = lib
    image = add("a.png", pattern())
    old = Path(image.file_path).parent
    new = tmp_path / "moved"
    old.rename(new)

    def unexpected_walk(*args):
        pytest.fail("The original relative path already identifies this file")

    monkeypatch.setattr(file_identity, "_paths_by_size", unexpected_walk)
    assert store.remap_path_prefix(str(old), str(new))["relinked"] == 1
    assert store.get_image(image.id).file_path == str(new / "a.png")


def test_relative_remap_rejects_symlink_outside_target(lib, tmp_path):
    store, scanner, _ = lib
    old = tmp_path / "old"
    nested = old / "nested"
    nested.mkdir(parents=True)
    pattern().save(nested / "a.png")
    image_id, = scanner.scan_folder(str(old)).image_ids
    outside = tmp_path / "outside"
    nested.rename(outside)
    new = tmp_path / "new"
    new.mkdir()
    (new / "nested").symlink_to(outside, target_is_directory=True)
    assert store.remap_path_prefix(str(old), str(new))["relinked"] == 0
    assert store.get_image(image_id).file_path == str(nested / "a.png")


def test_hash_rejects_read_during_same_size_edit(tmp_path, monkeypatch):
    path = tmp_path / "file.jpg"
    path.write_bytes(b"before")
    start = path.stat()
    file_digest = hashlib.file_digest

    def edit_during_read(stream, digest):
        result = file_digest(stream, digest)
        path.write_bytes(b"edited")
        os.utime(path, ns=(start.st_atime_ns, start.st_mtime_ns))
        return result

    monkeypatch.setattr(hashlib, "file_digest", edit_during_read)
    with pytest.raises(ValueError, match="读取时文件发生变化"):
        file_identity.hash_file(path)


def test_import_manifest_rejects_non_object(lib, tmp_path):
    store, scanner, _ = lib
    manifest = tmp_path / "bad.eidory.json"
    manifest.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="不支持的图片清单"):
        import_manifest(store, scanner, manifest)


def test_collection_cycle_does_not_hang_scoped_queries(lib):
    store, _, add = lib
    image_id = add("a.png", pattern()).id
    parent = store.create_collection("parent")
    child = store.create_collection("child", parent_id=parent)
    store.assign_images_to_collection([image_id], child)
    with store.connect() as conn:
        # Simulate a malformed older database without changing the normal API.
        conn.execute("UPDATE collections SET parent_id=? WHERE id=?", (child, parent))
    assert set(store.collection_descendant_ids(parent)) == {parent, child}
    assert [image.id for image in store.list_images(collection_id=parent)] == [image_id]
    assert [row["id"] for row in store.collection_file_records(parent)] == [image_id]


def test_visible_count_relation_and_location(lib):
    store, _, add = lib
    im = add("日本.png", pattern())

    def check(n, relation=True, query="三个人在船上"):
        return verdict(
            query,
            json.dumps(
                dict(
                    verdict="yes",
                    people_in_relation=n,
                    all_relations_visible=relation,
                    evidence="画面核对",
                )
            ),
        )[0]

    assert [check(3), check(4), check(None), check(3, False)] == ["yes", "no", "unknown", "unknown"]
    assert check(4, query="至少三个人在船上") == "yes"
    assert check(2, query="至少三个人在船上") == "no"
    assert check(2, query="船上至多3人") == "yes"
    assert check(4, query="船上至多3人") == "no"
    assert verdict("船", "{}")[0] == "unknown"
    assert not location_tags(store, im.id, "日本")
    store.add_tags_to_images([im.id], ["日本"])
    assert location_tags(store, im.id, "日本")


def test_registered_source_matches_and_wrong_scene(lib):
    store, _, add = lib
    original = pattern()
    source = add("source.png", original)
    edited = original.crop((80, 20, 420, 280)).resize((510, 390))
    ImageDraw.Draw(edited).rectangle((190, 190, 240, 210), fill="white")
    framed = Image.new("RGB", (510, 450))
    framed.paste(edited, (0, 30))
    duplicate = add("unknown-name.png", framed)
    other = add("unrelated.png", Image.new("RGB", (200, 120), "blue"))
    scores = visual.source_matches(
        store, source, {im.id: im for im in [duplicate, other]}, lambda: False
    )
    assert scores[duplicate.id] > 0.94 and other.id not in scores


def test_roi_search_cross_background(lib):
    store, _, add = lib

    def specimen(bg, placement, fore):
        im = Image.new("RGB", (200, 200), bg)
        x, y = placement
        ImageDraw.Draw(im).polygon([(x + 8, y + 92), (x + 50, y + 6), (x + 92, y + 92)], fill=fore)
        return im

    a = add("top.png", specimen("white", (0, 0), "black"))
    b = add("bottom.png", specimen("lightgray", (100, 100), "#333"))
    c = add("plain.png", Image.new("RGB", (200, 200), "gray"))
    ranks, _ = visual.local_scores(store, a, [b, c], rect=(0, 0, 0.5, 0.5))
    assert ranks[0][1].id == b.id and ranks[0][0] > 0.85 and ranks[1][0] < 0.68


def test_find_left_detail_dark_right_sparse(lib):
    store, _, add = lib
    image = Image.new("RGB", (300, 180), "#111")
    draw = ImageDraw.Draw(image)
    for x in range(0, 95, 6):
        draw.line((x, 0, x, 180), fill="white", width=2)
    a = add("left.png", image)
    b = add("right.png", image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    match = [
        im.id
        for im, blob, err in visual.feature_rows(store, [a, b], "composition-1", visual.composition)
        if visual.composition_match(blob, "左", "右", "dark")
    ]
    assert match == [a.id]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Vision")
def test_real_ocr_and_edited_file(lib):
    store, scanner, add = lib
    pic = Image.new("RGB", (750, 170), "white")
    font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 78)
    ImageDraw.Draw(pic).text((35, 15), "8月20日", fill="black", font=font)
    a = add("unnamed.png", pic)
    with visual.text_reader() as read:
        _, blob, err = next(visual.feature_rows(store, [a], "vision-ocr-1", read))
        assert not err and "8月20日" in visual.normalized_text(blob.decode())
    Image.new("RGB", pic.size, "white").save(a.file_path)
    scanner.import_files([a.file_path])
    with visual.text_reader() as read:
        out = list(visual.feature_rows(store, [store.get_image(a.id)], "vision-ocr-1", read))
        assert out[0][1] == b""


def test_merge_preserves_links_notes_and_rollback(lib):
    s, _, add = lib
    a = add("a.png", pattern())
    b = add("b.png", pattern())
    c = add("c.png", Image.new("RGB", (50, 50), "red"))
    s.add_tags_to_images([a.id], ["甲"])
    s.add_tags_to_images([b.id], ["乙"])
    s.update_note(a.id, "笔记甲")
    s.update_note(b.id, "笔记乙")
    p = s.create_creative_project(title="电影")
    n = s.creative_root_node_id(p)
    s.add_images_to_creative_node(n, [b.id], intent_label="船体")
    s.create_temporary_project("海岸", [b.id])
    col = s.ensure_collection_path(["船"])
    s.assign_images_to_collection([b.id], col)
    with s.connect() as conn:
        conn.execute("INSERT INTO creative_reference_decisions VALUES(?,?,'primary','构图')", (n, b.id))
        conn.execute("INSERT INTO creative_reference_notes VALUES(?,?,'镜头二')", (n, b.id))
    s.save_creative_board_layout(
        p, json.dumps({"items": {str(b.id): {"x": 6}}, "sections": [{"image_ids": [b.id]}]})
    )
    with pytest.raises(ValueError):
        records.merge_exact(s, a.id, [b.id, c.id])
    assert s.get_image(b.id) and s.count_trash() == 0
    assert records.merge_exact(s, a.id, [b.id]) == [b.id]
    assert set(s.get_image_tags(a.id)) == {"甲", "乙"} and s.get_image(a.id).note == "笔记甲\n\n笔记乙"
    assert a.id in s.image_ids_for_collection(col)
    assert any(
        row[2] == "主参考" and "构图" in row[3] and "镜头二" in row[3]
        for row in records.project_usage(s, a.id)
    )
    assert any(row[0] == "海岸" for row in records.project_usage(s, a.id))
    assert json.loads(s.get_creative_board_layout(p))["sections"][0]["image_ids"] == [a.id]
    assert s.trash_record(b.id) and Path(b.file_path).is_file()


def test_export_renamed_reimport_history_and_hash_refusal(lib, tmp_path):
    store, _, add = lib
    im = add("船.png", pattern())
    store.add_tags_to_images([im.id], ["创作可能有用"])
    store.update_note(im.id, "看船尾")
    col = store.ensure_collection_path(["器物", "木船"])
    store.assign_images_to_collection([im.id], col)
    dest = tmp_path / "export"
    assert export_images_to_directory([im], dest, store=store, metadata=True).copied == 1
    assert any("导出图片" in r for r in records.history(store, im.id))
    (dest / im.file_name).rename(dest / "new.png")
    other = MetadataStore(tmp_path / "other.sqlite3")
    other.initialize()
    sc = ImageScanner(other, Thumbnailer(tmp_path / "thumb2"))
    manifest = next(dest.glob("*.eidory.json"))
    assert import_manifest(other, sc, manifest) == (1, 0)
    imported = other.get_image_by_path(dest / "new.png")
    assert imported.note == "看船尾" and other.get_image_tags(imported.id) == ["创作可能有用"]
    assert [c.name for c in other.collection_chains_for_image(imported.id)[0]] == ["器物", "木船"]
    assert import_manifest(other, sc, manifest) == (1, 0)
    Image.new("RGB", (100, 100), "white").save(dest / "new.png")
    assert import_manifest(other, sc, manifest) == (0, 1)


def test_rescan_refuses_same_name_same_size_wrong_pixels(lib):
    store, scanner, add = lib
    im = add("same.jpg", Image.new("RGB", (80, 60), "red"))
    path = Path(im.file_path)
    path.unlink()
    scanner.scan_folder(str(path.parent))
    Image.new("RGB", (80, 60), "blue").save(path)
    assert path.stat().st_size == im.file_size
    result = scanner.scan_folder(str(path.parent))
    assert result.identity_conflicts == 1 and store.get_image(im.id).is_missing


def test_physically_recycle_identical_copy_and_restore(lib, tmp_path):
    from eidory.core.recycle_bin import RecycleBin

    store, _, add = lib
    a = add("first.png", pattern())
    b = add("second.png", pattern())
    recycle = RecycleBin(store, tmp_path / "data", tmp_path / "thumb")
    original = Path(a.file_path).read_bytes()
    assert records.merge_exact(store, a.id, [b.id], recycle=recycle) == [b.id]
    assert not Path(b.file_path).exists() and Path(a.file_path).read_bytes() == original
    assert recycle.restore([b.id]).image_ids == [b.id]
    assert Path(b.file_path).read_bytes() == original
    assert store.get_image(b.id)


def test_shape_search_through_normal_similarity_service(lib):
    from types import SimpleNamespace
    from eidory.core.search_service import SearchService

    store, _, add = lib
    base = pattern()
    source = add("原.png", base)
    crop = add("改名.png", base.crop((120, 15, 430, 300)))
    add("错误.png", Image.new("RGB", (400, 250), "white"))
    provider = SimpleNamespace(model_name="unindexed", model_revision="1", dim=8)
    service = SearchService(store=store, embedding_provider=provider, vector_index=None)
    out = service.similar_image_search(source.id, limit=10)
    assert [im.id for im in out.images] == [crop.id] and out.images[0].score > 0.93
    assert service.similar_image_search(source.id, allowed_image_ids={source.id}).images == []


def test_interactive_source_search_caps_new_descriptors_and_keeps_cached_matches(lib, monkeypatch):
    from dataclasses import replace

    store, _, add = lib
    source = add("source.png", pattern())
    crop = add("matching-crop.png", pattern().crop((55, 35, 435, 285)))
    # Simulate a wide scope without generating hundreds of new media files.
    candidates = {i: replace(source, id=i) for i in range(100, 410)}
    candidates[crop.id] = crop
    saved_crop_feature = visual.window_features(crop)
    candidate_order = list(candidates)
    computed = []

    def cached_and_computed(_store, items, _kind, compute, _stopped, *, compute_ids):
        for item in items:
            if item.id == crop.id:
                yield item, saved_crop_feature, ""
            elif item.id in compute_ids:
                computed.append(item.id)
                yield item, saved_crop_feature, ""

    monkeypatch.setattr(visual, "feature_rows", cached_and_computed)
    matches = visual.source_matches(store, source, candidates, lambda: False, candidate_order[-50:-1])
    assert crop.id in matches
    assert len(computed) == 160
    assert candidate_order[-2] in computed


def test_research_search_widgets_and_failure_groups(app, window, library):
    from unittest.mock import patch
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtTest import QTest
    from eidory.ui.research_tools import ResearchSearch

    _, store, images = library
    window.grid_view.set_images(images[:2])
    dialog = ResearchSearch(window, "verify")
    dialog.text.setText("三个人在船上")
    dialog.show()
    with patch(
        "eidory.ui.research_tools.verify_scene",
        side_effect=[("yes", "三个人在船上"), ("no", "船上四人")],
    ):
        QTest.mouseClick(dialog.go, Qt.MouseButton.LeftButton)
        dialog.poll()
    assert [len(g.images()) for g in dialog.grids] == [1, 0, 1]
    with patch("eidory.ui.research_tools.verify_scene", side_effect=TimeoutError("offline")):
        QTest.mouseClick(dialog.go, Qt.MouseButton.LeftButton)
        dialog.poll()
    assert [len(g.images()) for g in dialog.grids] == [0, 1, 0]
    assert "1 / 2" in dialog.status.text() and "后续图片未核实" in dialog.status.text()
    dialog.close()
    roi = ResearchSearch(window, "shape", images[0])
    roi.show()
    QTest.mousePress(roi.crop, Qt.MouseButton.LeftButton, pos=QPoint(4, 5))
    QTest.mouseRelease(roi.crop, Qt.MouseButton.LeftButton, pos=QPoint(50, 55))
    assert roi.crop.rect_fraction and roi.crop.rect_fraction[2] > 0.3
    roi.close()


def test_file_operation_keeps_gui_responsive_and_propagates_errors(app, window, monkeypatch):
    from threading import Event
    from PySide6.QtCore import QTimer
    from eidory.ui.research_tools import run_file_operation

    monkeypatch.setattr(window, "_start_background_task", type(window)._start_background_task.__get__(window))
    ready = Event()
    QTimer.singleShot(10, ready.set)
    assert run_file_operation(window, window, "等待文件", lambda: ready.wait(2))

    def fail():
        raise ValueError("文件已变化")

    with pytest.raises(ValueError, match="文件已变化"):
        run_file_operation(window, window, "核对文件", fail)


def test_history_matches_real_replacement_copy_and_restore(upscale, tmp_path):
    from test_image_upscale import restore_recycled

    repo, replacements, im, job = upscale
    from eidory.core.upscale_workflow import UpscaleWorkflow

    replacements.replace(repo.get(job["id"]))
    copy = UpscaleWorkflow(repo.store, repo.paths).export_copy(job["id"], tmp_path / "copy.png")
    restore_recycled(replacements, im.id)
    original_history = records.history(repo.store, im.id)
    assert sum(r[1] == "放大结果另存副本" for r in original_history) == 1
    assert any(r[1] == "AI 放大替换" for r in original_history)
    assert any(r[1] == "从回收站换回" for r in original_history)
    with repo.store.connect() as conn:
        conn.execute("DELETE FROM image_upscale_jobs WHERE id=?", (job["id"],))
    assert any(
        str(tmp_path / "copy.png") in r[3] and im.file_path in r[3]
        for r in records.history(repo.store, copy.id)
    )


from test_filter_workflow import app, library, window
from test_image_upscale import upscale

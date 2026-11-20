"""Library searches and review dialogs; long-running reads use the window's worker pool."""

from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from queue import Queue, Empty
from threading import Event

from PySide6.QtCore import QEventLoop, QRect, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRubberBand,
    QTabWidget,
    QVBoxLayout,
)

from eidory.core import library_records, media_manifest, visual_research as visual
from eidory.core.media_types import is_supported_image
from eidory.core.scene_verification import verify_scene, location_tags
from eidory.ui.justified_image_grid import JustifiedImageGridView


class CropArea(QLabel):
    def __init__(self, image):
        super().__init__()
        rgb = visual.pixels(image, 620, original=True).copy()
        h, w = rgb.shape[:2]
        self.setPixmap(
            QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy())
        )
        self.setFixedSize(w, h)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self.origin = None
        self.rect_fraction = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.origin = event.position().toPoint()
            self.rect_fraction = None
            self.band.setGeometry(QRect(self.origin, self.origin))
            self.band.show()

    def mouseMoveEvent(self, event):
        if self.origin is not None:
            self.band.setGeometry(
                QRect(self.origin, event.position().toPoint()).normalized().intersected(self.rect())
            )

    def mouseReleaseEvent(self, event):
        if self.origin is not None:
            self.mouseMoveEvent(event)
            r = self.band.geometry()
            if min(r.width(), r.height()) >= 5:
                self.rect_fraction = (
                    r.x() / self.width(),
                    r.y() / self.height(),
                    (r.right() + 1) / self.width(),
                    (r.bottom() + 1) / self.height(),
                )
            self.origin = None


def choice(labels):
    box = QComboBox()
    for label, value in labels:
        box.addItem(label, value)
    return box


class ResearchSearch(QDialog):
    TITLES = dict(
        verify="逐张核实画面", ocr="搜索图片内文字", composition="搜索构图", shape="框选相似造型"
    )

    def __init__(self, window, mode, reference=None):
        super().__init__(window)
        self.window, self.mode, self.reference = window, mode, reference
        self.setWindowTitle(self.TITLES[mode])
        self.resize(900, 680)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        current = window.grid_view.images()
        self.visible_images = list(current)
        self.scope = choice(
            [(f"当前图片墙已加载的 {len(current)} 张", "current"), ("全部图库", "library")]
        )
        self.scope.setCurrentIndex(0 if mode == "verify" and current else 1)
        form.addRow("查找范围", self.scope)
        self.text = QLineEdit()
        self.place = QLineEdit()
        if mode == "verify":
            plan = window.filter_workflow.plan()
            values = [str(f.value) for f in plan.positive_filters if f.kind == "semantic"]
            self.text.setText("，".join(values))
            self.text.setPlaceholderText("例如：恰好三个人在船上")
            form.addRow("逐张核实的条件", self.text)
            self.place.setPlaceholderText("可选，例如 日本；须有同名标签或图库文件夹")
            form.addRow("已归类地点", self.place)
            self.provider = window._make_ai_vision_provider()
            form.addRow(QLabel(f"逐张把候选图片交给已配置的视觉服务：{self.provider.service_name}。"))
        elif mode == "ocr":
            self.text.setPlaceholderText("例如：8月20日")
            form.addRow("画面中的文字", self.text)
        elif mode == "composition":
            bands = [("不限", ""), ("左侧", "左"), ("中间", "中"), ("右侧", "右")]
            self.focus, self.sparse = choice(bands), choice(bands)
            self.center = choice(bands)
            self.balance = choice(
                [("不限", ""), ("左右较对称", "symmetric"), ("左右差异明显", "asymmetric")]
            )
            self.tone = choice([("不限", ""), ("暗部占一半以上", "dark"), ("亮部占一半以上", "light")])
            for label, box in [
                ("细节集中在", self.focus),
                ("细节少的位置", self.sparse),
                ("明暗", self.tone),
                ("视觉重心", self.center),
                ("左右布局", self.balance),
            ]:
                form.addRow(label, box)
        else:
            self.crop = CropArea(reference)
            form.addRow("拖出要查找的矩形", self.crop)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.go = QPushButton("开始核实" if mode == "verify" else "搜索")
        self.stop = QPushButton("停止")
        self.stop.setEnabled(False)
        self.status = QLabel()
        controls.addWidget(self.go)
        controls.addWidget(self.stop)
        controls.addWidget(self.status, 1)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.grids = []
        self.sets = []
        self.reasons = {}
        for label in (
            ("模型核实符合", "待确认", "不符合") if mode == "verify" else ("搜索结果", "无法判断")
        ):
            grid = JustifiedImageGridView(140, allow_file_operations=False)
            grid.imageDoubleClicked.connect(
                lambda i, g=grid: window._open_image_preview(i, images=g.images())
            )
            grid.imagePreviewRequested.connect(
                lambda i, g=grid: window._open_image_preview(i, images=g.images())
            )
            self.tabs.addTab(grid, label)
            self.grids.append(grid)
            self.sets.append([])
        self.queue = Queue()
        self.cancelled = Event()
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.poll)
        self.go.clicked.connect(self.start)
        self.text.returnPressed.connect(self.start)
        self.stop.clicked.connect(self.cancelled.set)
        self.finished.connect(lambda _: self.cancelled.set())

    def start(self):
        if not self.go.isEnabled():
            return
        mode = self.mode
        query, place = self.text.text().strip(), self.place.text().strip()
        rect = self.crop.rect_fraction if mode == "shape" else None
        comp = (
            (
                self.focus.currentData(),
                self.sparse.currentData(),
                self.tone.currentData(),
                self.center.currentData(),
                self.balance.currentData(),
            )
            if mode == "composition"
            else ()
        )
        if mode in ("verify", "ocr") and not query and not (mode == "verify" and place):
            self.status.setText("请输入要查找的条件")
            return
        if mode == "composition" and (not any(comp) or (comp[0] and comp[0] == comp[1])):
            self.status.setText("请选择可同时成立的构图条件")
            return
        if mode == "shape" and not rect:
            self.status.setText("请先在图片上拖出矩形")
            return
        self.cancelled.clear()
        self.go.setEnabled(False)
        self.stop.setEnabled(True)
        self.status.setText("正在读取图库…")
        self.reasons = {}
        for grid, items in zip(self.grids, self.sets):
            items.clear()
            grid.set_images([])
        local_scope = self.scope.currentData() == "current"
        scope = self.visible_images if local_scope else None
        store = self.window.store
        self.timer.start()

        def run():
            total = done = 0
            try:
                images = [
                    im
                    for im in (
                        scope
                        if scope is not None
                        else store.list_images(limit=None, include_missing=False)
                    )
                    if not im.is_missing
                    and is_supported_image(im.file_path)
                    and (not self.reference or im.id != self.reference.id)
                ]
                total = len(images)
                self.queue.put(("progress", 0, total))
                if mode == "shape":

                    def progress(n):
                        nonlocal done
                        done = n
                        if n % 25 == 0:
                            self.queue.put(("progress", n, total))

                    ranks, unknown = visual.local_scores(
                        store,
                        self.reference,
                        images,
                        rect=rect,
                        stopped=self.cancelled.is_set,
                        progress=progress,
                        unreadable=lambda im, err: self.queue.put(("item", 1, im, err)),
                    )
                    for score, im in ranks:
                        if score >= 0.68:
                            self.queue.put(("item", 0, im, f"造型相似度 {score:.2f}"))
                    if unknown:
                        self.queue.put(("notice", f"{unknown} 张无法读取"))
                elif mode == "verify":
                    for im in images:
                        if self.cancelled.is_set():
                            break
                        if place and not location_tags(store, im.id, place):
                            state, why = "unknown", f"缺少「{place}」的地点资料"
                        elif not query:
                            state, why = "yes", f"已有「{place}」的标签或文件夹"
                        else:
                            try:
                                state, why = verify_scene(
                                    self.provider, im.file_path, query, self.cancelled
                                )
                            except Exception as exc:
                                if self.cancelled.is_set():
                                    break
                                self.queue.put(("item", 1, im, f"核实失败：{exc}"))
                                done += 1
                                raise RuntimeError("视觉服务无法给出判断，后续图片未核实") from exc
                        self.queue.put(("item", {"yes": 0, "unknown": 1, "no": 2}[state], im, why))
                        done += 1
                        self.queue.put(("progress", done, total))
                else:
                    with (
                        visual.text_reader(self.cancelled.is_set)
                        if mode == "ocr"
                        else nullcontext(visual.composition)
                    ) as compute:
                        kind = "vision-ocr-1" if mode == "ocr" else "composition-2"
                        for im, blob, error in visual.feature_rows(
                            store, images, kind, compute, self.cancelled.is_set
                        ):
                            if blob is None:
                                self.queue.put(("item", 1, im, error))
                            elif mode == "ocr" and visual.normalized_text(
                                query
                            ) in visual.normalized_text(blob.decode()):
                                self.queue.put(("item", 0, im, blob.decode()[:120]))
                            elif mode == "composition" and visual.composition_match(blob, *comp):
                                self.queue.put(("item", 0, im, ""))
                            done += 1
                            if done % 20 == 0:
                                self.queue.put(("progress", done, total))
            except Exception as exc:
                self.queue.put(("notice", str(exc)))
            finally:
                self.queue.put(("done", done, total))

        self.notice = ""
        if self.window._start_background_task(run, name="search-research") is False:
            self.queue.put(("notice", "图库维护中，请稍后重试"))
            self.queue.put(("done", 0, 0))

    def poll(self):
        dirty = set()
        while True:
            try:
                kind, *args = self.queue.get_nowait()
            except Empty:
                break
            if kind == "item":
                tab, im, why = args
                self.sets[tab].append(im)
                if why:
                    self.reasons[im.id] = [why]
                dirty.add(tab)
            elif kind == "notice":
                self.notice = args[0]
            elif kind == "progress":
                self.status.setText(f"已检查 {args[0]} / {args[1]} 张")
            elif kind == "done":
                self.timer.stop()
                self.go.setEnabled(True)
                self.stop.setEnabled(False)
                self.status.setText(
                    f"已检查 {args[0]} / {args[1]} 张，找到 {len(self.sets[0])} 张。" + self.notice
                )
        for i in dirty:
            self.grids[i].set_images(self.sets[i], badges_by_image_id=self.reasons)
        for i, items in enumerate(self.sets):
            self.tabs.setTabText(i, self.tabs.tabText(i).split(" · ")[0] + f" · {len(items)}")


def open_search(window, mode, image=None):
    try:
        dialog = ResearchSearch(window, mode, image)
        dialog.exec()
        dialog.deleteLater()
    except (ValueError, OSError, RuntimeError) as exc:
        QMessageBox.warning(window, "搜索无法开始", str(exc))


def show_records(window, image, kind):
    if kind == "history":
        rows = library_records.history(window.store, image.id)
        title = "图片处理记录"
        empty = "没有可追溯的处理记录。"
    else:
        rows = library_records.project_usage(window.store, image.id)
        title = "图片项目用途"
        empty = "这张图片还没有关联项目。"
    from PySide6.QtWidgets import QPlainTextEdit

    d = QDialog(window)
    d.setWindowTitle(title + " · " + image.file_name)
    d.resize(720, 420)
    layout = QVBoxLayout(d)
    display = QPlainTextEdit()
    display.setReadOnly(True)
    display.setPlainText("\n\n".join(" · ".join(str(v) for v in row if v) for row in rows) or empty)
    layout.addWidget(display)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(d.reject)
    layout.addWidget(buttons)
    d.exec()


def run_file_operation(window, parent, label, operation):
    result = Future()

    def run():
        try:
            result.set_result(operation())
        except Exception as exc:
            result.set_exception(exc)

    if window._start_background_task(run, name="library-file-operation") is False:
        raise RuntimeError("图库维护中，请稍后重试")
    if not result.done():
        progress = QProgressDialog(label, "", 0, 0, parent)
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        progress.setMinimumDuration(0)
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: loop.quit() if result.done() else None)
        timer.start(80)
        progress.show()
        loop.exec()
        timer.stop()
        progress.close()
        progress.deleteLater()
    return result.result()


def merge_selection(window, images):
    labels = [f"{im.file_path}  [#{im.id}]" for im in images]
    label, ok = QInputDialog.getItem(
        window, "合并完全相同的文件", "保留哪一张的图库记录？", labels, 0, False
    )
    if not ok:
        return
    keep = images[labels.index(label)]
    if (
        QMessageBox.question(
            window,
            "合并重复图",
            f"把其他 {len(images) - 1} 条图库记录合并到「{keep.file_name}」？多余的源文件将一起移入 Eidory 回收站，可从回收站恢复。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        != QMessageBox.StandardButton.Yes
    ):
        return
    try:
        window._flush_board_layout_writes()
        moved = run_file_operation(
            window, window, "正在核对文件并合并图库记录…",
            lambda: library_records.merge_exact(
                window.store, keep.id, [im.id for im in images], recycle=window.recycle_bin
            ),
        )
        window._remove_images_from_duplicate_result_state(set(moved))
        window.vector_index.invalidate()
        window._refresh_after_scan_database_change()
        window._refresh_tags()
        window._refresh_removal_undo_action()
        window.statusBar().showMessage(f"已合并 {len(moved)} 张副本")
    except (ValueError, OSError, RuntimeError) as exc:
        QMessageBox.warning(window, "请检查合并结果", str(exc))


def load_manifest(window):
    name, _ = QFileDialog.getOpenFileName(
        window, "选择与图片放在一起的资料清单", "", "Eidory 图片清单 (*.eidory.json)"
    )
    if not name:
        return
    try:
        imported, skipped = run_file_operation(
            window, window, "正在核对图片并导入资料…",
            lambda: media_manifest.import_manifest(window.store, window.scanner, Path(name)),
        )
        window._refresh_after_scan_database_change()
        window._refresh_tags()
        window._refresh_removal_undo_action()
        QMessageBox.information(
            window, "导入图片清单", f"已导入 {imported} 张。{skipped} 条缺少唯一的内容匹配。"
        )
    except Exception as exc:
        QMessageBox.warning(window, "图片清单导入失败", str(exc))

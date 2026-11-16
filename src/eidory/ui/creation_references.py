"""Reference cards and a rectangle picker for image generation."""
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from eidory.core.preview_ai import MAX_CREATION_REFERENCES, reference_crop


def reference_preview(path, max_edge):
    if not path or not Path(path).is_file():
        return QImage()
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > max_edge:
        reader.setScaledSize(size.scaled(QSize(max_edge, max_edge), Qt.AspectRatioMode.KeepAspectRatio))
    return reader.read()


class ReferenceCropCanvas(QWidget):
    def __init__(self, image, crop):
        super().__init__()
        self.image, self.crop, self.anchor = image, crop, None
        self.setMinimumSize(300, 220)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName('在参考图上拖动，框选要借用的区域')

    def image_rect(self):
        size = self.image.size().scaled(self.size() - QSize(16, 16), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2,
                      size.width(), size.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#222222'))
        rect = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self.image)
        if self.crop:
            x0, y0, x1, y1 = self.crop
            box = QRectF(rect.x() + x0 * rect.width(), rect.y() + y0 * rect.height(),
                         (x1 - x0) * rect.width(), (y1 - y0) * rect.height())
            painter.setPen(QPen(QColor('#63b8ff'), 2))
            painter.drawRect(box)

    def point(self, position):
        rect = self.image_rect()
        return QPointF(max(0, min(1, (position.x() - rect.x()) / rect.width())),
                       max(0, min(1, (position.y() - rect.y()) / rect.height())))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.image_rect().contains(event.position()):
            self.anchor = self.point(event.position())

    def mouseMoveEvent(self, event):
        if self.anchor is not None:
            current = self.point(event.position())
            box = QRectF(self.anchor, current).normalized()
            if box.width() * self.image.width() >= 2 and box.height() * self.image.height() >= 2:
                self.crop = (box.left(), box.top(), box.right(), box.bottom())
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.mouseMoveEvent(event)
            self.anchor = None


class CreationReferences(QWidget):
    changed = Signal()

    def __init__(self, store, references, *, allow_library=False):
        super().__init__()
        self.store = store
        self.cards = []
        self.heading = QLabel()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        header.addWidget(self.heading)
        header.addStretch()
        self.add_from_library = None
        if allow_library:
            self.add_from_library = QPushButton('从图库添加…')
            self.add_from_library.setAutoDefault(False)
            header.addWidget(self.add_from_library)
        outer.addLayout(header)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumHeight(150)
        self.contents = QWidget()
        self.rows = QVBoxLayout(self.contents)
        self.rows.setContentsMargins(4, 4, 4, 4)
        self.rows.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(self.contents)
        outer.addWidget(self.scroll)
        self.set_references(references)

    def values(self):
        return [dict(item, instruction=edit.text()) for _, item, edit in self.cards]

    def set_references(self, references):
        while self.rows.count():
            widget = self.rows.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.cards.clear()
        images = {image.id: image for image in self.store.images_by_ids([r['image_id'] for r in references])}
        for index, ref in enumerate(references, 1):
            image = images.get(ref['image_id'])
            card = QWidget()
            row = QHBoxLayout(card)
            row.setContentsMargins(0, 4, 0, 4)
            thumb = QLabel()
            thumb.setFixedSize(72, 64)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pixmap = reference_preview(image.thumbnail_path, 144) if image else QImage()
            thumb.setPixmap(QPixmap.fromImage(pixmap).scaled(thumb.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                              Qt.TransformationMode.SmoothTransformation))
            row.addWidget(thumb)
            fields = QVBoxLayout()
            row.addLayout(fields, 1)
            name = image.file_name if image else ref.get('name', '图片已移除')
            title = QLabel(f'图 {index} · {name}')
            title.setTextFormat(Qt.TextFormat.PlainText)
            title.setWordWrap(True)
            fields.addWidget(title)
            edit = QLineEdit(ref.get('instruction', ''))
            edit.setAccessibleName(f'参考图 {index} 说明')
            edit.setPlaceholderText('这张图要参考什么？')
            edit.textChanged.connect(self.changed)
            fields.addWidget(edit)
            tools = QHBoxLayout()
            item = dict(image_id=ref['image_id'], name=name, crop=reference_crop(ref.get('crop')))
            crop = QPushButton('调整框选…' if item['crop'] else '框选参考范围…')
            crop.setAutoDefault(False)
            crop.setEnabled(bool(image and not image.is_missing))
            crop.clicked.connect(lambda _=False, button=crop, ref=item, path=image.file_path if image else None:
                                 self.choose_crop(button, ref, path))
            crop.setToolTip('仅参考框内区域' if item['crop'] else '默认参考整张图')
            remove = QPushButton('移除')
            remove.setAutoDefault(False)
            remove.setAccessibleName(f'移除参考图 {index}')
            remove.clicked.connect(lambda _=False, image_id=ref['image_id']: self.remove(image_id))
            tools.addWidget(crop)
            tools.addWidget(remove)
            tools.addStretch()
            fields.addLayout(tools)
            self.rows.addWidget(card)
            self.cards.append((card, item, edit))
        self.heading.setText(f'参考素材  {len(self.cards)} / {MAX_CREATION_REFERENCES} 张')
        if self.add_from_library is not None:
            self.add_from_library.setEnabled(len(self.cards) < MAX_CREATION_REFERENCES)
            self.scroll.setVisible(bool(self.cards))
        self.changed.emit()

    def remove(self, image_id):
        self.set_references([ref for ref in self.values() if ref['image_id'] != image_id])

    def choose_crop(self, button, item, path):
        image = reference_preview(path, 1400)
        if image.isNull():
            QMessageBox.warning(self, '框选参考范围', '无法读取原图，请检查文件位置。')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('框选参考范围')
        dialog.resize(780, 590)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel('拖出一个方框，生成时仅使用框内画面。'))
        canvas = ReferenceCropCanvas(image, item['crop'])
        layout.addWidget(canvas, 1)
        row = QHBoxLayout()
        for text, action in [('使用整张图', lambda: (setattr(canvas, 'crop', None), dialog.accept())),
                             ('取消', dialog.reject), ('应用范围', dialog.accept)]:
            control = QPushButton(text)
            control.setAutoDefault(False)
            control.clicked.connect(action)
            row.addWidget(control)
        layout.addLayout(row)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            item['crop'] = canvas.crop
            button.setText('调整框选…' if canvas.crop else '框选参考范围…')
            button.setToolTip('仅参考框内区域' if canvas.crop else '默认参考整张图')
            self.changed.emit()

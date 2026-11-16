"""Shared UI colors. Image pixels and user-chosen swatches are never themed."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import QApplication, QListWidget, QTreeWidget, QTreeWidgetItemIterator, QWidget


@dataclass(frozen=True)
class Theme:
    id: str
    name: str
    english_name: str
    dark: bool
    colors: Mapping[str, str]


def _theme(id, name, english_name, dark, **colors):
    colors.setdefault("marker", colors["link"])
    for token, fallback in (
        ("sidebar", "window"), ("header", "base"), ("dialog", "window"),
        ("field", "base"), ("gallery", "base"), ("divider", "base"),
        ("scrollbar", "border"), ("check", "link"),
    ):
        colors.setdefault(token, colors[fallback])
    return Theme(id, name, english_name, dark, MappingProxyType(colors))


THEMES = (
    _theme("paper", "暖纸米白", "Warm Paper", False,
           window="#f3eee4", base="#fbf8f1", raised="#eae2d5", button="#e9dfd0",
           hover="#ded1bd", border="#bdb09b", text="#3a3228", muted="#6d6050", disabled="#8c7e6c",
           accent="#96582f", accent_hover="#7f4826", accent_pressed="#693b20", accent_text="#ffffff",
           selection="#e9d7bd", selection_text="#5c381f", link="#80502d", warning="#7c5220", warning_fill="#a16a28",
           canvas="#f2ecdf", grid="#e9e1d2", grid_major="#d8ccb8"),
    # Eagle Light and Gray, measured from the rendered UI. Keep the existing
    # light/graphite IDs so saved preferences continue into the matching theme.
    _theme("light", "白色", "White", False,
           window="#ffffff", base="#fcfcfc", raised="#f3f3f3", button="#efefef",
           sidebar="#f9f9f9", header="#ffffff", dialog="#fbfbfb", field="#fcfcfc",
           gallery="#ffffff", divider="#d9d9d9", border="#dbdbdb", scrollbar="#bcbcbc",
           hover="#eaeaea", text="#333335", muted="#6d6d6f", disabled="#929294",
           accent="#2172e7", accent_hover="#1565d1", accent_pressed="#1259b8", accent_text="#ffffff",
           selection="#e5e5e5", selection_text="#333335", link="#0064c8", check="#2172e7",
           warning="#815d27", warning_fill="#a87a36", canvas="#ffffff", grid="#f3f3f3", grid_major="#dbdbdb"),
    _theme("graphite", "深灰色", "Dark Gray", True,
           window="#38373c", base="#3e3e43", raised="#484b4d", button="#4d4e50",
           sidebar="#3e3e43", header="#38373c", dialog="#424547", field="#2a2a2e",
           gallery="#38373c", divider="#505055", border="#58595b", scrollbar="#747577",
           hover="#4f4e54", text="#f8f9fb", muted="#c5c7c8", disabled="#8f9093",
           # The sampled blue is used for marks; filled text buttons need a
           # deeper version to keep the white label readable.
           accent="#1a70c9", accent_hover="#1668bb", accent_pressed="#1358a2", accent_text="#f8f9fb",
           selection="#515157", selection_text="#f8f9fb", link="#83bfff", check="#3197fe", marker="#3197fe",
           warning="#f2c794", warning_fill="#ab7944", canvas="#38373c", grid="#3e3e43", grid_major="#515157"),
)
DEFAULT_THEME = "paper"


def get_theme(theme_id: str | None = None) -> Theme:
    if theme_id is None:
        app = QApplication.instance()
        theme_id = app.property("eidoryTheme") if app else None
    return next((theme for theme in THEMES if theme.id == theme_id), THEMES[0])


def theme_color(token: str) -> QColor:
    theme = get_theme()
    if token.startswith("level_"):
        level = int(token.split("_")[1])
        start, end = QColor(theme.colors["raised"]), QColor(theme.colors["base"])
        ratio = max(0, min(5, level)) / 6
        return QColor(*(round(a + (b - a) * ratio) for a, b in zip(start.getRgb()[:3], end.getRgb()[:3])))
    return QColor(theme.colors[token])


def resolve_theme_style(template: str) -> str:
    for key, value in get_theme().colors.items():
        template = template.replace("@" + key + "@", value)
    return template


def set_theme_style(widget, template: str) -> None:
    """Retain tokens so local styles also update in already-open dialogs."""
    widget.setProperty("eidoryThemeStyle", template)
    widget.setStyleSheet(resolve_theme_style(template))


def set_theme_rich_text(label, template: str) -> None:
    label.setProperty("eidoryThemeRichText", template)
    label.setText(resolve_theme_style(template))


ITEM_THEME_ROLE = int(Qt.ItemDataRole.UserRole) + 9000


def set_item_theme(item, *, foreground=None, background=None, column=None):
    """Mark only UI-owned brushes; never recolor user-defined labels."""
    tokens = item.data(ITEM_THEME_ROLE) if column is None else item.data(column, ITEM_THEME_ROLE)
    tokens = dict(tokens or {})
    if foreground is not None:
        tokens["foreground"] = foreground
    if background is not None:
        tokens["background"] = background
    if column is None:
        item.setData(ITEM_THEME_ROLE, tokens)
    else:
        item.setData(column, ITEM_THEME_ROLE, tokens)
    _apply_item_theme(item, tokens, column)


def _apply_item_theme(item, tokens, column):
    for kind, token in (tokens or {}).items():
        setter = item.setForeground if kind == "foreground" else item.setBackground
        brush = QBrush(theme_color(token))
        setter(brush) if column is None else setter(column, brush)


def refresh_themed_widgets(app):
    from shiboken6 import isValid

    for widget in app.allWidgets():
        # Qt can destroy/recycle widgets while style changes rebuild controls.
        # Ignore stale wrappers and layout items in the captured widget list.
        if not isinstance(widget, QWidget) or not isValid(widget):
            continue
        template = widget.property("eidoryThemeStyle")
        if template:
            widget.setStyleSheet(resolve_theme_style(template))
        rich_text = widget.property("eidoryThemeRichText")
        if rich_text:
            widget.setText(resolve_theme_style(rich_text))
        if isinstance(widget, QListWidget):
            for row in range(widget.count()):
                item = widget.item(row)
                _apply_item_theme(item, item.data(ITEM_THEME_ROLE), None)
        elif isinstance(widget, QTreeWidget):
            iterator = QTreeWidgetItemIterator(widget)
            while iterator.value():
                item = iterator.value()
                for column in range(item.columnCount()):
                    _apply_item_theme(item, item.data(column, ITEM_THEME_ROLE), column)
                iterator += 1
        refresh = getattr(widget, "refresh_theme", None)
        if refresh:
            refresh()
        QWidget.update(widget)

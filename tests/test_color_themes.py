from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QSignalSpy
import pytest
import time

from test_filter_workflow import app, library, window, apply
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from eidory.ui.theme import apply_theme
from eidory.ui.theme_colors import THEMES, DEFAULT_THEME, get_theme, theme_color


def contrast(a, b):
    def luminance(hex_color):
        rgb = QColor(hex_color).getRgbF()[:3]
        linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb]
        return sum(v * w for v, w in zip(linear, (.2126, .7152, .0722)))
    light, dark = sorted((luminance(a), luminance(b)), reverse=True)
    return (light + .05) / (dark + .05)


def test_theme_refresh_ignores_destroyed_or_non_widget_wrappers(app):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QLabel, QWidget, QWidgetItem
    from shiboken6 import delete
    from eidory.ui.theme_colors import refresh_themed_widgets

    live = QLabel('test')
    live.setProperty('eidoryThemeStyle', 'color: @text@;')
    dead = QWidget()
    delete(dead)
    item = QWidgetItem(live)
    refresh_themed_widgets(SimpleNamespace(allWidgets=lambda: [item, dead, live]))
    assert '@text@' not in live.styleSheet()
    live.deleteLater()


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.id)
def test_theme_text_and_controls_have_readable_contrast(theme):
    c = theme.colors
    for foreground, background in (("text", "window"), ("text", "base"), ("muted", "raised"),
                                   ("text", "field"), ("text", "sidebar"), ("text", "dialog"),
                                   ("accent_text", "accent"), ("selection_text", "selection"),
                                   ("warning", "raised"), ("text", "canvas"), ("link", "raised")):
        assert contrast(c[foreground], c[background]) >= 4.5, (theme.id, foreground, background)


def test_theme_catalog_and_legacy_preferences():
    assert [t.id for t in THEMES] == ["paper", "light", "graphite"]
    assert [t.name for t in THEMES] == ["暖纸米白", "白色", "深灰色"]
    for old_preference in ("midnight", "forest", "removed-or-corrupt-theme"):
        assert get_theme(old_preference).id == DEFAULT_THEME == "paper"


def test_live_theme_changes_preserve_work_and_update_existing_content(window, app):
    w = window
    apply_theme(app, DEFAULT_THEME)
    w.store.add_tags_to_images([image.id for image in w.store.list_images(limit=None)], ["材质"])
    plan = FilterPlan(include=(FilterGroup((SearchFilter("color", (255, 0, 0), 50),)),))
    apply(w, plan)
    images = w.grid_view.images()
    w.grid_view.select_image_ids([images[0].id])
    w.project_board_view.set_images(images, title="主题切换测试", layout_payload={
        "notes": [{"text": "保留这个构图", "x": 75, "y": 95, "heading": True}],
    })
    w._set_tags_display(["材质"])
    app.processEvents()
    board = w.project_board_view
    layout = board.layout_payload()
    history = (list(board._undo_layouts), list(board._redo_layouts))
    selected = w.grid_view.selected_image_ids()
    width = w.root_splitter.sizes()
    changes = QSignalSpy(board.layoutChanged)
    try:
        for theme in THEMES:
            w.workspace_chrome.theme_combo.setCurrentIndex(w.workspace_chrome.theme_combo.findData(theme.id))
            app.processEvents()
            deadline = time.monotonic() + 3
            while w.tags_display.item(0).text() != "材质" and time.monotonic() < deadline:
                time.sleep(.01)  # Release Python's GIL for the metadata worker.
                app.processEvents()
            assert w.filter_workflow.plan() == plan
            assert w.grid_view.selected_image_ids() == selected
            assert w.root_splitter.sizes() == width
            assert board.layout_payload() == layout
            assert (board._undo_layouts, board._redo_layouts) == history
            assert board._note_items[0].defaultTextColor() == theme_color("warning")
            assert w.tags_display.item(0).text() == "材质"
            assert w.tags_display.item(0).foreground().color() == theme_color("text")
            assert board.backgroundBrush().color() == theme_color("canvas")
            assert app.palette().color(QPalette.ColorRole.Base) == theme_color("field")
            assert "@raised@" not in w.filter_panel.styleSheet()
            assert theme.colors["raised"] in w.filter_panel.styleSheet()
        assert changes.count() == 0
    finally:
        apply_theme(app, DEFAULT_THEME)


def test_theme_preference_survives_density_change_and_startup(window, app):
    chrome = window.workspace_chrome
    try:
        assert chrome.theme_combo.currentData() == DEFAULT_THEME
        chrome.theme_combo.setCurrentIndex(chrome.theme_combo.findData("graphite"))
        chrome.density_combo.setCurrentIndex(1)
        assert window.store.get_setting("ui.theme") == "graphite"
        assert window.store.get_setting("ui.density") == "comfortable"
        assert get_theme().id == "graphite"
        # Same persisted inputs as the application startup path.
        apply_theme(app, DEFAULT_THEME)
        apply_theme(app, window.store.get_setting("ui.theme"), density=window.store.get_setting("ui.density"))
        assert get_theme().id == "graphite"
        assert app.palette().color(QPalette.ColorRole.Text) == theme_color("text")
    finally:
        apply_theme(app, DEFAULT_THEME)


def test_native_titlebar_refreshes_after_every_theme_change(window, app, monkeypatch):
    """Exercise the macOS refresh guard without calling Cocoa on an offscreen view."""
    from eidory.ui import main_window

    w = window
    calls = []
    monkeypatch.setattr(main_window.sys, "platform", "darwin")
    monkeypatch.setattr(app, "platformName", lambda: "cocoa")
    def fake_native_update(target):
        if target is w:
            calls.append(get_theme().id)
        return True
    # allWidgets() can include closed windows awaiting Qt deletion; none of the
    # offscreen handles may be sent to Cocoa while this platform guard is mocked.
    monkeypatch.setattr(main_window.MainWindow, "_make_macos_titlebar_transparent", fake_native_update)
    w._macos_titlebar_applied = False
    try:
        for theme in (*THEMES, THEMES[0], THEMES[2]):
            apply_theme(app, theme.id)
            assert calls[-1] == theme.id
            assert w._macos_titlebar_theme == theme.id
            count = len(calls)
            w._apply_macos_titlebar()  # A repeated show/timer must not reconfigure layout.
            assert len(calls) == count
        assert calls == [t.id for t in (*THEMES, THEMES[0], THEMES[2])]
    finally:
        apply_theme(app, DEFAULT_THEME)

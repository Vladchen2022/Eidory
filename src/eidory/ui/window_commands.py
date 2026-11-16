"""Route native window commands to the frontmost Eidory window."""
from weakref import ref

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QMenuBar


class WindowCommands:
    def __init__(self, main_window):
        self._main_window = ref(main_window)
        self.close = QAction('关闭窗口', main_window)
        self.close.setShortcut(QKeySequence('Ctrl+W'))
        self.close.triggered.connect(self.close_active)
        self.minimize = QAction('最小化', main_window)
        # In Qt's portable notation Ctrl is the Command key on macOS.
        self.minimize.setShortcut(QKeySequence('Ctrl+M'))
        self.minimize.triggered.connect(self.minimize_active)
        self.focus_board = QAction('切换专注模式', main_window)
        self.focus_board.setShortcut(QKeySequence('Ctrl+Shift+F'))
        self.focus_board.triggered.connect(self.toggle_board_focus)
        actions = [self.close, self.minimize, self.focus_board]
        for action in actions:
            action.setAutoRepeat(False)
            action.setMenuRole(QAction.MenuRole.NoRole)

        self.menu_bar = None
        if QApplication.platformName() == 'cocoa':
            # A parentless native menu stays available when a modeless preview
            # or settings window is frontmost instead of the main window.
            self.menu_bar = QMenuBar()
            self.menu_bar.setNativeMenuBar(True)
            self.menu = self.menu_bar.addMenu('窗口')
            self.menu.addActions(actions)
        else:
            main_window.addActions(actions)

    @staticmethod
    def close_active():
        if window := QApplication.activeWindow():
            window.close()

    @staticmethod
    def minimize_active():
        if window := QApplication.activeWindow():
            if window.windowFlags() & Qt.WindowType.WindowMinimizeButtonHint:
                window.showMinimized()

    def toggle_board_focus(self):
        window = self._main_window()
        if window is not None and QApplication.activeWindow() is window:
            window._toggle_board_focus_mode()

    def retranslate(self, english):
        self.close.setText('Close Window' if english else '关闭窗口')
        self.minimize.setText('Minimize' if english else '最小化')
        self.focus_board.setText('Toggle Focus Mode' if english else '切换专注模式')
        if self.menu_bar is not None:
            self.menu.setTitle('Window' if english else '窗口')


def allow_macos_minimize(window):
    if QApplication.platformName() == 'cocoa':
        window.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint)

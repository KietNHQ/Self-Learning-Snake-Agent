import logging
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QWidget, QVBoxLayout, QPlainTextEdit

class LogSignaller(QObject):
    log_signal = Signal(str)

class QtLogHandler(logging.Handler):
    def __init__(self, log_slot):
        super().__init__()
        self.signaller = LogSignaller()
        self.signaller.log_signal.connect(log_slot)

    def emit(self, record):
        try:
            msg = self.format(record)
            self.signaller.log_signal.emit(msg)
        except Exception:
            self.handleError(record)

class LogsPanel(QWidget):
    def __init__(self):
        super().__init__()
        self._init_ui()
        
        # Instantiate and attach handler to the root logger
        self.handler = QtLogHandler(self._append_log_message)
        self.handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S")
        )
        self.handler.setLevel(logging.INFO)
        logging.getLogger().addHandler(self.handler)

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self.console = QPlainTextEdit(self)
        self.console.setReadOnly(True)
        # Sleek terminal look
        self.console.setStyleSheet(
            "background-color: #1e1e1e; color: #d4d4d4; font-family: Consolas, monospace; font-size: 11px;"
        )
        layout.addWidget(self.console)

    @Slot(str)
    def _append_log_message(self, text: str) -> None:
        self.console.appendPlainText(text)
        
        # Enforce memory safety: crop lines if they exceed 1000
        doc = self.console.document()
        if doc.lineCount() > 1000:
            cursor = self.console.textCursor()
            cursor.movePosition(cursor.Start)
            # Select the overflow lines and delete
            cursor.movePosition(cursor.Down, cursor.KeepAnchor, doc.lineCount() - 1000)
            cursor.removeSelectedText()
            
            # Reposition scrollbar at bottom
            self.console.moveCursor(self.console.textCursor().End)

    def closeEvent(self, event) -> None:
        # Dereference logging connection on close
        logging.getLogger().removeHandler(self.handler)
        super().closeEvent(event)

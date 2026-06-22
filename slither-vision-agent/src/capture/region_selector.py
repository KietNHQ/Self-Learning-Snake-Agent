from PySide6.QtCore import Qt, QPoint, QRect, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

class RegionSelector(QWidget):
    # Signals the selected screen coordinates: (x, y, width, height)
    region_selected = Signal(int, int, int, int)

    def __init__(self):
        super().__init__()
        # Set translucent background and make it frameless overlaying all windows
        self.setWindowFlags(
            Qt.FramelessWindowHint | 
            Qt.WindowStaysOnTopHint | 
            Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        
        # Open in fullscreen mode
        self.showFullScreen()
        
        self.start_pos = QPoint()
        self.end_pos = QPoint()
        self.is_drawing = False

    def paintEvent(self, event):
        painter = QPainter(self)
        # Paint translucent black over the screen
        painter.fillRect(self.rect(), QColor(0, 0, 0, 120))
        
        if self.is_drawing:
            # Define selection bounds
            rect = QRect(self.start_pos, self.end_pos)
            
            # Clear overlay mask inside selection area
            painter.setCompositionMode(QPainter.CompositionMode_Clear)
            painter.fillRect(rect, Qt.transparent)
            
            # Draw green borders around selection
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            pen = QPen(QColor(0, 255, 0), 2, Qt.SolidLine)
            painter.setPen(pen)
            painter.drawRect(rect)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start_pos = event.position().toPoint()
            self.end_pos = self.start_pos
            self.is_drawing = True
            self.update()

    def mouseMoveEvent(self, event):
        if self.is_drawing:
            self.end_pos = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.is_drawing:
            self.is_drawing = False
            self.end_pos = event.position().toPoint()
            
            # Resolve bounding coordinates
            x = min(self.start_pos.x(), self.end_pos.x())
            y = min(self.start_pos.y(), self.end_pos.y())
            w = abs(self.start_pos.x() - self.end_pos.x())
            h = abs(self.start_pos.y() - self.end_pos.y())
            
            if w > 10 and h > 10:
                self.region_selected.emit(x, y, w, h)
                
            self.close()

    def keyPressEvent(self, event):
        # Allow exiting selection mode with ESC
        if event.key() == Qt.Key_Escape:
            self.close()

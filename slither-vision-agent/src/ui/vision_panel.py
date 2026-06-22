import cv2
import numpy as np
from PySide6.QtCore import Qt, Slot, QMetaObject, Q_ARG
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QGroupBox
)
from src.core.events import broker, Events
from src.core.state import state

class VisionPanel(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._init_ui()
        
        # Subscribe to new processed frames
        broker.subscribe(Events.PROCESSED_FRAME, self._on_frame_processed)

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # 1. Image Viewers Row
        images_row = QHBoxLayout()
        
        # Primary View (Live Overlays)
        main_group = QGroupBox("Live Debug Overlay")
        main_layout = QVBoxLayout(main_group)
        self.lbl_main_frame = QLabel("Waiting for camera stream...")
        self.lbl_main_frame.setAlignment(Qt.AlignCenter)
        self.lbl_main_frame.setMinimumSize(320, 320)
        main_layout.addWidget(self.lbl_main_frame)
        images_row.addWidget(main_group, stretch=2)

        # Mask Previews (Stack of Food and Danger masks)
        masks_group = QGroupBox("CV Segmentations")
        masks_layout = QVBoxLayout(masks_group)
        
        self.lbl_food_mask = QLabel("Food Mask Preview")
        self.lbl_food_mask.setAlignment(Qt.AlignCenter)
        self.lbl_food_mask.setMinimumSize(160, 160)
        
        self.lbl_danger_mask = QLabel("Danger Mask Preview")
        self.lbl_danger_mask.setAlignment(Qt.AlignCenter)
        self.lbl_danger_mask.setMinimumSize(160, 160)
        
        masks_layout.addWidget(QLabel("Food Threshold Channel:"))
        masks_layout.addWidget(self.lbl_food_mask)
        masks_layout.addWidget(QLabel("Danger Threshold Channel:"))
        masks_layout.addWidget(self.lbl_danger_mask)
        
        images_row.addWidget(masks_group, stretch=1)
        layout.addLayout(images_row)

        # 2. Threshold Control Sliders
        ctrl_group = QGroupBox("HSV Threshold Controls")
        ctrl_layout = QVBoxLayout(ctrl_group)

        # Food V-Threshold
        food_row = QHBoxLayout()
        food_row.addWidget(QLabel("Food Threshold (Value):"))
        self.sld_food = QSlider(Qt.Horizontal)
        self.sld_food.setRange(0, 100)
        # Convert config float (0-1) to slider percentage (0-100)
        initial_food_val = int(self.controller.config.vision.food_threshold * 100)
        self.sld_food.setValue(initial_food_val)
        self.lbl_food_val = QLabel(f"{initial_food_val / 100:.2f}")
        self.sld_food.valueChanged.connect(self._update_food_threshold)
        food_row.addWidget(self.sld_food)
        food_row.addWidget(self.lbl_food_val)
        ctrl_layout.addLayout(food_row)

        # Danger V-Threshold
        danger_row = QHBoxLayout()
        danger_row.addWidget(QLabel("Danger Threshold (Value):"))
        self.sld_danger = QSlider(Qt.Horizontal)
        self.sld_danger.setRange(0, 100)
        initial_danger_val = int(self.controller.config.vision.danger_threshold * 100)
        self.sld_danger.setValue(initial_danger_val)
        self.lbl_danger_val = QLabel(f"{initial_danger_val / 100:.2f}")
        self.sld_danger.valueChanged.connect(self._update_danger_threshold)
        danger_row.addWidget(self.sld_danger)
        danger_row.addWidget(self.lbl_danger_val)
        ctrl_layout.addLayout(danger_row)

        layout.addWidget(ctrl_group)

        # Telemetry info
        self.lbl_fps_info = QLabel("Frame Stats: FPS 0.0 | Processing Time 0ms")
        layout.addWidget(self.lbl_fps_info)

    def _on_frame_processed(self, overlay_frame: np.ndarray, food_mask: np.ndarray, danger_mask: np.ndarray, state_vector) -> None:
        # Since this event callback is triggered from the environment background thread,
        # we must schedule updates in the main Qt GUI thread using QMetaObject.invokeMethod
        QMetaObject.invokeMethod(self, "_update_images", Qt.QueuedConnection,
                                 Q_ARG(np.ndarray, overlay_frame),
                                 Q_ARG(np.ndarray, food_mask),
                                 Q_ARG(np.ndarray, danger_mask))

    @Slot(np.ndarray, np.ndarray, np.ndarray)
    def _update_images(self, overlay: np.ndarray, food: np.ndarray, danger: np.ndarray) -> None:
        # 1. Update Main Overlay Display
        pix_main = self._to_pixmap(overlay, 360, 360)
        self.lbl_main_frame.setPixmap(pix_main)

        # 2. Update Food Mask Display (convert single channel to BGR first)
        food_bgr = cv2.cvtColor(food, cv2.COLOR_GRAY2BGR)
        pix_food = self._to_pixmap(food_bgr, 160, 160)
        self.lbl_food_mask.setPixmap(pix_food)

        # 3. Update Danger Mask Display
        danger_bgr = cv2.cvtColor(danger, cv2.COLOR_GRAY2BGR)
        pix_danger = self._to_pixmap(danger_bgr, 160, 160)
        self.lbl_danger_mask.setPixmap(pix_danger)

        # Update FPS label
        fps = state.get("actual_process_fps")
        self.lbl_fps_info.setText(f"Frame Stats: Processing FPS {fps:.1f}")

    def _to_pixmap(self, bgr_img: np.ndarray, max_w: int, max_h: int) -> QPixmap:
        h, w = bgr_img.shape[:2]
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        q_img = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        pix = QPixmap.fromImage(q_img)
        return pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)

    def _update_food_threshold(self, value: int) -> None:
        float_val = value / 100.0
        self.lbl_food_val.setText(f"{float_val:.2f}")
        self.controller.config.vision.food_threshold = float_val
        # Dynamically propagate change if the environment vision module exists
        if hasattr(self.controller, "env") and self.controller.env:
            self.controller.env.food_detector.food_threshold = float_val

    def _update_danger_threshold(self, value: int) -> None:
        float_val = value / 100.0
        self.lbl_danger_val.setText(f"{float_val:.2f}")
        self.controller.config.vision.danger_threshold = float_val
        if hasattr(self.controller, "env") and self.controller.env:
            self.controller.env.danger_detector.danger_threshold = float_val

    def closeEvent(self, event) -> None:
        broker.unsubscribe(Events.PROCESSED_FRAME, self._on_frame_processed)
        super().closeEvent(event)

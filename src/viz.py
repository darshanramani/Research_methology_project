import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

def draw_boxes(image_bgr, boxes_xyxy, classes, class_names, scores=None):
    img = image_bgr.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        cls_id = int(classes[i])
        label = class_names.get(cls_id, str(cls_id))
        if scores is not None:
            label = f"{label} {scores[i]:.2f}"
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    return img

def side_by_side(img_left, img_right, pad=6):
    h = max(img_left.shape[0], img_right.shape[0])
    def pad_to_h(img, h):
        if img.shape[0] == h:
            return img
        top = (h - img.shape[0]) // 2
        bottom = h - img.shape[0] - top
        return cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=(30,30,30))
    a = pad_to_h(img_left, h)
    b = pad_to_h(img_right, h)
    spacer = np.full((h, pad, 3), 30, dtype=np.uint8)
    return np.hstack([a, spacer, b])

"""The kit's picture at the grid's size, ready to lay over frames fast.

Kept premultiplied (pre = color * alpha) with its inverse alpha, so that laying it over a frame is two
saturating uint8 passes in OpenCV, and only inside the box that has paint (a handle in a corner costs
its corner, not the whole frame). Parts are updated when the UI redraws parts.
"""
import cv2
import numpy as np


class Overlay:
    def __init__(self, width, height):
        self.size = (width, height)
        self.rgba = np.zeros((height, width, 4), np.uint8)
        self.pre = np.zeros((height, width, 3), np.uint8)
        self.inv = np.full((height, width, 3), 255, np.uint8)
        self.box = None   # (y0, y1, x0, x1) with paint, or None
        self.version = 0  # grows on every change

    def update(self, rgba_part, x0, y0):
        """Puts rgba_part (straight alpha) at (x0, y0) and refreshes what derives from it."""
        h, w = rgba_part.shape[:2]
        x1, y1 = x0 + w, y0 + h
        self.rgba[y0:y1, x0:x1] = rgba_part
        a3 = cv2.cvtColor(np.ascontiguousarray(rgba_part[..., 3]), cv2.COLOR_GRAY2RGB)  # alpha on 3 channels
        # OpenCV in uint8 (numpy in uint16 took several times longer)
        self.pre[y0:y1, x0:x1] = cv2.multiply(np.ascontiguousarray(rgba_part[..., :3]), a3, scale=1 / 255)
        self.inv[y0:y1, x0:x1] = cv2.bitwise_not(a3)
        alpha = self.rgba[..., 3]
        rows = np.flatnonzero(alpha.any(axis=1))
        if len(rows) == 0:
            self.box = None
        else:
            cols = np.flatnonzero(alpha[rows[0]:rows[-1] + 1].any(axis=0))
            self.box = (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
        self.version += 1

    def apply(self, img):
        """Lays itself over img (RGB, this size, ours to change) and returns it."""
        if self.box is None:
            return img
        y0, y1, x0, x1 = self.box
        part = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = cv2.add(cv2.multiply(part, self.inv[y0:y1, x0:x1], scale=1 / 255), self.pre[y0:y1, x0:x1])
        return img

    @property
    def empty(self):
        return self.box is None

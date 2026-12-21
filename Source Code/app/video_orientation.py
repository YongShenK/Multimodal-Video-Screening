"""Apply a video's display rotation and mirroring to a decoded PIL image or pixel array."""

import math
import struct

import numpy as np
from PIL import Image, ImageOps


def display_orientation(frame):
    matrix = frame.side_data.get("DISPLAYMATRIX")
    if matrix is None:
        return 0, False
    a, b, _, c, d, *_ = struct.unpack_from("=9i", bytes(matrix))
    # FFmpeg's row-vector display matrix maps encoded axes into display axes.
    # Decompose it into a counter-clockwise rotation, then a horizontal mirror.
    mirrored = a * d - b * c < 0
    angle = math.degrees(math.atan2(-b, d)) % 360
    nearest = round(angle / 90) * 90
    if abs(angle - nearest) < 0.01:
        angle = nearest % 360
    return angle, mirrored


def display_pixels(frame, pixels):
    angle, mirrored = display_orientation(frame)
    if not angle and not mirrored:
        return pixels
    array = isinstance(pixels, np.ndarray)
    image = Image.fromarray(pixels) if array else pixels
    if angle:
        image = image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    if mirrored:
        image = ImageOps.mirror(image)
    return np.ascontiguousarray(image) if array else image

import cv2
import numpy as np


def detect_dominant_color(
    frame,
    box
):
    """
    Estimate the dominant color of an object.

    This is an approximate CV-based color classifier,
    not a trained vehicle-color model.
    """

    x1, y1, x2, y2 = map(
        int,
        box
    )

    height, width = frame.shape[:2]

    # Keep coordinates inside frame
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))

    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return "unknown"

    # --------------------------------------------------------
    # Crop object
    # --------------------------------------------------------

    crop = frame[
        y1:y2,
        x1:x2
    ]

    if crop.size == 0:
        return "unknown"

    # --------------------------------------------------------
    # Remove a little of the top/bottom area
    # to reduce background contamination.
    # --------------------------------------------------------

    h, w = crop.shape[:2]

    crop = crop[
        int(h * 0.20):
        int(h * 0.90),
        int(w * 0.10):
        int(w * 0.90)
    ]

    if crop.size == 0:
        return "unknown"

    # --------------------------------------------------------
    # Convert to HSV
    # --------------------------------------------------------

    hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    pixels = hsv.reshape(
        -1,
        3
    )

    # Remove extremely dark/bright pixels
    # when calculating dominant color.
    saturation = pixels[:, 1]
    value = pixels[:, 2]

    valid = pixels[
        (value > 30) &
        (value < 245)
    ]

    if len(valid) == 0:
        valid = pixels

    mean_hue = np.mean(
        valid[:, 0]
    )

    mean_saturation = np.mean(
        valid[:, 1]
    )

    mean_value = np.mean(
        valid[:, 2]
    )

    # ========================================================
    # Color classification
    # ========================================================

    # Black
    if mean_value < 60:
        return "black"

    # White
    if (
        mean_value > 180
        and mean_saturation < 40
    ):
        return "white"

    # Gray
    if mean_saturation < 40:
        return "gray"

    # Red
    if (
        mean_hue < 10
        or mean_hue > 170
    ):
        return "red"

    # Orange
    if 10 <= mean_hue < 22:
        return "orange"

    # Yellow
    if 22 <= mean_hue < 35:
        return "yellow"

    # Green
    if 35 <= mean_hue < 85:
        return "green"

    # Blue
    if 85 <= mean_hue < 130:
        return "blue"

    # Purple
    if 130 <= mean_hue < 170:
        return "purple"

    return "unknown"
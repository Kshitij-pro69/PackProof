from pathlib import Path
import numpy as np


def _to_rgb_array(image) -> np.ndarray | None:
    if image is None:
        return None
    if isinstance(image, dict):
        image = image.get("composite") if image.get("composite") is not None else image.get("background")
        if image is None:
            return None
    if isinstance(image, (str, Path)):
        from PIL import Image
        image = np.array(Image.open(image))
    elif not isinstance(image, np.ndarray):
        image = np.array(image)

    if image.size == 0:
        return None
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    return np.ascontiguousarray(image, dtype=np.uint8)


def read_barcode(image) -> str | None:
    arr = _to_rgb_array(image)
    if arr is None:
        return None

    try:
        import zxingcpp
    except ImportError:
        return None

    formats = (
        zxingcpp.BarcodeFormat.EAN13
        | zxingcpp.BarcodeFormat.EAN8
        | zxingcpp.BarcodeFormat.UPCA
        | zxingcpp.BarcodeFormat.UPCE
    )

    for res in zxingcpp.read_barcodes(arr, formats=formats):
        if res.valid and res.text:
            return res.text.strip()

    try:
        import cv2
    except ImportError:
        return None

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    for res in zxingcpp.read_barcodes(upscaled, formats=formats):
        if res.valid and res.text:
            return res.text.strip()
    return None

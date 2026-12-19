import numpy as np
from PIL import Image
from pathlib import Path


def load_sequence(folder, start=470, end=1700):
    frames = []

    for i in range(start, end + 1):
        path = Path(folder) / f"in{i:06d}.jpg"

        img = Image.open(path)
        img = img.convert("L")
        img = img.resize((160, 120), Image.Resampling.BILINEAR)

        arr = np.array(img, dtype=np.float32)
        arr = arr.flatten()

        frames.append(arr)

    M = np.column_stack(frames)

    return M


def load_groundtruth(folder, start=470, end=1700):
    """Load CDnet ground-truth masks as a (pixels x frames) matrix.

    Same layout as load_sequence: column j is frame (start + j), flattened.
    NEAREST resizing keeps the label values (0, 50, 85, 170, 255) unchanged.
    """
    masks = []

    for i in range(start, end + 1):
        path = Path(folder) / f"gt{i:06d}.png"

        img = Image.open(path)
        img = img.convert("L")
        img = img.resize((160, 120), Image.Resampling.NEAREST)

        arr = np.array(img, dtype=np.uint8)
        arr = arr.flatten()

        masks.append(arr)

    G = np.column_stack(masks)

    return G

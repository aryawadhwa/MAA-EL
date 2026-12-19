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

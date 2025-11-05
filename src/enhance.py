import cv2
import numpy as np
from pathlib import Path
from typing import Tuple

def ensure_dir(p: Path):
    """Create a directory if it doesn't exist."""
    p.mkdir(parents=True, exist_ok=True)

def apply_gamma(image: np.ndarray, gamma: float = 1.8) -> np.ndarray:
    """Apply gamma correction to brighten dark regions."""
    gamma = max(float(gamma), 1e-6)
    inv_gamma = 1.0 / gamma
    table = ((np.arange(256) / 255.0) ** inv_gamma) * 255.0
    table = np.clip(table, 0, 255).astype("uint8")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype("uint8")

    corrected = cv2.LUT(image, table)
    return corrected

def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply CLAHE (local contrast enhancement)."""
    if image is None or image.size == 0:
        raise ValueError("Empty image passed to apply_clahe")

    # ensure image type and color format
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype("uint8")

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return enhanced  

def batch_enhance(
    src_img_dir: Path,
    dst_img_dir: Path,
    method: str = "gamma",
    gamma: float = 1.8,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    sample_save_dir: Path = None,
    sample_count: int = 12,
) -> int:
    """
    Enhance all images in src_img_dir recursively and mirror the structure in dst_img_dir.
    Returns the number of processed images.
    """
    ensure_dir(dst_img_dir)
    if sample_save_dir is not None:
        ensure_dir(sample_save_dir)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    count = 0
    sample_saved = 0

    for p in src_img_dir.rglob("*"):
        if p.suffix.lower() in exts:
            rel = p.relative_to(src_img_dir)
            out_path = dst_img_dir / rel
            ensure_dir(out_path.parent)

            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue

            if method.lower() == "gamma":
                out = apply_gamma(img, gamma=gamma)
            elif method.lower() == "clahe":
                out = apply_clahe(img, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
            else:
                raise ValueError(f"Unknown enhancement method: {method}")

            cv2.imwrite(str(out_path), out)
            count += 1

            if sample_save_dir is not None and sample_saved < sample_count:
                before_path = sample_save_dir / f"before_{sample_saved+1}{p.suffix.lower()}"
                after_path  = sample_save_dir / f"after_{sample_saved+1}{p.suffix.lower()}"
                cv2.imwrite(str(before_path), img)
                cv2.imwrite(str(after_path), out)
                sample_saved += 1

    return count

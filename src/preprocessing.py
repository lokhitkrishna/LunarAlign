"""Preprocessing module for Lunar Image Registration.

Provides functions to load, convert to grayscale, normalize intensity,
and apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
for lunar surface imagery without destroying terrain details.
"""

from pathlib import Path
from typing import Union, Tuple
import cv2
import numpy as np


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """Load an image from disk with validation.

    Args:
        image_path: Path to the image file.

    Returns:
        np.ndarray: Loaded image in BGR or grayscale.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If the file cannot be decoded by OpenCV.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path.resolve()}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path.resolve()}")

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Failed to read image data (corrupted or unsupported format): {path.resolve()}")
    return img


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image to single-channel 8-bit grayscale.

    Args:
        image: Input image (grayscale, BGR, or BGRA).

    Returns:
        np.ndarray: Grayscale 8-bit image (H, W).
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot convert empty image to grayscale.")

    if len(image.shape) == 2:
        # Already single channel
        gray = image
    elif len(image.shape) == 3:
        channels = image.shape[2]
        if channels == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif channels == 1:
            gray = image[:, :, 0]
        else:
            raise ValueError(f"Unsupported number of channels: {channels}")
    else:
        raise ValueError(f"Unexpected image dimensions: {image.shape}")

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return gray


def normalize_intensity(image: np.ndarray) -> np.ndarray:
    """Normalize intensity across the full [0, 255] dynamic range.

    Stretches dynamic range linearly to handle under-exposed or
    over-exposed lunar sensor observations.

    Args:
        image: Grayscale image.

    Returns:
        np.ndarray: Normalized 8-bit image.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot normalize empty image.")

    return cv2.normalize(image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Enhances subtle local contrast on lunar surfaces (crater rims, shadow
    boundaries, ejecta blankets) without over-amplifying sensor noise.

    Args:
        image: Grayscale uint8 image.
        clip_limit: Threshold for contrast limiting (default 2.0).
        tile_grid_size: Grid size for local histogram equalization (default 8x8).

    Returns:
        np.ndarray: Contrast-enhanced grayscale image.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot apply CLAHE to empty image.")

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)


def preprocess_image(
    image_input: Union[str, Path, np.ndarray],
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Complete modular preprocessing pipeline for a single lunar image.

    Pipeline steps:
    1. Read image (if path provided)
    2. Convert to grayscale
    3. Normalize intensity
    4. Apply CLAHE for local contrast enhancement

    Args:
        image_input: File path or already-loaded image array.
        clip_limit: CLAHE clip limit (default: 2.0).
        tile_grid_size: CLAHE tile grid size (default: 8x8).

    Returns:
        np.ndarray: Preprocessed grayscale uint8 image.
    """
    if isinstance(image_input, (str, Path)):
        img = load_image(image_input)
    else:
        img = image_input

    # Step 2: Grayscale conversion
    gray = to_grayscale(img)

    # Step 3: Intensity normalization
    normalized = normalize_intensity(gray)

    # Step 4: CLAHE local contrast enhancement
    enhanced = apply_clahe(normalized, clip_limit=clip_limit, tile_grid_size=tile_grid_size)

    return enhanced


def save_processed_image(image: np.ndarray, output_path: Union[str, Path]) -> Path:
    """Save a processed image to disk, ensuring directory exists.

    Args:
        image: Image array to save.
        output_path: Target file path.

    Returns:
        Path: Path where image was saved.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(path), image)
    if not success:
        raise IOError(f"Failed to write image to {path.resolve()}")
    return path


if __name__ == "__main__":
    # Self-test script when run directly
    print("Testing preprocessing module...")
    test_ref = Path("data/raw/image1.png")
    if test_ref.exists():
        preprocessed = preprocess_image(test_ref)
        out_path = Path("data/processed/image1_preprocessed.png")
        save_processed_image(preprocessed, out_path)
        print(f"Success! Preprocessed image shape: {preprocessed.shape}, dtype: {preprocessed.dtype}")
        print(f"Saved to: {out_path}")
    else:
        print(f"Raw image {test_ref} not found. Run generate_test_data.py first.")

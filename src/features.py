"""Feature extraction module for Lunar Image Registration.

Extracts Scale-Invariant Feature Transform (SIFT) keypoints and descriptors
from lunar images to provide robust scale- and rotation-invariant representations.
"""

from typing import Tuple, List, Optional
import cv2
import numpy as np


def extract_sift_features(
    image: np.ndarray,
    n_features: int = 5000,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10.0,
    sigma: float = 1.6,
) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
    """Detect SIFT keypoints and compute local descriptors on a single image.

    Args:
        image: Single-channel 8-bit grayscale image.
        n_features: Maximum number of best features to retain (default: 5000).
        contrast_threshold: Contrast threshold for filtering weak features (default: 0.04).
        edge_threshold: Threshold for filtering edge-like features (default: 10.0).
        sigma: Gaussian blur sigma for the base scale-space octave (default: 1.6).

    Returns:
        Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
            - List of detected OpenCV KeyPoints.
            - Array of 128-dimensional float32 SIFT descriptors (shape: (N, 128)),
              or None if no keypoints were detected.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot extract features from an empty image.")

    # Ensure grayscale 8-bit
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    sift = cv2.SIFT_create(
        nfeatures=n_features,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
        sigma=sigma,
    )

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    if keypoints is None:
        keypoints = []

    return keypoints, descriptors


def extract_features_pair(
    source_img: np.ndarray,
    reference_img: np.ndarray,
    n_features: int = 5000,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10.0,
) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray], List[cv2.KeyPoint], Optional[np.ndarray]]:
    """Extract SIFT features for both source and reference images.

    Args:
        source_img: Preprocessed source image.
        reference_img: Preprocessed reference image.
        n_features: Maximum features per image.
        contrast_threshold: Contrast threshold for SIFT.
        edge_threshold: Edge threshold for SIFT.

    Returns:
        Tuple of (kp_source, desc_source, kp_reference, desc_reference).
    """
    kp_src, desc_src = extract_sift_features(
        source_img,
        n_features=n_features,
        contrast_threshold=contrast_threshold,
        edge_threshold=edge_threshold,
    )

    kp_ref, desc_ref = extract_sift_features(
        reference_img,
        n_features=n_features,
        contrast_threshold=contrast_threshold,
        edge_threshold=edge_threshold,
    )

    return kp_src, desc_src, kp_ref, desc_ref


if __name__ == "__main__":
    from pathlib import Path
    from src.preprocessing import preprocess_image

    print("Testing features module...")
    src_path = Path("data/raw/image2.png")
    ref_path = Path("data/raw/image1.png")

    if src_path.exists() and ref_path.exists():
        src_img = preprocess_image(src_path)
        ref_img = preprocess_image(ref_path)

        kp_src, desc_src, kp_ref, desc_ref = extract_features_pair(src_img, ref_img, n_features=5000)

        print(f"Source keypoints   : {len(kp_src)}")
        print(f"Reference keypoints: {len(kp_ref)}")
        if desc_src is not None:
            print(f"Source descriptor shape   : {desc_src.shape}")
        if desc_ref is not None:
            print(f"Reference descriptor shape: {desc_ref.shape}")
    else:
        print("Test images not found. Run generate_test_data.py first.")

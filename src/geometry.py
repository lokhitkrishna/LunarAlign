"""Geometry and spatial transformation module for Lunar Image Registration.

Handles robust RANSAC-based homography estimation between source and
reference lunar images and coordinates perspective warping/registration.
"""

from typing import Tuple, Optional, List
import cv2
import numpy as np


def estimate_homography(
    src_pts: np.ndarray,
    ref_pts: np.ndarray,
    reproj_threshold: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.995,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Estimate a 3x3 planar homography matrix using RANSAC.

    Filters incorrect correspondences (outliers) caused by repetitive lunar crater
    patterns or severe illumination changes.

    Note on physical model:
    While a single homography assumes a planar surface or pure camera rotation,
    it serves as the standard robust geometric baseline for lunar orbital images
    before higher-order local non-rigid models are introduced.

    Args:
        src_pts: Array of source image point coordinates (N, 1, 2) or (N, 2).
        ref_pts: Array of reference image point coordinates (N, 1, 2) or (N, 2).
        reproj_threshold: Maximum allowed reprojection error in pixels to treat a match as inlier.
        max_iters: Maximum RANSAC iterations.
        confidence: Confidence level for RANSAC.

    Returns:
        Tuple:
            - H: 3x3 estimated homography matrix, or None if estimation fails.
            - inlier_mask: Array of shape (N, 1) uint8 where 1 indicates an inlier, 0 an outlier.
            - src_pts: Source points array.
            - ref_pts: Reference points array.
    """
    if src_pts is None or ref_pts is None or len(src_pts) < 4 or len(ref_pts) < 4:
        return None, None, src_pts, ref_pts

    src_pts = np.float32(src_pts).reshape(-1, 1, 2)
    ref_pts = np.float32(ref_pts).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(
        srcPoints=src_pts,
        dstPoints=ref_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=reproj_threshold,
        maxIters=max_iters,
        confidence=confidence,
    )

    return H, inlier_mask, src_pts, ref_pts


def warp_source_to_reference(
    source_img: np.ndarray,
    H: np.ndarray,
    target_shape: Tuple[int, int],
) -> np.ndarray:
    """Warp the source image into the reference image coordinate space.

    Args:
        source_img: Source image (grayscale or BGR).
        H: 3x3 homography matrix mapping source coordinates to reference coordinates.
        target_shape: Shape of the reference image as (height, width).

    Returns:
        np.ndarray: Registered (warped) source image with dimensions matching the reference.

    Raises:
        ValueError: If H is None or invalid, or target_shape is invalid.
    """
    if H is None or H.shape != (3, 3):
        raise ValueError("Valid 3x3 homography matrix is required for warping.")

    if len(target_shape) < 2:
        raise ValueError(f"Invalid target shape: {target_shape}. Expected (height, width).")

    target_h, target_w = target_shape[0], target_shape[1]

    # cv2.warpPerspective expects (width, height) for dsize
    registered_img = cv2.warpPerspective(
        source_img,
        H,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return registered_img


if __name__ == "__main__":
    from pathlib import Path
    from src.preprocessing import preprocess_image
    from src.features import extract_features_pair
    from src.matching import match_features, extract_matched_points

    print("Testing geometry module...")
    src_path = Path("data/raw/image2.png")
    ref_path = Path("data/raw/image1.png")

    if src_path.exists() and ref_path.exists():
        src_img = preprocess_image(src_path)
        ref_img = preprocess_image(ref_path)

        kp_src, desc_src, kp_ref, desc_ref = extract_features_pair(src_img, ref_img)
        raw_m, good_m = match_features(desc_src, desc_ref, ratio_threshold=0.7)
        src_pts, ref_pts = extract_matched_points(kp_src, kp_ref, good_m)

        H, inlier_mask, _, _ = estimate_homography(src_pts, ref_pts, reproj_threshold=3.0)

        if H is not None and inlier_mask is not None:
            num_inliers = int(np.sum(inlier_mask))
            total_good = len(good_m)
            ratio = (num_inliers / total_good) * 100.0 if total_good > 0 else 0.0
            print(f"Total good matches: {total_good}")
            print(f"RANSAC inliers    : {num_inliers}")
            print(f"Inlier ratio      : {ratio:.2f}%")
            print("Estimated Homography:\n", H)

            registered = warp_source_to_reference(src_img, H, ref_img.shape)
            print(f"Registered image shape: {registered.shape}")
        else:
            print("Homography estimation failed.")
    else:
        print("Test images not found.")


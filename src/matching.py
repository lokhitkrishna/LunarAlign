"""Feature matching module for Lunar Image Registration.

Matches SIFT descriptors between source and reference lunar images using
KNN matching (k=2) and filters false correspondences via Lowe's ratio test.
"""

from typing import List, Tuple, Optional
import cv2
import numpy as np


def create_matcher(matcher_type: str = "flann") -> cv2.DescriptorMatcher:
    """Create and configure a descriptor matcher suitable for float SIFT vectors.

    Args:
        matcher_type: 'flann' (fast library for approx nearest neighbors) or 'bf' (brute force).

    Returns:
        cv2.DescriptorMatcher: Configured OpenCV matcher instance.
    """
    if matcher_type.lower() == "flann":
        # FLANN parameters for SIFT (KDTree index)
        flann_index_kdtree = 1
        index_params = dict(algorithm=flann_index_kdtree, trees=5)
        search_params = dict(checks=50)
        return cv2.FlannBasedMatcher(index_params, search_params)
    elif matcher_type.lower() in ("bf", "bruteforce"):
        return cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    else:
        raise ValueError(f"Unsupported matcher type: {matcher_type}. Use 'flann' or 'bf'.")


def match_features(
    desc_source: np.ndarray,
    desc_reference: np.ndarray,
    ratio_threshold: float = 0.7,
    matcher_type: str = "flann",
) -> Tuple[List[List[cv2.DMatch]], List[cv2.DMatch]]:
    """Match feature descriptors using KNN (k=2) and apply Lowe's ratio test.

    Lowe's ratio test filters ambiguous or repetitive lunar texture matches
    by verifying that the best match is significantly closer than the second-best match:
        m.distance < ratio_threshold * n.distance

    Args:
        desc_source: SIFT descriptors from source image (N1, 128) float32.
        desc_reference: SIFT descriptors from reference image (N2, 128) float32.
        ratio_threshold: Distance ratio threshold for Lowe's test (default: 0.7).
        matcher_type: 'flann' or 'bf'.

    Returns:
        Tuple[List[List[cv2.DMatch]], List[cv2.DMatch]]:
            - raw_matches: All k=2 matches returned by KNN.
            - good_matches: Filtered matches passing Lowe's ratio test.
    """
    if desc_source is None or desc_reference is None:
        return [], []

    if len(desc_source) < 2 or len(desc_reference) < 2:
        return [], []

    matcher = create_matcher(matcher_type)

    # Find top 2 nearest neighbors for each source descriptor
    raw_matches = matcher.knnMatch(desc_source, desc_reference, k=2)

    # Lowe's ratio test
    good_matches: List[cv2.DMatch] = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)

    return raw_matches, good_matches


def extract_matched_points(
    keypoints_source: List[cv2.KeyPoint],
    keypoints_reference: List[cv2.KeyPoint],
    good_matches: List[cv2.DMatch],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract corresponding (x, y) point coordinates from good matches.

    Args:
        keypoints_source: Keypoints detected in the source image.
        keypoints_reference: Keypoints detected in the reference image.
        good_matches: Filtered DMatch objects.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - src_pts: Shape (N, 1, 2) float32 coordinates in source image.
            - ref_pts: Shape (N, 1, 2) float32 coordinates in reference image.
    """
    if not good_matches:
        return np.empty((0, 1, 2), dtype=np.float32), np.empty((0, 1, 2), dtype=np.float32)

    src_pts = np.float32([keypoints_source[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    ref_pts = np.float32([keypoints_reference[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    return src_pts, ref_pts


if __name__ == "__main__":
    from pathlib import Path
    from src.preprocessing import preprocess_image
    from src.features import extract_features_pair

    print("Testing matching module...")
    src_path = Path("data/raw/image2.png")
    ref_path = Path("data/raw/image1.png")

    if src_path.exists() and ref_path.exists():
        src_img = preprocess_image(src_path)
        ref_img = preprocess_image(ref_path)

        kp_src, desc_src, kp_ref, desc_ref = extract_features_pair(src_img, ref_img, n_features=5000)
        raw_matches, good_matches = match_features(desc_src, desc_ref, ratio_threshold=0.7)

        print(f"Raw matches : {len(raw_matches)}")
        print(f"Good matches: {len(good_matches)}")

        src_pts, ref_pts = extract_matched_points(kp_src, kp_ref, good_matches)
        print(f"Extracted point pairs: {len(src_pts)}")
    else:
        print("Test images not found.")


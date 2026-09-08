"""Visualization module for Lunar Image Registration.

Provides functions to visualize feature correspondences, generate
blended transparency overlays, and produce side-by-side comparisons
for visual inspection of crater and ridge alignment.
"""

from pathlib import Path
from typing import List, Optional, Union, Tuple
import cv2
import numpy as np


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure image has 3 color channels (BGR) for consistent drawing."""
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif len(img.shape) == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def draw_correspondences(
    source_img: np.ndarray,
    kp_source: List[cv2.KeyPoint],
    ref_img: np.ndarray,
    kp_ref: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
    inlier_mask: Optional[np.ndarray] = None,
    max_matches_to_draw: int = 150,
    output_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Visualize matched correspondence lines between source and reference images.

    Displays images side-by-side with clear labels and correspondence links.
    Inliers are shown in clean green lines.

    Args:
        source_img: Source lunar image.
        kp_source: Keypoints in source image.
        ref_img: Reference lunar image.
        kp_ref: Keypoints in reference image.
        matches: List of good matches.
        inlier_mask: RANSAC inlier mask (1 for inlier, 0 for outlier).
        max_matches_to_draw: Maximum lines to draw to avoid visual clutter.
        output_path: Path to save the resulting image.

    Returns:
        np.ndarray: Visualization image (BGR).
    """
    src_bgr = ensure_bgr(source_img)
    ref_bgr = ensure_bgr(ref_img)

    # Filter to inliers if mask is provided
    if inlier_mask is not None:
        flat_mask = inlier_mask.ravel().tolist()
        filtered_matches = [m for m, is_inlier in zip(matches, flat_mask) if is_inlier]
    else:
        filtered_matches = matches

    # Subsample if there are too many matches to visualize cleanly
    if len(filtered_matches) > max_matches_to_draw:
        step = len(filtered_matches) // max_matches_to_draw
        draw_subset = filtered_matches[::step][:max_matches_to_draw]
    else:
        draw_subset = filtered_matches

    # Draw matches using OpenCV
    vis_img = cv2.drawMatches(
        img1=src_bgr,
        keypoints1=kp_source,
        img2=ref_bgr,
        keypoints2=kp_ref,
        matches1to2=draw_subset,
        outImg=None,
        matchColor=(0, 255, 0),       # Green for good correspondences
        singlePointColor=(0, 140, 255), # Orange for keypoints
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    # Add header bar with clear text labels: "SOURCE IMAGE" and "REFERENCE IMAGE"
    h, w = vis_img.shape[:2]
    header_height = 50
    header = np.zeros((header_height, w, 3), dtype=np.uint8)

    half_w = w // 2
    cv2.putText(
        header,
        "SOURCE IMAGE",
        (half_w // 4, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "REFERENCE IMAGE",
        (half_w + half_w // 4, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    labeled_vis = np.vstack([header, vis_img])

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), labeled_vis)

    return labeled_vis


def create_overlay(
    registered_source: np.ndarray,
    reference_img: np.ndarray,
    alpha: float = 0.5,
    output_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Create a 50/50 transparent blended overlay between registered source and reference images.

    Enables visual confirmation of crater boundary and ridge alignment.

    Args:
        registered_source: Source image warped into reference coordinate space.
        reference_img: Target reference image.
        alpha: Transparency weight for registered image (0.5 = 50%).
        output_path: Path to save overlay image.

    Returns:
        np.ndarray: Blended overlay image.
    """
    src_bgr = ensure_bgr(registered_source)
    ref_bgr = ensure_bgr(reference_img)

    if src_bgr.shape != ref_bgr.shape:
        # Resize to match reference if dimensions differ
        src_bgr = cv2.resize(src_bgr, (ref_bgr.shape[1], ref_bgr.shape[0]))

    beta = 1.0 - alpha
    blended = cv2.addWeighted(src_bgr, alpha, ref_bgr, beta, 0.0)

    # Add label in top-left corner
    cv2.putText(
        blended,
        f"OVERLAY (Registered Source {int(alpha*100)}% + Reference {int(beta*100)}%)",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), blended)

    return blended


def create_side_by_side_comparison(
    registered_source: np.ndarray,
    reference_img: np.ndarray,
    output_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Create side-by-side comparison of registered source image and reference image.

    Args:
        registered_source: Registered source image.
        reference_img: Target reference image.
        output_path: Path to save comparison image.

    Returns:
        np.ndarray: Combined side-by-side image.
    """
    src_bgr = ensure_bgr(registered_source)
    ref_bgr = ensure_bgr(reference_img)

    if src_bgr.shape != ref_bgr.shape:
        src_bgr = cv2.resize(src_bgr, (ref_bgr.shape[1], ref_bgr.shape[0]))

    # Add text labels on each panel
    cv2.putText(
        src_bgr,
        "REGISTERED SOURCE IMAGE",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        ref_bgr,
        "REFERENCE IMAGE",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    combined = np.hstack([src_bgr, ref_bgr])

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), combined)

    return combined


if __name__ == "__main__":
    from src.preprocessing import preprocess_image
    from src.features import extract_features_pair
    from src.matching import match_features, extract_matched_points
    from src.geometry import estimate_homography, warp_source_to_reference

    print("Testing visualization module...")
    src_path = Path("data/raw/image2.png")
    ref_path = Path("data/raw/image1.png")

    if src_path.exists() and ref_path.exists():
        src_img = preprocess_image(src_path)
        ref_img = preprocess_image(ref_path)

        kp_src, desc_src, kp_ref, desc_ref = extract_features_pair(src_img, ref_img)
        raw_m, good_m = match_features(desc_src, desc_ref)
        src_pts, ref_pts = extract_matched_points(kp_src, kp_ref, good_m)
        H, inlier_mask, _, _ = estimate_homography(src_pts, ref_pts)

        if H is not None:
            registered = warp_source_to_reference(src_img, H, ref_img.shape)

            matches_path = Path("results/matches.png")
            overlay_path = Path("results/overlay.png")
            comp_path = Path("results/comparison.png")

            draw_correspondences(src_img, kp_src, ref_img, kp_ref, good_m, inlier_mask, output_path=matches_path)
            create_overlay(registered, ref_img, alpha=0.5, output_path=overlay_path)
            create_side_by_side_comparison(registered, ref_img, output_path=comp_path)

            print(f"Generated:")
            print(f"  {matches_path}")
            print(f"  {overlay_path}")
            print(f"  {comp_path}")
    else:
        print("Test images not found.")


"""Main CLI entry point for Lunar Image Registration (SIH26166 Baseline Prototype).

Orchestrates the complete baseline pipeline:
Image Loading -> Preprocessing -> SIFT Feature Extraction ->
Lowe's Ratio Matching -> RANSAC Homography -> Perspective Warping ->
Evaluation Metrics -> Visualization Artifacts.
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np

from src.preprocessing import load_image, preprocess_image, save_processed_image
from src.features import extract_features_pair
from src.matching import match_features, extract_matched_points
from src.geometry import estimate_homography, warp_source_to_reference
from src.evaluation import evaluate_registration
from src.visualization import (
    draw_correspondences,
    create_overlay,
    create_side_by_side_comparison,
)


def get_image_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """Obtain and validate source and reference image paths from CLI or interactive prompt."""
    if args.source:
        src_str = args.source.strip()
    else:
        src_str = input("Enter source image path: ").strip()

    if not src_str:
        # Fallback default for fast development
        default_src = Path("data/raw/image2.png")
        if default_src.exists():
            print(f"Using default source image: {default_src}")
            src_str = str(default_src)

    if args.reference:
        ref_str = args.reference.strip()
    else:
        ref_str = input("Enter reference image path: ").strip()

    if not ref_str:
        # Fallback default for fast development
        default_ref = Path("data/raw/image1.png")
        if default_ref.exists():
            print(f"Using default reference image: {default_ref}")
            ref_str = str(default_ref)

    src_path = Path(src_str)
    ref_path = Path(ref_str)

    return src_path, ref_path


def run_pipeline(
    src_path: Path,
    ref_path: Path,
    results_dir: Path = Path("results"),
    n_features: int = 5000,
    ratio_threshold: float = 0.7,
    ransac_threshold: float = 3.0,
) -> int:
    """Execute the lunar image registration pipeline."""
    print("========================================")
    print(" LUNAR IMAGE REGISTRATION")
    print("========================================")
    print()
    print(f"Source image      : {src_path.name}")
    print(f"Reference image   : {ref_path.name}")
    print()

    # --- STEP 1 & 2: LOADING & PREPROCESSING ---
    print("--- PREPROCESSING ---")
    try:
        raw_src = load_image(src_path)
        raw_ref = load_image(ref_path)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    preprocessed_src = preprocess_image(raw_src)
    preprocessed_ref = preprocess_image(raw_ref)

    # Save preprocessed intermediates for debugging
    proc_dir = Path("data/processed")
    proc_dir.mkdir(parents=True, exist_ok=True)
    save_processed_image(preprocessed_src, proc_dir / f"proc_{src_path.name}")
    save_processed_image(preprocessed_ref, proc_dir / f"proc_{ref_path.name}")

    print("Images loaded successfully.")
    print()

    # --- STEP 3: FEATURE EXTRACTION ---
    print("--- FEATURE EXTRACTION ---")
    kp_src, desc_src, kp_ref, desc_ref = extract_features_pair(
        preprocessed_src, preprocessed_ref, n_features=n_features
    )
    print(f"Source keypoints     : {len(kp_src)}")
    print(f"Reference keypoints  : {len(kp_ref)}")
    print()

    if desc_src is None or desc_ref is None or len(kp_src) < 4 or len(kp_ref) < 4:
        print("Error: Insufficient keypoints detected for correspondence.", file=sys.stderr)
        return 1

    # --- STEP 4: FEATURE MATCHING ---
    print("--- FEATURE MATCHING ---")
    raw_matches, good_matches = match_features(
        desc_src, desc_ref, ratio_threshold=ratio_threshold, matcher_type="flann"
    )
    print(f"Raw matches           : {len(raw_matches)}")
    print(f"Good matches          : {len(good_matches)}")
    print()

    if len(good_matches) < 4:
        print("Error: Fewer than 4 good matches found. Cannot compute transformation.", file=sys.stderr)
        return 1

    # Extract matched coordinates
    src_pts, ref_pts = extract_matched_points(kp_src, kp_ref, good_matches)

    # --- STEP 6: RANSAC HOMOGRAPHY ---
    print("--- RANSAC ---")
    H, inlier_mask, _, _ = estimate_homography(
        src_pts, ref_pts, reproj_threshold=ransac_threshold
    )

    if H is None or inlier_mask is None:
        print("Error: RANSAC homography estimation failed.", file=sys.stderr)
        return 1

    inliers_count = int(np.sum(inlier_mask))
    inlier_ratio = (inliers_count / len(good_matches) * 100.0) if len(good_matches) > 0 else 0.0

    print(f"Inliers               : {inliers_count}")
    print(f"Inlier ratio          : {inlier_ratio:.2f}%")
    print()

    # --- STEP 7: IMAGE REGISTRATION ---
    print("--- REGISTRATION ---")
    registered_src = warp_source_to_reference(
        preprocessed_src, H, target_shape=preprocessed_ref.shape
    )
    print("Homography estimated.")
    print("Image registered successfully.")
    print()

    # --- STEP 9: EVALUATION ---
    metrics = evaluate_registration(
        raw_matches_count=len(raw_matches),
        good_matches_count=len(good_matches),
        inlier_mask=inlier_mask,
        src_pts=src_pts,
        ref_pts=ref_pts,
        H=H,
        has_ground_truth=False,
    )

    # --- STEP 5 & 8: OUTPUT VISUALIZATIONS ---
    results_dir.mkdir(parents=True, exist_ok=True)
    matches_file = results_dir / "matches.png"
    registered_file = results_dir / "registered.png"
    overlay_file = results_dir / "overlay.png"
    comparison_file = results_dir / "comparison.png"

    # Save registered image
    cv2.imwrite(str(registered_file), registered_src)

    # Save match visualization
    draw_correspondences(
        preprocessed_src,
        kp_src,
        preprocessed_ref,
        kp_ref,
        good_matches,
        inlier_mask=inlier_mask,
        output_path=matches_file,
    )

    # Save overlay visualization
    create_overlay(
        registered_src,
        preprocessed_ref,
        alpha=0.5,
        output_path=overlay_file,
    )

    # Save side-by-side comparison
    create_side_by_side_comparison(
        registered_src,
        preprocessed_ref,
        output_path=comparison_file,
    )

    print("--- OUTPUT ---")
    print(f"Matches visualization : {matches_file.as_posix()}")
    print(f"Registered image      : {registered_file.as_posix()}")
    print(f"Overlay               : {overlay_file.as_posix()}")
    print(f"Comparison            : {comparison_file.as_posix()}")
    print()
    if metrics["reprojection_error_rmse_px"] is not None:
        print(f"Reprojection RMSE     : {metrics['reprojection_error_rmse_px']:.3f} px (RANSAC inliers)")
        print(f"Ground Truth Status   : {metrics['ground_truth_status']}")
        print()

    print("========================================")
    print(" PROTOTYPE COMPLETE")
    print("========================================")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Lunar Image Registration Baseline Prototype (SIH26166)"
    )
    parser.add_argument(
        "--source", "-s", type=str, default=None, help="Path to source lunar image"
    )
    parser.add_argument(
        "--reference", "-r", type=str, default=None, help="Path to reference lunar image"
    )
    parser.add_argument(
        "--features", type=int, default=5000, help="Max SIFT features (default: 5000)"
    )
    parser.add_argument(
        "--ratio", type=float, default=0.7, help="Lowe's ratio test threshold (default: 0.7)"
    )
    parser.add_argument(
        "--ransac-thresh", type=float, default=3.0, help="RANSAC reprojection threshold (default: 3.0)"
    )
    args = parser.parse_args()

    try:
        src_path, ref_path = get_image_paths(args)
    except (EOFError, KeyboardInterrupt):
        print("\nOperation cancelled by user.")
        return 1

    return run_pipeline(
        src_path=src_path,
        ref_path=ref_path,
        n_features=args.features,
        ratio_threshold=args.ratio,
        ransac_threshold=args.ransac_thresh,
    )


if __name__ == "__main__":
    sys.exit(main())


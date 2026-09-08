"""Evaluation and metrics module for Lunar Image Registration.

Computes correspondence statistics, inlier ratios, and geometrically rigorous
reprojection errors. Clearly differentiates between inlier reprojection RMSE
and physical ground-truth registration RMSE.
"""

from typing import Dict, Any, Optional
import numpy as np


def compute_reprojection_errors(
    src_pts: np.ndarray,
    ref_pts: np.ndarray,
    H: np.ndarray,
    inlier_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute Euclidean reprojection errors between transformed source points and reference points.

    Formula:
        P_hat = H * [x_src, y_src, 1]^T
        e_i = || P_hat_i - P_ref_i ||_2

    Args:
        src_pts: Source points array of shape (N, 1, 2) or (N, 2).
        ref_pts: Reference points array of shape (N, 1, 2) or (N, 2).
        H: 3x3 estimated homography matrix.
        inlier_mask: Optional boolean or uint8 mask (N,) or (N, 1) selecting inliers only.

    Returns:
        np.ndarray: 1D array of Euclidean reprojection errors in pixels.
    """
    if H is None or len(src_pts) == 0:
        return np.array([], dtype=np.float32)

    src = np.float32(src_pts).reshape(-1, 2)
    ref = np.float32(ref_pts).reshape(-1, 2)

    if inlier_mask is not None:
        mask = inlier_mask.ravel().astype(bool)
        src = src[mask]
        ref = ref[mask]

    if len(src) == 0:
        return np.array([], dtype=np.float32)

    # Homogeneous coordinates (N, 3)
    src_homo = np.hstack([src, np.ones((len(src), 1), dtype=np.float32)])

    # Transformed coordinates (N, 3)
    transformed_homo = (H @ src_homo.T).T

    # Normalize by third coordinate (w)
    eps = 1e-9
    w = transformed_homo[:, 2:3]
    w = np.where(np.abs(w) < eps, eps, w)
    transformed_pts = transformed_homo[:, :2] / w

    # Euclidean distance
    errors = np.linalg.norm(transformed_pts - ref, axis=1)
    return errors


def evaluate_registration(
    raw_matches_count: int,
    good_matches_count: int,
    inlier_mask: Optional[np.ndarray],
    src_pts: np.ndarray,
    ref_pts: np.ndarray,
    H: Optional[np.ndarray],
    has_ground_truth: bool = False,
    gt_H: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive correspondence and geometric registration metrics.

    Args:
        raw_matches_count: Total raw feature matches before Lowe's ratio test.
        good_matches_count: Filtered feature matches after Lowe's ratio test.
        inlier_mask: Mask of inliers produced by RANSAC.
        src_pts: Extracted source points.
        ref_pts: Extracted reference points.
        H: Estimated 3x3 homography matrix.
        has_ground_truth: Whether true physical ground-truth coordinates/homography exist.
        gt_H: Known ground-truth transformation if available for controlled experiments.

    Returns:
        Dict[str, Any]: Dictionary containing all quantitative metrics.
    """
    if inlier_mask is not None:
        inliers_count = int(np.sum(inlier_mask))
    else:
        inliers_count = 0

    inlier_ratio = (inliers_count / good_matches_count * 100.0) if good_matches_count > 0 else 0.0

    metrics: Dict[str, Any] = {
        "raw_matches": raw_matches_count,
        "good_matches": good_matches_count,
        "inliers": inliers_count,
        "inlier_ratio": inlier_ratio,
        "reprojection_error_mean_px": None,
        "reprojection_error_rmse_px": None,
        "ground_truth_status": (
            "Available" if has_ground_truth else "Ground-truth RMSE cannot be reliably calculated for this image pair."
        ),
        "ground_truth_rmse_px": None,
    }

    if H is not None and inliers_count > 0:
        errors = compute_reprojection_errors(src_pts, ref_pts, H, inlier_mask=inlier_mask)
        if len(errors) > 0:
            metrics["reprojection_error_mean_px"] = float(np.mean(errors))
            metrics["reprojection_error_rmse_px"] = float(np.sqrt(np.mean(errors**2)))

    # Compute ground truth RMSE only when true ground-truth transformation is explicitly supplied
    if has_ground_truth and gt_H is not None and inliers_count > 0:
        gt_errors = compute_reprojection_errors(src_pts, ref_pts, gt_H, inlier_mask=inlier_mask)
        if len(gt_errors) > 0:
            metrics["ground_truth_rmse_px"] = float(np.sqrt(np.mean(gt_errors**2)))

    return metrics


def format_metrics_report(metrics: Dict[str, Any]) -> str:
    """Format metrics dictionary into a clean terminal report string."""
    reproj_mean = (
        f"{metrics['reprojection_error_mean_px']:.3f} px"
        if metrics["reprojection_error_mean_px"] is not None
        else "N/A"
    )
    reproj_rmse = (
        f"{metrics['reprojection_error_rmse_px']:.3f} px"
        if metrics["reprojection_error_rmse_px"] is not None
        else "N/A"
    )

    report_lines = [
        f"Raw matches           : {metrics['raw_matches']}",
        f"Good matches          : {metrics['good_matches']}",
        f"Inliers               : {metrics['inliers']}",
        f"Inlier ratio          : {metrics['inlier_ratio']:.2f}%",
        f"Reprojection Mean     : {reproj_mean}",
        f"Reprojection RMSE     : {reproj_rmse}",
        f"Ground Truth Status   : {metrics['ground_truth_status']}",
    ]
    return "\n".join(report_lines)


if __name__ == "__main__":
    from pathlib import Path
    from src.preprocessing import preprocess_image
    from src.features import extract_features_pair
    from src.matching import match_features, extract_matched_points
    from src.geometry import estimate_homography

    print("Testing evaluation module...")
    src_path = Path("data/raw/image2.png")
    ref_path = Path("data/raw/image1.png")

    if src_path.exists() and ref_path.exists():
        src_img = preprocess_image(src_path)
        ref_img = preprocess_image(ref_path)

        kp_src, desc_src, kp_ref, desc_ref = extract_features_pair(src_img, ref_img)
        raw_m, good_m = match_features(desc_src, desc_ref, ratio_threshold=0.7)
        src_pts, ref_pts = extract_matched_points(kp_src, kp_ref, good_m)
        H, inlier_mask, _, _ = estimate_homography(src_pts, ref_pts, reproj_threshold=3.0)

        metrics = evaluate_registration(
            raw_matches_count=len(raw_m),
            good_matches_count=len(good_m),
            inlier_mask=inlier_mask,
            src_pts=src_pts,
            ref_pts=ref_pts,
            H=H,
            has_ground_truth=False,
        )

        print("\n--- EVALUATION REPORT ---")
        print(format_metrics_report(metrics))
    else:
        print("Test images not found.")


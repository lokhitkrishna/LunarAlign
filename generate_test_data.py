"""Generate synthetic lunar surface images with crater features for testing.

This script creates two test images:
- data/raw/image1.png (Reference image)
- data/raw/image2.png (Source image: rotated, translated, with modified lighting)
"""

from pathlib import Path
import cv2
import numpy as np


def generate_lunar_terrain(width: int = 800, height: int = 800, seed: int = 42) -> np.ndarray:
    """Generate a realistic synthetic lunar crater terrain."""
    rng = np.random.default_rng(seed)

    # 1. Base regolith terrain with multi-scale noise
    terrain = np.full((height, width), 120.0, dtype=np.float32)

    # Add coarse noise
    coarse_noise = rng.normal(0, 15, (height // 8, width // 8)).astype(np.float32)
    coarse_noise = cv2.resize(coarse_noise, (width, height), interpolation=cv2.INTER_CUBIC)
    terrain += coarse_noise

    # Add fine regolith texture
    fine_noise = rng.normal(0, 8, (height, width)).astype(np.float32)
    terrain += fine_noise

    # 2. Add realistic impact craters of various sizes
    # Crater list: (center_x, center_y, radius, depth)
    crater_configs = [
        # Large primary craters
        (250, 250, 90, 45),
        (550, 300, 110, 50),
        (350, 600, 80, 40),
        (650, 650, 70, 35),
        (150, 550, 60, 30),
        # Medium craters
        (420, 180, 45, 25),
        (180, 380, 35, 20),
        (480, 450, 50, 28),
        (280, 400, 30, 18),
        (600, 150, 40, 22),
        (120, 180, 35, 18),
        (500, 620, 38, 20),
        # Small crater field
    ]

    # Add 40 random small craterlets
    for _ in range(40):
        cx = int(rng.integers(50, width - 50))
        cy = int(rng.integers(50, height - 50))
        rad = int(rng.integers(8, 25))
        dep = int(rng.integers(8, 18))
        crater_configs.append((cx, cy, rad, dep))

    y_coords, x_coords = np.indices((height, width))

    for cx, cy, radius, depth in crater_configs:
        dist_sq = (x_coords - cx) ** 2 + (y_coords - cy) ** 2
        dist = np.sqrt(dist_sq)

        # Crater interior bowl: depression
        inside = dist < radius
        bowl = -depth * np.cos((dist / radius) * (np.pi / 2))
        terrain[inside] += bowl[inside]

        # Crater raised rim & ejecta blanket (just outside radius)
        rim_width = radius * 0.35
        rim_mask = (dist >= radius) & (dist < radius + rim_width)
        rim_height = depth * 0.4 * np.sin(((dist - radius) / rim_width) * np.pi)
        terrain[rim_mask] += rim_height[rim_mask]

        # Sunlight angle simulation: bright rim on one side, shadow on opposite
        # Sun vector from top-left (-1, -1)
        sun_dx, sun_dy = 0.7071, 0.7071
        nx = (x_coords - cx) / (radius + 1e-5)
        ny = (y_coords - cy) / (radius + 1e-5)
        sun_dot = nx * sun_dx + ny * sun_dy
        shadow_rim = sun_dot * (depth * 0.4)
        terrain[inside | rim_mask] += (shadow_rim * (1.0 - dist / (radius + rim_width)))[inside | rim_mask]

    # Smooth slightly to simulate physical regolith erosion
    terrain = cv2.GaussianBlur(terrain, (3, 3), 0)

    # Normalize to 0-255 uint8
    terrain = np.clip(terrain, 0, 255).astype(np.uint8)
    return terrain


def main():
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Reference Image (image1.png)
    ref_terrain = generate_lunar_terrain(width=800, height=800, seed=101)

    # Add global illumination gradient across reference image (Sun angle)
    y, x = np.indices((800, 800))
    sun_grad_ref = ((x + y) / 1600.0 * 40).astype(np.uint8)
    ref_img = cv2.add(ref_terrain, sun_grad_ref)

    # Source Image (image2.png): apply ground-truth rotation + translation + scaling
    # Center of rotation
    center = (400, 400)
    angle = 6.0       # 6 degree rotation
    scale = 0.98      # slight scale change
    tx, ty = 25.0, -18.0  # translation in pixels

    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    # Warp the reference terrain to create the source view
    src_img = cv2.warpAffine(ref_terrain, M, (800, 800), borderMode=cv2.BORDER_REFLECT)

    # Apply a different illumination angle gradient to simulate varying sun angles
    sun_grad_src = (((800 - x) + y) / 1600.0 * 45).astype(np.uint8)
    src_img = cv2.add(src_img, sun_grad_src)

    # Save both images
    ref_path = raw_dir / "image1.png"
    src_path = raw_dir / "image2.png"

    cv2.imwrite(str(ref_path), ref_img)
    cv2.imwrite(str(src_path), src_img)

    print(f"Sample lunar images created successfully:")
    print(f"  Reference image: {ref_path} (800x800)")
    print(f"  Source image   : {src_path} (800x800)")


if __name__ == "__main__":
    main()

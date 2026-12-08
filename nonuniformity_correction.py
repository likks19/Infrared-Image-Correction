"""
Nonuniformity Correction (NUC) for Infrared Focal Plane Linear Array Scan Images
Based on: "A Nonuniformity Correction Method Based on 1D Guided Filtering and
Linear Fitting for High-Resolution Infrared Scan Images" (Li et al., Appl. Sci. 2023)

Pipeline:
  1. Extract a horizontal strip I_p from the raw frame
  2. 1D column guided filter (self-guided, large eps) → I_u  (vertical smooth, Eqs 6–7)
  3. I_n = I_p − I_u                                  → high-freq + stripe noise (Eq. 8)
  4. 1D row guided filter on I_n, guided by I_u        → I_s (stripe estimate)
  5. I_q = I_p − I_s                                  → corrected strip (Eq. 9)
  6. Per-row least-squares:  I_q(i,:) ~ a(i)·I_p(i,:) + b(i)  (Eqs 10–11)
  7. Apply to full frame:    Î(i,j) = a(i)·I_p(i,j) + b(i)    (Eq. 12)

Usage:
    python nonuniformity_correction.py raw.png corrected.png
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
import cv2


# ──────────────────────────────────────────────────────────────
# 1D Guided Filter  (Equations 3–5)
# ──────────────────────────────────────────────────────────────

def guided_filter_1d(guide: np.ndarray, src: np.ndarray,
                     radius: int, eps: float, axis: int) -> np.ndarray:
    """
    1D guided filter along `axis`  (axis=0 → vertical, axis=1 → horizontal).

    Equations (3)–(5):
        a_k = Cov(guide, src) / (Var(guide) + eps)
        b_k = mean(src) − a_k · mean(guide)
        out = mean(a_k) · guide + mean(b_k)

    eps controls smoothing strength:
      - Large eps  →  heavy smoothing  (a_k → 0,  out → local mean)
      - Small eps  →  edge-preserving  (a_k → 1,  out ≈ input)
    """
    def box(x):
        return uniform_filter1d(x.astype(np.float64),
                                size=2 * radius + 1, axis=axis, mode='reflect')

    g, p = guide.astype(np.float64), src.astype(np.float64)

    mean_g = box(g)
    mean_p = box(p)
    cov_gp = box(g * p) - mean_g * mean_p
    var_g  = box(g * g) - mean_g ** 2

    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g

    return box(a) * g + box(b)


# ──────────────────────────────────────────────────────────────
# Stage 1 – Two-pass guided-filter NUC on a strip  (Section 2.1)
# ──────────────────────────────────────────────────────────────

def correct_strip(I_p: np.ndarray,
                  col_radius: int = 64,
                  row_radius: int | None = None) -> np.ndarray:
    """
    Apply two-pass guided-filter nonuniformity correction to strip I_p.

    Column filter uses large eps (= 5 × image variance) to aggressively
    smooth out the horizontal stripe pattern in the vertical direction.
    Row filter uses eps ≈ 0 so it reduces to a simple row mean — capturing
    the per-row stripe level from the residual I_n.

    Returns I_q: corrected strip, same shape as I_p.
    """
    I_p = I_p.astype(np.float64)
    W   = I_p.shape[1]

    if row_radius is None:
        row_radius = W // 2

    var     = float(np.var(I_p))
    eps_col = 5.0 * var          # large → strong vertical smoothing (removes stripes)
    eps_row = 1e-6               # tiny  → row-mean behaviour (captures stripe per row)

    # Step 1: smooth vertically to separate scene from stripe  (Eqs 6–7)
    I_u = guided_filter_1d(I_p, I_p, radius=col_radius, eps=eps_col, axis=0)

    # Step 2: isolate stripe noise  (Eq. 8)
    I_n = I_p - I_u

    # Step 3: estimate per-row stripe amplitude via row guided filter  
    I_s = guided_filter_1d(I_u, I_n, radius=row_radius, eps=eps_row, axis=1)

    # Step 4: corrected strip  (Eq. 9)
    return I_p - I_s


# ──────────────────────────────────────────────────────────────
# Stage 2 – Per-row linear regression  (Equations 10–11)
# ──────────────────────────────────────────────────────────────

def compute_linear_coefficients(I_p: np.ndarray,
                                 I_q: np.ndarray
                                 ) -> tuple[np.ndarray, np.ndarray]:
    """
    For each row i, fit  I_q(i,:) = a(i) · I_p(i,:) + b(i)  by least squares.

    Closed-form solution (Eqs 10–11):
        a(i) = [Σ_j I_q·I_p − (Σ_j I_p)(Σ_j I_q)/W] / [Σ_j I_p² − (Σ_j I_p)²/W]
        b(i) = [Σ_j I_q − a(i) Σ_j I_p] / W

    Returns arrays a, b of shape [num_rows].
    """
    W      = I_p.shape[1]
    sum_p  = I_p.sum(axis=1)
    sum_q  = I_q.sum(axis=1)
    sum_pp = (I_p ** 2).sum(axis=1)
    sum_qp = (I_q * I_p).sum(axis=1)

    denom = sum_pp - sum_p ** 2 / W
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)  # guard flat rows

    a = (sum_qp - sum_p * sum_q / W) / denom              # Eq. (10)
    b = (sum_q  - a * sum_p) / W                          # Eq. (11)
    return a, b


# ──────────────────────────────────────────────────────────────
# Stage 3 – Apply correction to the full frame  (Equation 12)
# ──────────────────────────────────────────────────────────────

def apply_correction(I_full: np.ndarray,
                     a: np.ndarray, b: np.ndarray,
                     strip_start: int) -> np.ndarray:
    """
    Apply per-row linear correction:  Î(i,j) = a(i) · I_p(i,j) + b(i)  (Eq. 12)

    Rows outside the strip keep a=1, b=0 (pass-through).
    """
    H      = I_full.shape[0]
    a_full = np.ones(H,  dtype=np.float64)
    b_full = np.zeros(H, dtype=np.float64)

    strip_end                    = strip_start + len(a)
    a_full[strip_start:strip_end] = a
    b_full[strip_start:strip_end] = b

    return a_full[:, None] * I_full.astype(np.float64) + b_full[:, None]


# ──────────────────────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────────────────────

def nonuniformity_correction(image: np.ndarray,
                              strip_start:  int | None = None,
                              strip_height: int = 150,
                              col_radius:   int = 64,
                              row_radius:   int | None = None) -> np.ndarray:
    """
    Full NUC pipeline for a raw infrared greyscale image.

    Args:
        image:        2-D greyscale array (uint8, uint16, or float)
        strip_start:  First row of the extracted strip (default: image centre)
        strip_height: Number of rows in the strip
        col_radius:   Vertical guided filter half-window  (paper: ~H/2)
        row_radius:   Horizontal guided filter half-window (default: W/2)

    Returns:
        Corrected image as float64 array, same shape as input.
    """
    H, W = image.shape

    if strip_start is None:
        strip_start = max(0, H // 2 - strip_height // 2)
    strip_end = min(H, strip_start + strip_height)

    I_p       = image[strip_start:strip_end, :].astype(np.float64)
    I_q       = correct_strip(I_p, col_radius=col_radius, row_radius=row_radius)
    a, b      = compute_linear_coefficients(I_p, I_q)
    corrected = apply_correction(image.astype(np.float64), a, b, strip_start)

    return corrected


# ──────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python nonuniformity_correction.py <input.png> <output.png>")
        print("       [strip_height=150] [col_radius=64] [row_radius=<W/2>]")
        sys.exit(1)

    kwargs = {}
    for arg in sys.argv[3:]:
        k, v = arg.split("=")
        kwargs[k] = int(v)

    img = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot open: {sys.argv[1]}")

    print(f"Input: {sys.argv[1]}  ({img.shape[0]}×{img.shape[1]})")
    corrected = nonuniformity_correction(img, **kwargs)
    out = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(sys.argv[2], out)
    print(f"Saved: {sys.argv[2]}")


# ──────────────────────────────────────────────────────────────
# Utility: Pixel-level inspection, resolution check, memory estimate
# ──────────────────────────────────────────────────────────────

def inspect_pixels(original: np.ndarray, corrected: np.ndarray,
                   rows: list[int] | None = None,
                   cols: list[int] | None = None):
    """
    Print pixel-by-pixel before/after values at selected positions.

    Args:
        original:  Raw input image
        corrected: Corrected output image
        rows:      List of row indices to inspect (default: 5 evenly spaced)
        cols:      List of col indices to inspect (default: 5 evenly spaced)
    """
    H, W = original.shape

    if rows is None:
        rows = [int(i) for i in np.linspace(0, H - 1, 5)]
    if cols is None:
        cols = [int(i) for i in np.linspace(0, W - 1, 5)]

    print("=" * 60)
    print(f"PIXEL INSPECTION  (image size: {H}×{W})")
    print("=" * 60)
    print(f"{'Position':<18} {'Before':>8} {'After':>8} {'Change':>8}")
    print("-" * 60)

    for r in rows:
        for c in cols:
            before = float(original[r, c])
            after  = float(corrected[r, c])
            change = after - before
            print(f"row={r:<4} col={c:<4}     {before:>8.1f} {after:>8.1f} {change:>+8.1f}")
        print()

    print("=" * 60)


def check_resolution(image: np.ndarray):
    """
    Print resolution info and memory estimate for the image.
    Also warns if the noise pattern looks like dots rather than stripes.
    """
    H, W   = image.shape
    dtype  = image.dtype
    bytes_per_pixel = image.itemsize

    # Memory for the image itself
    img_mb = (H * W * bytes_per_pixel) / (1024 ** 2)

    # Peak memory during processing (we hold ~6 float64 copies internally)
    peak_mb = H * W * 8 * 6 / (1024 ** 2)   # float64 = 8 bytes

    print("=" * 60)
    print("RESOLUTION & MEMORY CHECK")
    print("=" * 60)
    print(f"  Image size     : {H} rows × {W} cols")
    print(f"  Total pixels   : {H * W:,}")
    print(f"  Dtype          : {dtype}")
    print(f"  Image memory   : {img_mb:.2f} MB")
    print(f"  Peak memory    : ~{peak_mb:.1f} MB  (during processing)")
    print()

    # Check if noise looks like dots (salt & pepper) vs stripes
    # Heuristic: compute row-mean std vs overall pixel std
    row_mean_std  = np.std(image.mean(axis=1))   # stripe signal
    overall_std   = np.std(image)
    stripe_ratio  = row_mean_std / (overall_std + 1e-6)

    print("  NOISE TYPE ANALYSIS:")
    print(f"    Row-mean std   : {row_mean_std:.2f}")
    print(f"    Overall std    : {overall_std:.2f}")
    print(f"    Stripe ratio   : {stripe_ratio:.3f}")
    print()

    if stripe_ratio > 0.3:
        print("  ✓ Noise looks like HORIZONTAL STRIPES")
        print("    → This code will work well on this image.")
    else:
        print("  ⚠ Noise looks like DOTS / SALT-AND-PEPPER")
        print("    → This code targets stripe noise, NOT dot noise.")
        print("    → A median filter pre-processing step would be needed.")
    print("=" * 60)

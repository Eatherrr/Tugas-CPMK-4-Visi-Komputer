"""Modul ekstraksi alpha matte menggunakan Closed-Form Matting (Levin et al., 2008).

Menggunakan pymatting sebagai backend utama jika terpasang, dengan fallback
implementasi Matting Laplacian berbasis scipy.sparse agar pipeline tetap bisa
dijalankan dan dipelajari baris per baris saat live demo.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scipy.sparse.linalg


def _compute_matting_laplacian(
    image: np.ndarray,
    consts_map: np.ndarray,
    eps: float = 1e-7,
    win_rad: int = 1,
) -> scipy.sparse.csc_matrix:
    """Menyusun Matting Laplacian L sesuai Levin et al. (2008).

    Untuk setiap jendela lokal 3x3 (win_rad=1) yang mengandung piksel unknown,
    elemen L_{ij} dihitung berdasarkan asumsi color line model lokal.
    """
    h, w, c = image.shape
    win_size = (2 * win_rad + 1) ** 2
    img_size = h * w
    inds_m = np.arange(img_size).reshape(h, w)

    # Cari pusat jendela yang tidak sepenuhnya sudah diketahui (known)
    # Jika seluruh piksel di jendela sudah known, jendela tidak perlu dihitung
    from scipy.ndimage import binary_erosion

    eroded_consts = binary_erosion(consts_map, structure=np.ones((2 * win_rad + 1, 2 * win_rad + 1)))
    valid_centers = ~eroded_consts
    valid_centers[:win_rad, :] = False
    valid_centers[-win_rad:, :] = False
    valid_centers[:, :win_rad] = False
    valid_centers[:, -win_rad:] = False

    ys, xs = np.nonzero(valid_centers)
    n_wins = len(ys)
    if n_wins == 0:
        return scipy.sparse.csc_matrix((img_size, img_size), dtype=np.float64)

    row_inds = np.empty(n_wins * win_size * win_size, dtype=np.int32)
    col_inds = np.empty(n_wins * win_size * win_size, dtype=np.int32)
    vals = np.empty(n_wins * win_size * win_size, dtype=np.float64)

    eye_c = np.eye(c, dtype=np.float64)
    offset = 0
    block = win_size * win_size

    for y, x in zip(ys, xs):
        win_inds = inds_m[y - win_rad : y + win_rad + 1, x - win_rad : x + win_rad + 1].ravel()
        win_img = image[y - win_rad : y + win_rad + 1, x - win_rad : x + win_rad + 1, :].reshape(win_size, c)

        win_mu = np.mean(win_img, axis=0, keepdims=True)
        diff = win_img - win_mu
        win_var = (diff.T @ diff) / win_size + (eps / win_size) * eye_c

        tvals = (1.0 + diff @ np.linalg.solve(win_var, diff.T)) / win_size

        r = np.repeat(win_inds, win_size)
        col = np.tile(win_inds, win_size)

        row_inds[offset : offset + block] = r
        col_inds[offset : offset + block] = col
        vals[offset : offset + block] = tvals.ravel()
        offset += block

    w_mat = scipy.sparse.coo_matrix((vals, (row_inds, col_inds)), shape=(img_size, img_size)).tocsc()
    row_sum = np.asarray(w_mat.sum(axis=1)).ravel()
    laplacian = scipy.sparse.diags(row_sum, format="csc") - w_mat
    return laplacian


def closed_form_matting_scipy(
    image_rgb: np.ndarray,
    trimap: np.ndarray,
    eps: float = 1e-7,
    lam: float = 100.0,
) -> np.ndarray:
    """Implementasi langsung Closed-Form Matting menggunakan scipy.sparse.

    Menyelesaikan sistem linear:
        (L + lam * D_S) * alpha = lam * b_S
    """
    img = image_rgb.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0

    tri = trimap.astype(np.float64)
    if tri.max() > 1.0:
        tri = tri / 255.0

    is_fg = tri > 0.9
    is_bg = tri < 0.1
    consts_map = is_fg | is_bg

    laplacian = _compute_matting_laplacian(img, consts_map, eps=eps, win_rad=1)

    h, w = tri.shape
    n = h * w
    d_s = scipy.sparse.diags(consts_map.astype(np.float64).ravel(), format="csc")
    b_s = is_fg.astype(np.float64).ravel()

    a_mat = laplacian + lam * d_s
    rhs = lam * b_s

    alpha = scipy.sparse.linalg.spsolve(a_mat, rhs)
    alpha = np.clip(alpha.reshape(h, w), 0.0, 1.0)
    return alpha


def estimate_alpha_closed_form(
    image_rgb: np.ndarray,
    trimap: np.ndarray,
    eps: float = 1e-7,
    use_pymatting: bool = False,
) -> tuple[np.ndarray, str]:
    """Estimasi alpha matte memakai Closed-Form Matting.

    Returns:
        (alpha, backend_name) dengan alpha bernilai float64 di rentang [0, 1].
    """
    img = image_rgb.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0

    tri = trimap.astype(np.float64)
    if tri.max() > 1.0:
        tri = tri / 255.0

    if use_pymatting:
        try:
            from pymatting.alpha.estimate_alpha_cf import estimate_alpha_cf

            alpha = estimate_alpha_cf(img, tri, laplacian_kwargs={"epsilon": eps})
            return np.clip(alpha, 0.0, 1.0), "pymatting_cf"
        except ImportError:
            pass

    alpha = closed_form_matting_scipy(img, tri, eps=eps)
    return alpha, "scipy_cf"


def estimate_foreground(
    image_rgb: np.ndarray,
    alpha: np.ndarray,
    use_pymatting: bool = False,
) -> np.ndarray:
    """Estimasi warna foreground murni F agar mengurangi color spill di tepi semi-transparan.

    Jika pymatting tersedia, pakai multilevel foreground estimation.
    Jika tidak, kembalikan gambar asli dalam rentang [0, 1].
    """
    img = image_rgb.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0

    if use_pymatting:
        try:
            from pymatting.foreground.estimate_foreground_ml import estimate_foreground_ml

            fg = estimate_foreground_ml(img, alpha)
            return np.clip(fg, 0.0, 1.0)
        except ImportError:
            pass

    return np.clip(img, 0.0, 1.0)

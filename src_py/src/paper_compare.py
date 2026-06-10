"""Helpers for comparison with the elastocapillarity papers used in the report."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


def neukirch_small_gamma_slope(alpha: float) -> float:
    """Small-Gamma coefficient from Eq. (3.30) of Neukirch et al. (2013).

    Their notation uses theta_Y for the Young-Dupre contact angle.  In this
    project alpha = beta + theta(D), so theta_Y maps to alpha.
    """

    denominator = 3.0 * (alpha - np.sin(alpha) * np.cos(alpha))
    if abs(denominator) < 1.0e-12:
        return np.nan
    return float(np.sin(alpha) ** 3 / denominator)


def neukirch_small_gamma_theta(Gamma: np.ndarray, alpha: float) -> np.ndarray:
    """Linear small-Gamma prediction theta(D) = Gamma f(alpha)."""

    return np.asarray(Gamma, dtype=float) * neukirch_small_gamma_slope(alpha)


def paper_figure3_notes() -> dict[str, str]:
    """Concise metadata and interpretation for report text."""

    return {
        "quantity": "Inclination theta(D) of the beam at the contact point versus nondimensional surface tension.",
        "parameter": "Several prescribed Young-Dupre contact angles theta_Y, corresponding here to alpha = beta + theta(D).",
        "scaling": "The paper uses gamma_tilde = A gamma w / (Y I). With kappa = Y I / w and A = 1, this is the project parameter Gamma = gamma_gl A / kappa.",
        "small_gamma": "Near Gamma = 0, Eq. (3.30) predicts theta(D) = Gamma sin^3(alpha) / [3(alpha - sin(alpha) cos(alpha))] + O(Gamma^2).",
    }


def py_fig4_notes() -> dict[str, str]:
    """Concise metadata for Py et al. PRL Figure 4."""

    return {
        "quantity": "Tip distance delta/L versus drop section area S/L^2 for a fully wetted, contact-pinned elastic rod.",
        "parameter": "The two panels use L/L_EC = 3.4 and L/L_EC = 4, where L_EC = sqrt(kappa/gamma_gl).",
        "scaling": "The corresponding project control parameter is gamma_hat = gamma_gl L^2/kappa = (L/L_EC)^2.",
        "interpretation": "The smaller value shows bending followed by reopening as the drop dries; the larger value reaches nearly complete wrapping.",
    }


def extract_figure4_crop(
    pdf_path: str | Path,
    output_path: str | Path,
    page: int = 3,
    resolution: int = 220,
) -> Path | None:
    """Attempt to render and crop Py et al. Figure 4 from the local PRL PDF."""

    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    if not pdf_path.exists() or shutil.which("pdftoppm") is None:
        return None
    try:
        from PIL import Image
    except Exception:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_prefix = output_path.with_suffix("")
    try:
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(page),
                "-l",
                str(page),
                "-png",
                "-r",
                str(resolution),
                str(pdf_path),
                str(temp_prefix),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        rendered = temp_prefix.with_name(temp_prefix.name + f"-{page}.png")
        if not rendered.exists():
            candidates = sorted(output_path.parent.glob(temp_prefix.name + "*.png"))
            rendered = candidates[0] if candidates else rendered
        image = Image.open(rendered)
        w, h = image.size
        # Figure 4 occupies the lower-right region of PRL page 3.
        crop = image.crop((int(0.53 * w), int(0.49 * h), int(0.94 * w), int(0.84 * h)))
        crop.save(output_path)
        if rendered != output_path and rendered.exists():
            rendered.unlink()
        return output_path
    except Exception:
        return None


def extract_figure3_crop(
    pdf_path: str | Path,
    output_path: str | Path,
    page: int = 8,
    resolution: int = 220,
) -> Path | None:
    """Attempt to render and crop Figure 3 from the local paper PDF.

    The crop is intentionally approximate and is used only as a visual reference.
    If the command-line converter or Pillow is unavailable, the function returns
    None without raising.
    """

    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    if not pdf_path.exists() or shutil.which("pdftoppm") is None:
        return None
    try:
        from PIL import Image
    except Exception:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_prefix = output_path.with_suffix("")
    try:
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(page),
                "-l",
                str(page),
                "-png",
                "-r",
                str(resolution),
                str(pdf_path),
                str(temp_prefix),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        rendered = temp_prefix.with_name(temp_prefix.name + f"-{page}.png")
        if not rendered.exists():
            candidates = sorted(output_path.parent.glob(temp_prefix.name + "*.png"))
            rendered = candidates[0] if candidates else rendered
        image = Image.open(rendered)
        w, h = image.size
        # Figure 3 sits in the lower half of page 8 in the arXiv PDF.
        crop = image.crop((int(0.08 * w), int(0.49 * h), int(0.94 * w), int(0.82 * h)))
        crop.save(output_path)
        if rendered != output_path and rendered.exists():
            rendered.unlink()
        return output_path
    except Exception:
        return None

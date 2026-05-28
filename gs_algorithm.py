"""
gs_algorithm.py

Gerchberg-Saxton (GS) Algorithm
--------------------------------
Input  : Target intensity pattern (object plane)
Output : Phase-Only Hologram (POH) for SLM

Physics basis: Fraunhofer diffraction
  f(x,y) = |FFT{ exp(i*phase) }|²
"""

import numpy as np


def gs_algorithm(target_intensity, n_iter=100, verbose=False):
    """
    Standard Gerchberg-Saxton algorithm.

    Parameters
    ----------
    target_intensity : 2D numpy array
        Desired intensity pattern on the object plane (0~1 normalized).
    n_iter : int
        Number of iterations.
    verbose : bool
        Print error each iteration if True.

    Returns
    -------
    phase : 2D numpy array
        Phase-Only Hologram (POH) for the SLM. Values in [0, 2π].
    recon : 2D numpy array
        Reconstructed intensity on the object plane (0~1 normalized).
    errors : list of float
        MSE between target and reconstruction at each iteration.
    """

    target_amp = np.sqrt(target_intensity.astype(np.float64))

    # ── 1. Random initial phase ──────────────────────────────────────────
    phase = np.random.uniform(0, 2 * np.pi, target_amp.shape)

    errors = []

    for i in range(n_iter):

        # ── 2. Object plane → SLM plane (IFFT) ──────────────────────────
        #    Start from object plane field with target amplitude + current phase
        obj_field = target_amp * np.exp(1j * phase)
        slm_field = np.fft.ifft2(obj_field)

        # ── 3. SLM plane constraint: keep phase, set amplitude = 1 ───────
        slm_phase = np.angle(slm_field)
        slm_field_constrained = np.exp(1j * slm_phase)

        # ── 4. SLM plane → Object plane (FFT) ───────────────────────────
        obj_field_new = np.fft.fft2(slm_field_constrained)

        # ── 5. Object plane constraint: keep phase, set amplitude = target
        phase = np.angle(obj_field_new)
        recon_amp = np.abs(obj_field_new)

        # ── 6. Track error ───────────────────────────────────────────────
        recon_norm = recon_amp / (recon_amp.max() + 1e-12)
        mse = np.mean((recon_norm - target_amp / (target_amp.max() + 1e-12)) ** 2)
        errors.append(float(mse))

        if verbose and (i % 10 == 0 or i == n_iter - 1):
            print(f"  Iter {i+1:4d}/{n_iter}  MSE: {mse:.6f}")

    # ── Final reconstruction ─────────────────────────────────────────────
    final_field = np.fft.fft2(np.exp(1j * slm_phase))
    recon = np.abs(final_field) ** 2
    recon = recon / recon.max()

    # POH: shift phase to [0, 2π]
    poh = slm_phase % (2 * np.pi)

    return poh, recon, errors


def compute_snr(recon, positions, bg_margin=5):
    """
    Compute Signal-to-Noise Ratio (SNR) of the reconstructed tweezer array.
    Same definition as the paper: SNR = I_signal / I_noise

    Parameters
    ----------
    recon      : 2D array, reconstructed intensity (0~1)
    positions  : list of (x, y) trap coordinates
    bg_margin  : pixels away from traps used to estimate noise floor

    Returns
    -------
    snr_db : float, SNR in dB
    """
    if not positions:
        return 0.0

    signal_vals = []
    for (cx, cy) in positions:
        h, w = recon.shape
        x0 = max(0, cx - bg_margin)
        x1 = min(w, cx + bg_margin)
        y0 = max(0, cy - bg_margin)
        y1 = min(h, cy + bg_margin)
        patch = recon[y0:y1, x0:x1]
        if patch.size > 0:
            signal_vals.append(float(patch.max()))

    if not signal_vals:
        return 0.0

    i_signal = np.mean(signal_vals)

    # Noise: median of entire image (background level)
    i_noise = float(np.median(recon))

    if i_noise < 1e-12:
        return 99.0

    snr = i_signal / i_noise
    snr_db = 10 * np.log10(snr + 1e-12)
    return snr_db


def phase_to_8bit(phase):
    """Convert phase [0, 2π] to 8-bit grayscale image (0~255) for SLM."""
    return ((phase / (2 * np.pi)) * 255).astype(np.uint8)

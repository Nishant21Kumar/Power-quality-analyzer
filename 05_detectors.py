import importlib
import numpy as np
import pywt


def rms_detector_quiet(test_signal, fs=5000):

    reference_rms = 2 / np.sqrt(2)
    window_size = int(0.01 * fs)

    moving_rms = np.sqrt(
        np.convolve(
            test_signal**2,
            np.ones(window_size) / window_size,
            mode="valid"
        )
    )

    min_rms = np.min(moving_rms)
    max_rms = np.max(moving_rms)
    rms_range = max_rms - min_rms

    if min_rms < 0.9 * reference_rms:
        return "Sag"

    elif max_rms > 1.1 * reference_rms and rms_range > 0.2:
        return "Swell"

    else:
        return "Normal"


def improved_wavelet_detector(signal):

    # 5-level DWT
    coefficients = pywt.wavedec(
        signal,
        wavelet='db4',
        level=5
    )

    A5, D5, D4, D3, D2, D1 = coefficients

    # Calculate detail energies
    D5_energy = np.sum(D5**2)
    D4_energy = np.sum(D4**2)
    D3_energy = np.sum(D3**2)
    D2_energy = np.sum(D2**2)
    D1_energy = np.sum(D1**2)

    # Classification rules
    if D1_energy > 0.2:
        prediction = "Transient"

    elif D4_energy > 10:
        prediction = "Harmonics"

    elif D5_energy < 85:
        prediction = "Sag"

    elif D5_energy > 100:
        prediction = "Swell"

    else:
        prediction = "Normal"

    print("========== IMPROVED WAVELET DETECTOR ==========")
    print("D5 Energy:", D5_energy)
    print("D4 Energy:", D4_energy)
    print("D3 Energy:", D3_energy)
    print("D2 Energy:", D2_energy)
    print("D1 Energy:", D1_energy)
    print("Predicted Class:", prediction)

    return prediction


def hybrid_detector_mc(test_signal, fs=5000):

    coeffs = pywt.wavedec(test_signal, "db4", level=5)

    A5, D5, D4, D3, D2, D1 = coeffs

    energies = np.array([
        np.sum(D5**2),
        np.sum(D4**2),
        np.sum(D3**2),
        np.sum(D2**2),
        np.sum(D1**2)
    ])

    relative = energies / np.sum(energies)

    D4_relative = relative[1]
    D3_relative = relative[2]

    if D4_relative > 0.08:
        return "Harmonics"

    elif D3_relative > 0.04:
        return "Transient"

    else:
        return rms_detector_quiet(test_signal, fs)

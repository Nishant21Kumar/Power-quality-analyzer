import importlib
import numpy as np
import pandas as pd
import pywt


def dwt_features_one(noisy_signal):
    moving_rms = np.sqrt(
        np.convolve(
            noisy_signal**2,
            np.ones(50)/50,
            mode="valid"
        )
    )

    rms = np.sqrt(np.mean(noisy_signal**2))
    peak = np.max(np.abs(noisy_signal))
    min_rms = np.min(moving_rms)
    max_rms = np.max(moving_rms)

    # Wavelet features
    coeffs = pywt.wavedec(
        noisy_signal, "db4", level=5
    )

    A5, D5, D4, D3, D2, D1 = coeffs

    energies = np.array([
        np.sum(D5**2),
        np.sum(D4**2),
        np.sum(D3**2),
        np.sum(D2**2),
        np.sum(D1**2)
    ])

    relative = energies / np.sum(energies)

    return {
        "RMS": rms,
        "Peak": peak,
        "Minimum Moving RMS": min_rms,
        "Maximum Moving RMS": max_rms,
        "D5 Relative": relative[0],
        "D4 Relative": relative[1],
        "D3 Relative": relative[2],
        "D2 Relative": relative[3],
        "D1 Relative": relative[4]
    }


def swt_features_one(noisy_signal):
    moving_rms = np.sqrt(
        np.convolve(
            noisy_signal**2,
            np.ones(50)/50,
            mode="valid"
        )
    )

    rms = np.sqrt(np.mean(noisy_signal**2))
    peak = np.max(np.abs(noisy_signal))
    min_rms = np.min(moving_rms)
    max_rms = np.max(moving_rms)

    # Padding for SWT
    required_length = int(
        np.ceil(len(noisy_signal)/32)*32
    )

    padded_signal = np.pad(
        noisy_signal,
        (0, required_length-len(noisy_signal)),
        mode="symmetric"
    )

    # 5-level SWT
    swt_coeffs = pywt.swt(
        padded_signal, "db4", level=5
    )

    # Detail energies D5 to D1
    energies = np.array([
        np.sum(swt_coeffs[0][1]**2),
        np.sum(swt_coeffs[1][1]**2),
        np.sum(swt_coeffs[2][1]**2),
        np.sum(swt_coeffs[3][1]**2),
        np.sum(swt_coeffs[4][1]**2)
    ])

    relative = energies / np.sum(energies)

    return {
        "RMS": rms,
        "Peak": peak,
        "Minimum Moving RMS": min_rms,
        "Maximum Moving RMS": max_rms,
        "D5 Relative": relative[0],
        "D4 Relative": relative[1],
        "D3 Relative": relative[2],
        "D2 Relative": relative[3],
        "D1 Relative": relative[4]
    }


def build_dwt_dataset(signals):
    classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
    snr_levels = [30, 20, 10, 5, 0]
    combined_features = []
    rng_features = np.random.default_rng(123)

    for snr in snr_levels:

        for disturbance in classes:

            clean_signal = signals[disturbance]
            signal_power = np.mean(clean_signal**2)
            noise_power = signal_power / (10**(snr/10))

            for trial in range(100):

                noise = rng_features.normal(
                    0, np.sqrt(noise_power), len(clean_signal)
                )

                noisy_signal = clean_signal + noise

                # RMS features
                moving_rms = np.sqrt(
                    np.convolve(
                        noisy_signal**2,
                        np.ones(50)/50,
                        mode="valid"
                    )
                )

                rms = np.sqrt(np.mean(noisy_signal**2))
                peak = np.max(np.abs(noisy_signal))
                min_rms = np.min(moving_rms)
                max_rms = np.max(moving_rms)

                # Wavelet features
                coeffs = pywt.wavedec(
                    noisy_signal, "db4", level=5
                )

                A5, D5, D4, D3, D2, D1 = coeffs

                energies = np.array([
                    np.sum(D5**2),
                    np.sum(D4**2),
                    np.sum(D3**2),
                    np.sum(D2**2),
                    np.sum(D1**2)
                ])

                relative = energies / np.sum(energies)

                combined_features.append({
                    "SNR": snr,
                    "Class": disturbance,
                    "RMS": rms,
                    "Peak": peak,
                    "Minimum Moving RMS": min_rms,
                    "Maximum Moving RMS": max_rms,
                    "D5 Relative": relative[0],
                    "D4 Relative": relative[1],
                    "D3 Relative": relative[2],
                    "D2 Relative": relative[3],
                    "D1 Relative": relative[4]
                })
    return pd.DataFrame(combined_features)


def build_swt_dataset(signals):
    classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
    snr_levels = [30, 20, 10, 5, 0]
    rng_swt = np.random.default_rng(123)
    swt_features = []

    for snr in snr_levels:

        for disturbance in classes:

            clean_signal = signals[disturbance]
            signal_power = np.mean(clean_signal**2)
            noise_power = signal_power / (10**(snr/10))

            for trial in range(100):

                noise = rng_swt.normal(
                    0, np.sqrt(noise_power), len(clean_signal)
                )

                noisy_signal = clean_signal + noise

                # RMS features
                moving_rms = np.sqrt(
                    np.convolve(
                        noisy_signal**2,
                        np.ones(50)/50,
                        mode="valid"
                    )
                )

                rms = np.sqrt(np.mean(noisy_signal**2))
                peak = np.max(np.abs(noisy_signal))
                min_rms = np.min(moving_rms)
                max_rms = np.max(moving_rms)

                # Padding for SWT
                required_length = int(
                    np.ceil(len(noisy_signal)/32)*32
                )

                padded_signal = np.pad(
                    noisy_signal,
                    (0, required_length-len(noisy_signal)),
                    mode="symmetric"
                )

                # 5-level SWT
                swt_coeffs = pywt.swt(
                    padded_signal, "db4", level=5
                )

                # Detail energies D5 to D1
                energies = np.array([
                    np.sum(swt_coeffs[0][1]**2),
                    np.sum(swt_coeffs[1][1]**2),
                    np.sum(swt_coeffs[2][1]**2),
                    np.sum(swt_coeffs[3][1]**2),
                    np.sum(swt_coeffs[4][1]**2)
                ])

                relative = energies / np.sum(energies)

                swt_features.append({
                    "SNR": snr,
                    "Class": disturbance,
                    "RMS": rms,
                    "Peak": peak,
                    "Minimum Moving RMS": min_rms,
                    "Maximum Moving RMS": max_rms,
                    "D5 Relative": relative[0],
                    "D4 Relative": relative[1],
                    "D3 Relative": relative[2],
                    "D2 Relative": relative[3],
                    "D1 Relative": relative[4]
                })
    return pd.DataFrame(swt_features)

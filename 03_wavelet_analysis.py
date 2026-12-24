import importlib
import numpy as np
import pywt


def dwt_decompose(test_signal):
    coefficients = pywt.wavedec(
        test_signal,
        wavelet='db4',
        level=5
    )
    return coefficients  # [A5, D5, D4, D3, D2, D1]


def swt_decompose(test_signal):
    level = 5
    required_length = int(np.ceil(len(test_signal) / (2**level))) * (2**level)

    # Pad signal if required
    padded_signal = np.pad(
        test_signal,
        (0, required_length - len(test_signal)),
        mode='symmetric'
    )

    # Apply 5-level Stationary Wavelet Transform
    swt_coefficients = pywt.swt(
        padded_signal,
        wavelet='db4',
        level=level
    )
    return padded_signal, swt_coefficients  # level 5 first

import importlib
import numpy as np


def fft_spectrum(signal, fs=5000):
    spectrum = np.abs(np.fft.rfft(signal)) * 2 / len(signal)
    frequencies = np.fft.rfftfreq(len(signal), d=1/fs)
    return frequencies, spectrum

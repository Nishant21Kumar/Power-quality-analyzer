import importlib
import numpy as np

fs = 5000
duration = 0.1


def make_signals():
    """The five notebook signals (cells 7, 12, 16, 22)."""
    A = 2
    f = 50
    t = np.arange(0, duration, 1/fs)
    x_normal = A * np.sin(2 * np.pi * f * t)
    x_harmonic = (
        A * np.sin(2 * np.pi * f * t)
        + 0.5 * np.sin(2 * np.pi * 3 * f * t)
    )
    x_transient = x_normal.copy()

    # Introduce a short disturbance
    transient_region = (t >= 0.05) & (t < 0.051)
    x_transient[transient_region] += 2
    x_sag = x_normal.copy()

    # Define the sag interval: 0.04 s to 0.06 s
    sag_region = (t >= 0.04) & (t <= 0.06)

    # Reduce the signal amplitude by 50% during the sag
    x_sag[sag_region] = 0.5 * x_sag[sag_region]
    x_swell = x_normal.copy()

    swell_region = (t >= 0.04) & (t <= 0.06)

    x_swell[swell_region] = 1.5 * x_swell[swell_region]
    signals = {
        "Normal": x_normal,
        "Sag": x_sag,
        "Swell": x_swell,
        "Harmonics": x_harmonic,
        "Transient": x_transient
    }
    return t, signals

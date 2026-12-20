import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt

st.set_page_config(
    page_title="Power Quality Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp {background: #0b1220;}
    section[data-testid="stSidebar"] {background: #111c2e;}
    .main-title {font-size: 2.25rem; font-weight: 750; color: #f3f7ff; margin-bottom: 0;}
    .sub-title {color: #9fb0c8; margin-top: .25rem; margin-bottom: 1.2rem;}
    div[data-testid="stMetric"] {
        background: #142238; border: 1px solid #263b58;
        padding: 14px; border-radius: 12px;
    }
    .small-note {color: #9fb0c8; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">⚡ Power Quality Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Signal generation · FFT spectrum · RMS monitoring · '
    'Wavelet decomposition · Rule-based disturbance detection</div>',
    unsafe_allow_html=True,
)

DISTURBANCES = ["Normal", "Voltage Sag", "Voltage Swell", "Harmonics", "Transient"]

# ---------- Sidebar controls ----------
st.sidebar.header("Signal Configuration")
disturbance = st.sidebar.selectbox("Disturbance type", DISTURBANCES)
amplitude = st.sidebar.slider("Base amplitude", 0.5, 5.0, 2.0, 0.1)
frequency = st.sidebar.slider("Fundamental frequency (Hz)", 40, 70, 50, 1)
sampling_rate = st.sidebar.select_slider(
    "Sampling frequency (Hz)", options=[1000, 2000, 5000, 10000, 20000], value=5000
)
duration = st.sidebar.slider("Signal duration (seconds)", 0.05, 1.0, 0.1, 0.05)
start_fraction = st.sidebar.slider("Event start (% of duration)", 10, 80, 40, 5)
event_fraction = st.sidebar.slider("Event duration (% of duration)", 5, 50, 20, 5)

st.sidebar.subheader("Disturbance severity")
sag_factor = st.sidebar.slider("Sag remaining amplitude", 0.1, 0.9, 0.5, 0.05)
swell_factor = st.sidebar.slider("Swell multiplier", 1.1, 2.0, 1.5, 0.05)
harmonic_factor = st.sidebar.slider("3rd harmonic amplitude", 0.1, 1.0, 0.5, 0.05)
transient_factor = st.sidebar.slider("Transient amplitude", 0.2, 3.0, 1.5, 0.1)

generate = st.sidebar.button("Generate and analyze", type="primary", use_container_width=True)

# ---------- Signal processing ----------
def moving_rms(signal, window_size):
    if len(signal) < window_size:
        window_size = max(2, len(signal))
    kernel = np.ones(window_size) / window_size
    values = np.sqrt(np.convolve(signal**2, kernel, mode="valid"))
    return values

def amplitude_spectrum(signal, fs):
    n = len(signal)
    spectrum = np.abs(np.fft.rfft(signal)) * 2.0 / n
    if len(spectrum):
        spectrum[0] /= 2.0
        if n % 2 == 0:
            spectrum[-1] /= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, spectrum

def analyze_signal(signal, t, fs, base_amplitude, fundamental):
    nominal = base_amplitude / np.sqrt(2)
    window = max(2, int(fs / fundamental))  # approximately one cycle
    mrms = moving_rms(signal, window)
    rms_time = t[window - 1:] if len(t) >= window else t[-len(mrms):]
    freqs, spectrum = amplitude_spectrum(signal, fs)

    idx50 = int(np.argmin(np.abs(freqs - fundamental)))
    idx3 = int(np.argmin(np.abs(freqs - 3 * fundamental)))
    fundamental_amp = float(spectrum[idx50])
    third_amp = float(spectrum[idx3])
    third_ratio = third_amp / max(fundamental_amp, 1e-12)

    coeffs = pywt.wavedec(signal, "db4", level=4)
    d1_energy = float(np.sum(coeffs[-1] ** 2))

    # A baseline sine wave gives a reference for high-frequency D1 energy.
    baseline = base_amplitude * np.sin(2 * np.pi * fundamental * t)
    baseline_coeffs = pywt.wavedec(baseline, "db4", level=4)
    baseline_d1 = float(np.sum(baseline_coeffs[-1] ** 2))
    transient_ratio = d1_energy / max(baseline_d1, 1e-12)

    detected = "Normal"
    if third_ratio > 0.12:
        detected = "Harmonics"
    elif transient_ratio > 2.5:
        detected = "Transient"
    elif len(mrms) and np.min(mrms) < 0.82 * nominal:
        detected = "Voltage Sag"
    elif len(mrms) and np.max(mrms) > 1.18 * nominal:
        detected = "Voltage Swell"

    features = {
        "Overall RMS": float(np.sqrt(np.mean(signal**2))),
        "Peak amplitude": float(np.max(np.abs(signal))),
        "50 Hz / fundamental amplitude": fundamental_amp,
        "3rd harmonic amplitude": third_amp,
        "3rd harmonic ratio": third_ratio,
        "D1 wavelet energy": d1_energy,
        "D1 energy / baseline": transient_ratio,
        "Minimum moving RMS": float(np.min(mrms)),
        "Maximum moving RMS": float(np.max(mrms)),
    }
    return freqs, spectrum, coeffs, mrms, rms_time, features, detected

def make_signal(kind, amp, f, fs, duration, start_pct, event_pct,
                sag_mult, swell_mult, harmonic_amp, transient_amp):
    t = np.arange(0, duration, 1 / fs)
    x = amp * np.sin(2 * np.pi * f * t)
    start = duration * start_pct / 100
    end = min(duration, start + duration * event_pct / 100)
    region = (t >= start) & (t < end)

    if kind == "Voltage Sag":
        x[region] *= sag_mult
    elif kind == "Voltage Swell":
        x[region] *= swell_mult
    elif kind == "Harmonics":
        x += harmonic_amp * np.sin(2 * np.pi * 3 * f * t)
    elif kind == "Transient":
        transient_end = min(duration, start + min(0.001, duration * 0.05))
        pulse = (t >= start) & (t < transient_end)
        x[pulse] += transient_amp

    return t, x, start, end

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if generate:
    t, signal, event_start, event_end = make_signal(
        disturbance, amplitude, frequency, sampling_rate, duration,
        start_fraction, event_fraction, sag_factor, swell_factor,
        harmonic_factor, transient_factor
    )
    result = analyze_signal(signal, t, sampling_rate, amplitude, frequency)
    st.session_state.analysis = {
        "t": t, "signal": signal, "event_start": event_start,
        "event_end": event_end, "selected": disturbance,
        "fs": sampling_rate, "frequency": frequency, "result": result
    }

data = st.session_state.analysis

if data is None:
    st.info("Choose a disturbance and signal settings in the sidebar, then click **Generate and analyze**.")
    st.markdown("### Available analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Waveform", "Time domain")
    c2.metric("FFT", "Frequency domain")
    c3.metric("Wavelets", "db4 · Level 4")
    c4.metric("Detection", "5 classes")
    st.stop()

t = data["t"]
signal = data["signal"]
freqs, spectrum, coeffs, mrms, rms_time, features, detected = data["result"]
selected = data["selected"]

# ---------- Summary ----------
st.caption(
    f"Generated: **{selected}**  ·  Sampling: **{data['fs']:,} Hz**  ·  "
    f"Fundamental: **{data['frequency']} Hz**  ·  Samples: **{len(signal):,}**"
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Overall RMS", f"{features['Overall RMS']:.4f}")
m2.metric("Peak amplitude", f"{features['Peak amplitude']:.4f}")
m3.metric("3rd harmonic ratio", f"{features['3rd harmonic ratio']:.3f}")
m4.metric("Detected class", detected)

if detected == selected or (selected == "Voltage Sag" and detected == "Voltage Sag"):
    st.success(f"Detection result: {detected}")
else:
    st.warning(
        f"Selected signal: {selected} · Rule-based detector result: {detected}. "
        "Thresholds are illustrative and may need calibration for real measurements."
    )

tab_wave, tab_fft, tab_rms, tab_wavelet, tab_features = st.tabs(
    ["Waveform", "FFT spectrum", "Moving RMS", "Wavelet analysis", "Features"]
)

with tab_wave:
    st.subheader("Time-domain waveform")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(t, signal, linewidth=1.2, label="Signal")
    ax.axvspan(data["event_start"], data["event_end"], alpha=0.16, label="Event interval")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"{selected} signal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_fft:
    st.subheader("Single-sided FFT amplitude spectrum")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(freqs, spectrum, linewidth=1.2)
    ax.set_xlim(0, min(10 * data["frequency"], data["fs"] / 2))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Frequency components")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        f"Fundamental component: {features['50 Hz / fundamental amplitude']:.4f} · "
        f"3rd harmonic ({3 * data['frequency']} Hz): {features['3rd harmonic amplitude']:.4f}"
    )

with tab_rms:
    st.subheader("Moving RMS monitoring")
    nominal_rms = amplitude / np.sqrt(2)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(rms_time, mrms, label="Moving RMS", linewidth=1.3)
    ax.axhline(nominal_rms, linestyle="--", label="Nominal RMS")
    ax.axhline(0.82 * nominal_rms, linestyle=":", label="Sag threshold")
    ax.axhline(1.18 * nominal_rms, linestyle=":", label="Swell threshold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS")
    ax.set_title("Moving RMS and reference thresholds")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_wavelet:
    st.subheader("Wavelet decomposition — Daubechies 4, level 4")
    names = ["A4", "D4", "D3", "D2", "D1"]
    fig, axes = plt.subplots(5, 1, figsize=(11, 9))
    for ax, name, coeff in zip(axes, names, coeffs):
        ax.plot(coeff, linewidth=1.0)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Coefficient index")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    wavelet_table = pd.DataFrame({
        "Coefficient group": names,
        "Number of coefficients": [len(c) for c in coeffs],
        "Maximum absolute value": [np.max(np.abs(c)) for c in coeffs],
        "Energy": [np.sum(c**2) for c in coeffs],
    })
    st.dataframe(wavelet_table.round(5), use_container_width=True, hide_index=True)

with tab_features:
    st.subheader("Extracted signal features")
    feature_df = pd.DataFrame(
        {"Feature": list(features.keys()), "Value": list(features.values())}
    )
    st.dataframe(feature_df.round(6), use_container_width=True, hide_index=True)

    csv = pd.DataFrame({"Time (s)": t, "Amplitude": signal}).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download generated signal (CSV)",
        data=csv,
        file_name="generated_power_quality_signal.csv",
        mime="text/csv",
    )

st.divider()
st.markdown(
    '<div class="small-note">Educational simulation only. The detector uses illustrative '
    'thresholds and is not a certified power-quality meter or protection device.</div>',
    unsafe_allow_html=True,
)

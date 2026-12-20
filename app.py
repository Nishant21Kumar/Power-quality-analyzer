import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pywt
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Power Quality Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _ver(v):
    try:
        return tuple(int(p) for p in v.split(".")[:2])
    except ValueError:
        return (0, 0)


# Newer Streamlit uses width="stretch"; older versions use use_container_width.
STRETCH = {"width": "stretch"} if _ver(st.__version__) >= (1, 50) else {"use_container_width": True}

# ---------------------------------------------------------------- palette
INK = "#14212e"
MUTED = "#5d6c7b"
LINE = "#d9e0e8"
PANEL = "#ffffff"
TRACE = "#0b5cab"      # signal
EVENT = "#f2a900"      # event interval
ALERT = "#c8372d"      # limits / problems
OK = "#1f8a5b"         # healthy

CLASS_COLOR = {
    "Normal": OK,
    "Voltage Sag": ALERT,
    "Voltage Swell": ALERT,
    "Harmonics": "#7a4fb5",
    "Transient": "#d4620b",
}

DISTURBANCES = ["Normal", "Voltage Sag", "Voltage Swell", "Harmonics", "Transient"]

# ---------------------------------------------------------------- styling
st.markdown(
    f"""
<style>
html, body, .stApp, [class*="css"] {{ font-family: 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif; }}
.stApp {{ background: #eef1f5; color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }}

section[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ font-size: 1rem; font-weight: 650; }}
details[data-testid="stExpander"] {{ border: 1px solid {LINE}; border-radius: 8px; background: #fafbfc; }}

.page-title {{ font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; color: {INK}; margin: 0; }}
.page-sub {{ color: {MUTED}; margin: .35rem 0 1.4rem 0; max-width: 62ch; line-height: 1.5; }}

.verdict {{
    display: flex; align-items: stretch; gap: 0;
    background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px;
    overflow: hidden; margin-bottom: 1rem;
}}
.verdict .bar {{ width: 8px; flex: none; }}
.verdict .body {{ padding: 16px 20px; flex: 1; }}
.verdict .label {{ color: {MUTED}; font-size: .85rem; margin-bottom: 2px; }}
.verdict .name {{ font-size: 1.7rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.15; }}
.verdict .why {{ color: {MUTED}; margin-top: 6px; line-height: 1.45; max-width: 75ch; }}
.verdict .match {{ padding: 16px 20px; display: flex; align-items: center; border-left: 1px solid {LINE};
                  font-weight: 600; white-space: nowrap; }}

div[data-testid="stMetric"] {{
    background: {PANEL}; border: 1px solid {LINE}; padding: 14px 16px; border-radius: 10px;
}}
div[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .85rem; }}
div[data-testid="stMetricValue"] {{ font-weight: 650; letter-spacing: -0.01em; }}

button[data-baseweb="tab"] {{ font-weight: 600; }}
div[data-testid="stPlotlyChart"] {{
    background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; padding: 6px;
}}
div[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 10px; overflow: hidden; }}
.footnote {{ color: {MUTED}; font-size: .85rem; margin-top: 1.5rem; max-width: 80ch; }}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- signal helpers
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
        start, end = t[0], t[-1]  # harmonics are present for the whole record
    elif kind == "Transient":
        pulse_end = min(duration, start + min(0.001, duration * 0.05))
        x[(t >= start) & (t < pulse_end)] += transient_amp
        end = pulse_end
    else:
        start = end = None
    return t, x, start, end


def moving_rms(signal, window):
    window = max(2, min(window, len(signal)))
    kernel = np.ones(window) / window
    return np.sqrt(np.convolve(signal ** 2, kernel, mode="valid")), window


def amplitude_spectrum(signal, fs):
    n = len(signal)
    spectrum = np.abs(np.fft.rfft(signal)) * 2.0 / n
    spectrum[0] /= 2.0
    if n % 2 == 0:
        spectrum[-1] /= 2.0
    return np.fft.rfftfreq(n, d=1.0 / fs), spectrum


def analyze(signal, t, fs, amp, f, limits):
    nominal = amp / np.sqrt(2)

    # Half-cycle moving RMS: standard approach for sag / swell detection.
    mrms, window = moving_rms(signal, int(fs / (2 * f)))
    rms_time = t[window - 1:]

    freqs, spectrum = amplitude_spectrum(signal, fs)
    fund_amp = float(spectrum[np.argmin(np.abs(freqs - f))])
    third_amp = float(spectrum[np.argmin(np.abs(freqs - 3 * f))])
    third_ratio = third_amp / max(fund_amp, 1e-12)

    level = max(1, min(4, pywt.dwt_max_level(len(signal), pywt.Wavelet("db4").dec_len)))
    coeffs = pywt.wavedec(signal, "db4", level=level)
    d1 = coeffs[-1]
    d1_energy = float(np.sum(d1 ** 2))
    d1_peak = float(np.max(np.abs(d1))) / amp

    # How wide is the burst of high-frequency activity? A transient is narrow,
    # a sag/swell edge pair is as wide as the event itself.
    active = np.where(np.abs(d1) > 0.5 * np.max(np.abs(d1)))[0]
    d1_span = float((active.max() - active.min()) * 2 / fs) if len(active) else 0.0

    min_rms, max_rms = float(np.min(mrms)), float(np.max(mrms))
    narrow = d1_span <= max(0.002, 3 / fs)

    if third_ratio > limits["harmonic"]:
        detected = "Harmonics"
    elif d1_peak > limits["transient"] and narrow:
        detected = "Transient"
    elif min_rms < limits["sag"] * nominal:
        detected = "Voltage Sag"
    elif max_rms > limits["swell"] * nominal:
        detected = "Voltage Swell"
    else:
        detected = "Normal"

    features = {
        "Overall RMS": float(np.sqrt(np.mean(signal ** 2))),
        "Peak amplitude": float(np.max(np.abs(signal))),
        "Fundamental amplitude": fund_amp,
        "3rd harmonic amplitude": third_amp,
        "3rd harmonic ratio": third_ratio,
        "Minimum moving RMS": min_rms,
        "Maximum moving RMS": max_rms,
        "Minimum RMS (% of nominal)": 100 * min_rms / nominal,
        "Maximum RMS (% of nominal)": 100 * max_rms / nominal,
        "D1 wavelet energy": d1_energy,
        "Largest D1 coefficient (% of amplitude)": 100 * d1_peak,
    }
    return dict(freqs=freqs, spectrum=spectrum, coeffs=coeffs, mrms=mrms,
                rms_time=rms_time, features=features, detected=detected,
                nominal=nominal, level=level)


# ---------------------------------------------------------------- plotting helpers
def style(fig, height):
    fig.update_layout(
        height=height,
        paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(family="Segoe UI, system-ui, sans-serif", color=INK, size=13),
        margin=dict(l=56, r=24, t=36, b=44),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#e8edf2", zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#e8edf2", zerolinecolor=LINE, linecolor=LINE)
    return fig


def add_event(fig, start, end, **kw):
    if start is None or end is None or end <= start:
        return
    fig.add_vrect(x0=start, x1=end, fillcolor=EVENT, opacity=0.18, line_width=0, **kw)


def overview_figure(t, signal, res, start, end):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        row_heights=[0.58, 0.42],
                        subplot_titles=("Waveform", "Moving RMS (half-cycle window)"))
    fig.add_trace(go.Scatter(x=t, y=signal, mode="lines", name="Voltage",
                             line=dict(color=TRACE, width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=res["rms_time"], y=res["mrms"], mode="lines", name="Moving RMS",
                             line=dict(color=TRACE, width=2)), row=2, col=1)
    nominal = res["nominal"]
    for level, label, color, dash in [
        (nominal, "Nominal", MUTED, "dash"),
        (res["limits"]["sag"] * nominal, "Sag limit", ALERT, "dot"),
        (res["limits"]["swell"] * nominal, "Swell limit", ALERT, "dot"),
    ]:
        fig.add_trace(go.Scatter(x=[t[0], t[-1]], y=[level, level], mode="lines", name=label,
                                 line=dict(color=color, width=1.3, dash=dash)), row=2, col=1)
    add_event(fig, start, end, row=1, col=1)
    add_event(fig, start, end, row=2, col=1)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)
    fig.update_yaxes(title_text="RMS", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_annotations(font=dict(size=13, color=MUTED), x=0, xanchor="left")
    return style(fig, 620)


def spectrum_figure(freqs, spectrum, f, fs):
    limit = min(10 * f, fs / 2)
    mask = freqs <= limit
    fig = go.Figure(go.Scatter(x=freqs[mask], y=spectrum[mask], mode="lines", name="Amplitude",
                               fill="tozeroy", fillcolor="rgba(11,92,171,0.12)",
                               line=dict(color=TRACE, width=1.8)))
    for k, label in [(1, "Fundamental"), (3, "3rd harmonic")]:
        if k * f <= limit:
            fig.add_vline(x=k * f, line=dict(color=MUTED, width=1, dash="dot"),
                          annotation_text=f"{label} · {k * f} Hz", annotation_position="top",
                          annotation_font=dict(size=12, color=MUTED))
    fig.update_xaxes(title_text="Frequency (Hz)")
    fig.update_yaxes(title_text="Amplitude")
    return style(fig, 440)


def wavelet_figure(coeffs, level):
    names = [f"A{level}"] + [f"D{level - i}" for i in range(level)]
    fig = make_subplots(rows=len(coeffs), cols=1, vertical_spacing=0.04)
    for i, (name, c) in enumerate(zip(names, coeffs), start=1):
        fig.add_trace(go.Scatter(y=c, mode="lines", name=name, showlegend=False,
                                 line=dict(color=TRACE if name.startswith("A") else "#2c7fb8", width=1.3)),
                      row=i, col=1)
        fig.update_yaxes(title_text=name, row=i, col=1, title_standoff=4)
    fig.update_xaxes(title_text="Coefficient index", row=len(coeffs), col=1)
    fig.update_layout(hovermode="x")
    return style(fig, 130 * len(coeffs) + 60), names


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("### Disturbance")
disturbance = st.sidebar.selectbox("Type to generate", DISTURBANCES, label_visibility="collapsed")

severity = dict(sag=0.5, swell=1.5, harmonic=0.5, transient=1.5)
if disturbance == "Voltage Sag":
    severity["sag"] = st.sidebar.slider("Remaining voltage (× base)", 0.1, 0.9, 0.5, 0.05)
elif disturbance == "Voltage Swell":
    severity["swell"] = st.sidebar.slider("Voltage multiplier", 1.1, 2.0, 1.5, 0.05)
elif disturbance == "Harmonics":
    severity["harmonic"] = st.sidebar.slider("3rd harmonic amplitude", 0.1, 1.0, 0.5, 0.05)
elif disturbance == "Transient":
    severity["transient"] = st.sidebar.slider("Spike height", 0.2, 3.0, 1.5, 0.1)

with st.sidebar.expander("Signal", expanded=True):
    amplitude = st.slider("Base amplitude", 0.5, 5.0, 2.0, 0.1)
    frequency = st.slider("Fundamental frequency (Hz)", 40, 70, 50, 1)
    sampling_rate = st.select_slider("Sampling rate (Hz)",
                                     options=[1000, 2000, 5000, 10000, 20000], value=5000)
    duration = st.slider("Duration (s)", 0.05, 1.0, 0.1, 0.05)

with st.sidebar.expander("Event timing", expanded=False):
    start_fraction = st.slider("Starts at (% of duration)", 10, 80, 40, 5)
    event_fraction = st.slider("Lasts (% of duration)", 5, 50, 20, 5)

with st.sidebar.expander("Detector limits", expanded=False):
    limits = dict(
        sag=st.slider("Sag below (× nominal RMS)", 0.5, 0.95, 0.82, 0.01),
        swell=st.slider("Swell above (× nominal RMS)", 1.05, 1.5, 1.18, 0.01),
        harmonic=st.slider("Harmonic if 3rd / fundamental above", 0.02, 0.3, 0.12, 0.01),
        transient=st.slider("Transient if D1 peak above (× amplitude)", 0.1, 0.8, 0.30, 0.01),
    )

st.sidebar.caption("Results update as you change any setting.")

# ---------------------------------------------------------------- compute
t, signal, ev_start, ev_end = make_signal(
    disturbance, amplitude, frequency, sampling_rate, duration, start_fraction,
    event_fraction, severity["sag"], severity["swell"], severity["harmonic"], severity["transient"],
)
res = analyze(signal, t, sampling_rate, amplitude, frequency, limits)
res["limits"] = limits
features, detected = res["features"], res["detected"]

# ---------------------------------------------------------------- header
st.markdown('<h1 class="page-title">Power Quality Analyzer</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Generate a voltage waveform, add a disturbance, and see how it shows up '
    "in the waveform, RMS, frequency spectrum and wavelet views.</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- verdict
explanations = {
    "Normal": "RMS stays within limits, the 3rd harmonic is small and there are no sharp edges.",
    "Voltage Sag": f"Moving RMS dropped to {features['Minimum RMS (% of nominal)']:.0f}% of nominal.",
    "Voltage Swell": f"Moving RMS rose to {features['Maximum RMS (% of nominal)']:.0f}% of nominal.",
    "Harmonics": f"The 3rd harmonic is {100 * features['3rd harmonic ratio']:.0f}% of the fundamental.",
    "Transient": "A short, sharp spike shows up in the finest wavelet detail (D1).",
}
matched = detected == disturbance
match_html = (
    f'<span style="color:{OK}">✓ Matches generated signal</span>' if matched
    else f'<span style="color:{ALERT}">✗ Generated: {disturbance}</span>'
)
st.markdown(
    f"""
<div class="verdict">
  <div class="bar" style="background:{CLASS_COLOR[detected]}"></div>
  <div class="body">
    <div class="label">Detected condition</div>
    <div class="name" style="color:{CLASS_COLOR[detected]}">{detected}</div>
    <div class="why">{explanations[detected]}</div>
  </div>
  <div class="match">{match_html}</div>
</div>
""",
    unsafe_allow_html=True,
)
if not matched:
    st.caption("The detector can miss events shorter than half a cycle, or tune the limits in the sidebar.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Overall RMS", f"{features['Overall RMS']:.3f}")
m2.metric("Peak amplitude", f"{features['Peak amplitude']:.3f}")
m3.metric("RMS range (% of nominal)",
          f"{features['Minimum RMS (% of nominal)']:.0f}–{features['Maximum RMS (% of nominal)']:.0f}%")
m4.metric("3rd harmonic ratio", f"{features['3rd harmonic ratio']:.3f}")

st.write("")
tab_over, tab_fft, tab_wave, tab_data = st.tabs(["Overview", "Spectrum", "Wavelets", "Data & export"])

with tab_over:
    st.plotly_chart(overview_figure(t, signal, res, ev_start, ev_end),
                    **STRETCH, config={"displaylogo": False})
    st.caption(f"{len(signal):,} samples at {sampling_rate:,} Hz · shaded band marks the event.")

with tab_fft:
    st.plotly_chart(spectrum_figure(res["freqs"], res["spectrum"], frequency, sampling_rate),
                    **STRETCH, config={"displaylogo": False})
    s1, s2 = st.columns(2)
    s1.metric(f"Fundamental ({frequency} Hz)", f"{features['Fundamental amplitude']:.4f}")
    s2.metric(f"3rd harmonic ({3 * frequency} Hz)", f"{features['3rd harmonic amplitude']:.4f}")

with tab_wave:
    fig_w, names = wavelet_figure(res["coeffs"], res["level"])
    st.plotly_chart(fig_w, **STRETCH, config={"displaylogo": False})
    st.caption(f"Daubechies 4 wavelet, {res['level']} levels. D1 is the finest detail and reacts first to sharp spikes.")
    st.dataframe(
        pd.DataFrame({
            "Band": names,
            "Coefficients": [len(c) for c in res["coeffs"]],
            "Max absolute value": [float(np.max(np.abs(c))) for c in res["coeffs"]],
            "Energy": [float(np.sum(c ** 2)) for c in res["coeffs"]],
        }).round(5),
        **STRETCH, hide_index=True,
    )

with tab_data:
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(
            pd.DataFrame({"Feature": list(features), "Value": list(features.values())}).round(5),
            **STRETCH, hide_index=True, height=440,
        )
    with right:
        st.markdown("**Export**")
        st.write("Save the generated waveform to analyze it elsewhere.")
        csv = pd.DataFrame({"Time (s)": t, "Amplitude": signal}).to_csv(index=False).encode("utf-8")
        st.download_button("Download signal as CSV", csv, "power_quality_signal.csv",
                           "text/csv", **STRETCH, type="primary")

st.markdown(
    '<div class="footnote">Educational simulation. The detector uses simple limits and is not a '
    "certified power-quality meter or protection device.</div>",
    unsafe_allow_html=True,
)

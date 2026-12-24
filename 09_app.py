import contextlib
import importlib
import io

import numpy as np
import pandas as pd
import streamlit as st

gen = importlib.import_module("01_signal_generation")
fft = importlib.import_module("02_fft_analysis")
wav = importlib.import_module("03_wavelet_analysis")
features = importlib.import_module("04_feature_extraction")
det = importlib.import_module("05_detectors")
clf = importlib.import_module("06_classification")
ev = importlib.import_module("07_evaluation")
viz = importlib.import_module("08_visualizations")

st.set_page_config(page_title="Electrical Disturbance Detection", page_icon="⚡", layout="wide")
t, signals = gen.make_signals()


@st.cache_resource(show_spinner="Training Random Forest models...")
def trained():
    return ev.train_and_test(signals)


@st.cache_data(show_spinner="Running Monte Carlo trials...")
def monte_carlo():
    return ev.monte_carlo(signals)


def show(fig):
    st.pyplot(fig)
    viz.plt.close(fig)


def table(df):
    st.dataframe(df.round(3), width="stretch")


with st.sidebar:
    st.header("Signal configuration")
    name = st.selectbox("Electrical signal", list(signals))
    source = st.radio("Signal source", ["Project signals", "Custom signal"])
    clean = signals[name].copy()
    if source == "Custom signal" and name != "Normal":
        start, end = st.slider("Disturbance interval (s)", 0.0, 0.1,
                               (0.05, 0.051) if name == "Transient" else (0.04, 0.06), 0.001, format="%.3f")
        region = (t >= start) & (t < end)
        normal = signals["Normal"]
        clean = normal.copy()
        if name == "Sag":
            clean[region] *= st.slider("Remaining amplitude", 0.1, 0.9, 0.5)
        elif name == "Swell":
            clean[region] *= st.slider("Amplitude multiplier", 1.1, 2.0, 1.5)
        elif name == "Harmonics":
            h = st.slider("Third harmonic amplitude", 0.1, 1.0, 0.5)
            clean[region] += h * np.sin(2 * np.pi * 150 * t[region])
        else:
            clean[region] += st.slider("Spike height", 0.5, 4.0, 2.0)
    snr = st.selectbox("Noise level (SNR in dB)", ["Clean", 30, 20, 10, 5, 0])
    seed = st.number_input("Noise seed", 0, 10000, 1)

x = clean
if snr != "Clean":
    power = np.mean(clean**2) / 10**(snr / 10)
    x = clean + np.random.default_rng(int(seed)).normal(0, np.sqrt(power), len(clean))

st.title("⚡ Electrical Disturbance Detection System")
st.subheader("Multiresolution detection and classification of electrical disturbances")
st.warning("All results come from SIMULATED signals. They are not real-world validation.")

tabs = st.tabs(["Signal & FFT", "DWT & SWT", "Detection & Classification",
                "Features & Download", "Performance"])

with tabs[0]:
    show(viz.line(t, x, f"{name} signal, SNR: {snr}", "Time (s)"))
    freq, spec = fft.fft_spectrum(x)
    show(viz.line(freq, spec, "FFT frequency spectrum", "Frequency (Hz)", "Magnitude", (0, 500)))

with tabs[1]:
    st.subheader("Five-level DWT (db4)")
    coeffs = wav.dwt_decompose(x)
    show(viz.stack(coeffs, ["A5", "D5", "D4", "D3", "D2", "D1"]))
    st.subheader("Five-level SWT (db4)")
    padded, sc = wav.swt_decompose(x)
    st.caption(f"Signal padded from {len(x)} to {len(padded)} samples for SWT.")
    show(viz.stack([sc[0][0]] + [d for _, d in sc], ["A5", "D5", "D4", "D3", "D2", "D1"]))

data, models, results = trained()
row = {"DWT": pd.DataFrame([features.dwt_features_one(x)]),
       "SWT": pd.DataFrame([features.swt_features_one(x)])}

with tabs[2]:
    with contextlib.redirect_stdout(io.StringIO()):
        preds = {"RMS detector": det.rms_detector_quiet(x),
                 "Wavelet detector": det.improved_wavelet_detector(x),
                 "Hybrid detector": det.hybrid_detector_mc(x)}
    for m in models:
        preds[f"Random Forest ({m})"] = models[m].predict(row[m][clf.feature_columns])[0]
    st.write(f"Selected class: **{name}**")
    table(pd.DataFrame({"Method": preds.keys(), "Prediction": preds.values(),
                        "Matches selected class": ["Yes" if p == name else "No" for p in preds.values()]}))
    st.caption("The RMS detector can only output Normal, Sag or Swell.")
    st.subheader("Random Forest class probabilities")
    st.bar_chart(pd.DataFrame({m: models[m].predict_proba(row[m][clf.feature_columns])[0]
                               for m in models}, index=models["DWT"].classes_), stack=False)

with tabs[3]:
    for m in row:
        st.subheader(f"{m} features of the current signal")
        table(row[m])
        st.download_button(f"Download {m} features (CSV)", row[m].assign(Selected_Class=name, SNR=snr).to_csv(index=False),
                           f"{name}_{m}_features.csv", "text/csv")
        st.download_button(f"Download full {m} dataset (CSV)", data[m].to_csv(index=False),
                           f"{m}_dataset.csv", "text/csv")

with tabs[4]:
    st.caption("Detectors: 100 Monte Carlo trials per class per SNR. Random Forest: 20% test split. "
               "Train and test data come from the same five base signals (only the noise differs), "
               "so accuracy is likely optimistic.")
    levels = st.multiselect("SNR levels (dB)", [30, 20, 10, 5, 0], [30, 20, 10, 5, 0])
    if not levels:
        st.info("Select at least one SNR level.")
        st.stop()
    rf = results[results["SNR"].isin(levels)]
    mc = monte_carlo()
    mc = mc[mc["SNR"].isin(levels)]

    st.header("DWT vs SWT performance")
    for col, (m, g) in zip(st.columns(2), rf.groupby("Method")):
        col.metric(f"Random Forest ({m})", f"{g['Correct'].mean():.2%}")
    for label, key in [("SNR-wise", "SNR"), ("Class-wise", "Class")]:
        st.subheader(f"{label} classification accuracy (%)")
        acc = rf.pivot_table(index=key, columns="Method", values="Correct") * 100
        st.bar_chart(acc, stack=False)
        table(acc)

    st.subheader("Confusion matrices")
    for col, (m, g) in zip(st.columns(2), rf.groupby("Method")):
        with col:
            show(viz.confusion(g["Class"], g["Predicted"], f"Random Forest ({m})"))

    st.subheader("Feature importance")
    st.bar_chart(pd.DataFrame({m: models[m].feature_importances_ for m in models},
                              index=clf.feature_columns), stack=False, horizontal=True)

    st.header("Monte Carlo detector results (%)")
    for key in ["SNR", "Class"]:
        acc = mc.pivot_table(index=key, columns="Method", values="Correct") * 100
        st.bar_chart(acc, stack=False)
        table(acc)
    table(mc.pivot_table(index=["SNR", "Class"], columns="Method", values="Correct") * 100)
    method = st.selectbox("Detector confusion matrix", ["Hybrid", "Wavelet", "RMS"])
    g = mc[mc["Method"] == method]
    show(viz.confusion(g["Class"], g["Predicted"], method))

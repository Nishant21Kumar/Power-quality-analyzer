import importlib
import numpy as np
import contextlib
import io
import pandas as pd

det = importlib.import_module("05_detectors")
features = importlib.import_module("04_feature_extraction")
clf = importlib.import_module("06_classification")


def monte_carlo(signals, trials=100):
    """Cells 81 and 88: same seed (42) and noise for all three detectors."""
    rng = np.random.default_rng(42)
    rows = []
    for snr in [30, 20, 10, 5, 0]:
        for actual, clean in signals.items():
            noise_power = np.mean(clean**2) / (10**(snr / 10))
            for trial in range(trials):
                noisy = clean + rng.normal(0, np.sqrt(noise_power), len(clean))
                with contextlib.redirect_stdout(io.StringIO()):
                    preds = {
                        "RMS": det.rms_detector_quiet(noisy),
                        "Wavelet": det.improved_wavelet_detector(noisy),
                        "Hybrid": det.hybrid_detector_mc(noisy),
                    }
                for method, p in preds.items():
                    rows.append((snr, actual, method, p, p == actual))
    return pd.DataFrame(rows, columns=["SNR", "Class", "Method", "Predicted", "Correct"])


def train_and_test(signals):
    """Cells 92-96: DWT and SWT Random Forests on the same 80:20 split."""
    data = {"DWT": features.build_dwt_dataset(signals),
            "SWT": features.build_swt_dataset(signals)}
    train_idx, test_idx = clf.split_indices(data["DWT"])
    models, results = {}, []
    for name, df in data.items():
        models[name] = clf.get_model(df, train_idx, f"models/{name.lower()}_model.joblib")
        test = df.iloc[test_idx]
        pred = models[name].predict(test[clf.feature_columns])
        results.append(pd.DataFrame({"Method": name, "SNR": test["SNR"].values,
                                     "Class": test["Class"].values, "Predicted": pred}))
    results = pd.concat(results, ignore_index=True)
    results["Correct"] = results["Class"] == results["Predicted"]
    return data, models, results

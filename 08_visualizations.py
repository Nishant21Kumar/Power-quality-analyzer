import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

CLASSES = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]


def line(x, y, title, xlabel, ylabel="Amplitude", xlim=None):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(x, y, color="#1b69a8")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=xlim)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def stack(arrays, names):
    fig, axes = plt.subplots(len(arrays), 1, figsize=(11, 1.6 * len(arrays)))
    for ax, a, n in zip(axes, arrays, names):
        ax.plot(a, color="#1b69a8", linewidth=0.9)
        ax.set_ylabel(n)
    fig.tight_layout()
    return fig


def confusion(actual, predicted, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(actual, predicted, labels=CLASSES)
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        cmap="Blues", values_format="d", ax=ax, colorbar=False, xticks_rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    return fig

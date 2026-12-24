import importlib

gen = importlib.import_module("01_signal_generation")
ev = importlib.import_module("07_evaluation")

if __name__ == "__main__":
    t, signals = gen.make_signals()
    data, models, results = ev.train_and_test(signals)
    print("Random Forest accuracy (%)")
    print((results.groupby("Method")["Correct"].mean() * 100).round(2))
    mc = ev.monte_carlo(signals)
    print("Detector accuracy by SNR (%)")
    print((mc.pivot_table(index="SNR", columns="Method", values="Correct") * 100).round(2))

# Power Quality Analyzer — Streamlit Web App

## Run locally in VS Code (Windows)

1. Extract this ZIP into a folder.
2. Open that folder in VS Code.
3. Open **Terminal → New Terminal**.
4. (Recommended) Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

6. Start the web app:

   ```powershell
   python -m streamlit run app.py
   ```

7. Open the local URL shown in the terminal (normally http://localhost:8501).

## Features

- Generate normal, voltage sag, voltage swell, harmonic and transient signals.
- Configure amplitude, fundamental frequency, sampling frequency, duration and event severity.
- View time-domain waveform and event interval.
- View FFT amplitude spectrum.
- Inspect moving RMS and illustrative sag/swell thresholds.
- View db4 level-4 wavelet coefficients (A4, D4, D3, D2, D1).
- Inspect extracted features and download the generated signal as CSV.

## Notes

This is a local Streamlit app. It does not use Google Colab, `google.colab`, `pyngrok`,
or notebook-only `!pip` commands. The rule-based detector uses illustrative thresholds
for an educational simulation and should be calibrated before use with real measurements.

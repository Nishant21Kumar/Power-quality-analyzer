# Power Quality Analyzer

A Streamlit app that generates a voltage waveform, injects a disturbance, and shows how it appears in the waveform, RMS, spectrum and wavelet views.

## Run locally (Windows / VS Code)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. Keep the `.streamlit` folder next to `app.py`; it holds the light theme.

## What's in the app

- Disturbances: normal, voltage sag, swell, harmonics, transient. Only the relevant severity control is shown.
- Results update live as you change any setting.
- Detected condition banner with a plain-language reason and a match check.
- Interactive charts (zoom, pan, hover): waveform and half-cycle moving RMS, FFT spectrum, wavelet bands.
- Adjustable detector limits and CSV export of the generated signal.

## Notes

This is an educational simulation. The detector uses simple limits and is not a certified power-quality meter.

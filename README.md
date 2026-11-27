# WordFlow — LSTM Next-Word Predictor

WordFlow is a polished, interactive next-word prediction app. It uses a TensorFlow LSTM language model to suggest the most likely next word for a short phrase, trained on the quotation dataset included in this repository.

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-blue?style=for-the-badge&logo=github)](https://kurupashwin482-web.github.io/Next-Word-Predictor/)
[![Streamlit Cloud](https://img.shields.io/badge/Deploy-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit)](https://share.streamlit.io/deploy?repository=kurupashwin482-web/Next-Word-Predictor&branch=main&mainModule=app.py)

**Live Deployed Web App:** [https://kurupashwin482-web.github.io/Next-Word-Predictor/](https://kurupashwin482-web.github.io/Next-Word-Predictor/)

---

## What’s included

- **Live Web App on GitHub Pages:** Instant, zero-cold-start browser inference with client-side Float32Array LSTM execution.
- **Interactive Streamlit App:** Responsive Streamlit interface (`app.py`) with example prompts, three ranked predictions, and one-click continuations.
- **Reproducible LSTM Training Pipeline:** `train_model.py` regenerates the trained model, tokenizer, and deployment weights directly from `qoute_dataset.csv`.
- **Pre-computed & Verified Artifacts:** Includes `next_word_lstm.keras` for Python/Streamlit and `weights.bin` + `tokenizer_vocab.json` for web deployment.
- **Automated Validation:** Verified numerical equivalence down to float precision between Keras and the client-side JavaScript engine.

## Live Deployment Links

| Platform | Deployment URL | Description |
|---|---|---|
| **GitHub Pages** | [https://kurupashwin482-web.github.io/Next-Word-Predictor/](https://kurupashwin482-web.github.io/Next-Word-Predictor/) | Always live, zero server spin-up delay, runs client-side in the browser. |
| **Streamlit Community Cloud** | [1-Click Deploy Link](https://share.streamlit.io/deploy?repository=kurupashwin482-web/Next-Word-Predictor&branch=main&mainModule=app.py) | Python/Streamlit runtime on Streamlit Community Cloud. |

---

## Why the model was rebuilt

The original prototype could not make a prediction: `predict_next_word()` ended before running inference, the loaded resources were never assigned, and `tokenizer.pkl` contained the number `745` rather than a tokenizer. The legacy model expected an 8,979-word vocabulary without its word-to-index map.

`train_model.py` repairs that pipeline. It trains a compact LSTM with a 20-word context window and saves all inference artifacts together in a reproducible format.

---

## Run locally

### 1. Web App (Instant)

Open `index.html` in any web browser, or serve it locally:

```bash
python -m http.server 8000
```
Then visit `http://localhost:8000`.

### 2. Streamlit Interface

Use Python 3.10–3.12:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the address printed by Streamlit, typically `http://localhost:8501`.

---

## Retrain the model

To retrain after updating the dataset, run:

```bash
python train_model.py
```

The script reads `qoute_dataset.csv` and regenerates:

- `next_word_lstm.keras` — trained TensorFlow model
- `tokenizer.json` — exact vocabulary mapping for Python inference
- `model_metadata.json` — context and training statistics
- `weights.bin` & `tokenizer_vocab.json` — exported weights for the web app

---

## Project structure

```text
├── index.html             # Standalone web app deployed on GitHub Pages
├── app.py                 # Streamlit user interface and inference logic
├── train_model.py         # Reproducible LSTM training pipeline
├── export_weights.py      # Weights and vocabulary exporter for web deployment
├── lstm_engine.js         # JavaScript inference engine & test runner
├── qoute_dataset.csv      # Source quotation data
├── next_word_lstm.keras   # Trained Keras LSTM model
├── weights.bin            # Packed binary model weights (1.36 MB)
├── tokenizer_vocab.json   # Vocabulary index mapping
├── model_metadata.json    # Model hyperparameters and training statistics
├── requirements.txt       # Python dependencies for Streamlit
├── .streamlit/config.toml # Theme and server configuration
└── .nojekyll              # GitHub Pages configuration
```

---

## Model Architecture

| Layer | Type | Output Shape | Parameters |
|---|---|---|---|
| 1 | `Embedding` (mask_zero=True) | `(None, 20, 64)` | 160,000 |
| 2 | `LSTM` (dropout=0.15) | `(None, 64)` | 33,024 |
| 3 | `Dropout` (0.2) | `(None, 64)` | 0 |
| 4 | `Dense` (Softmax) | `(None, 2500)` | 162,500 |
| **Total** | | | **355,524** (~1.36 MB) |

---

## Limitations

This is an educational language model trained on a curated collection of quotations, not a general-purpose text generator. Its suggestions reflect stylistic patterns in that dataset and should be treated as writing prompts rather than factual answers.

## Tech stack

HTML5 / CSS3 / JavaScript · Python · Streamlit · TensorFlow / Keras · NumPy · pandas · GitHub Pages

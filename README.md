# WordFlow — LSTM Next-Word Predictor

WordFlow is a polished, interactive next-word prediction app. It uses a TensorFlow LSTM language model to suggest the most likely next word for a short phrase, trained on the quotation dataset included in this repository.

## What’s included

- A responsive Streamlit interface with example prompts, three ranked predictions, and one-click continuations.
- A reproducible LSTM training script that regenerates the model, tokenizer, and metadata from `qoute_dataset.csv`.
- Stable model artifacts: the model and tokenizer are saved separately, preventing the missing-tokenizer issue in the original prototype.
- Friendly validation for empty and out-of-vocabulary input.
- Deployment-ready requirements and Streamlit theme configuration.

## Why the model was rebuilt

The original app could not make a prediction: `predict_next_word()` ended before running inference, the loaded resources were never assigned, and `tokenizer.pkl` contained the number `745` rather than a tokenizer. The provided legacy model expects a 8,979-word vocabulary but its required word-to-index map is absent, so its predictions cannot be decoded reliably.

`train_model.py` repairs that pipeline. It trains a compact LSTM with a 20-word context window and saves all inference artifacts together in a reproducible format.

## Run locally

Use Python 3.10–3.13.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the local address printed by Streamlit, typically `http://localhost:8501`.

## Retrain the model

To retrain after updating the dataset, run:

```bash
python train_model.py
```

The script reads `qoute_dataset.csv` and regenerates:

- `next_word_lstm.keras` — trained TensorFlow model
- `tokenizer.json` — exact vocabulary mapping used at inference
- `model_metadata.json` — context and training statistics

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**.
3. Select the repository and branch, then set the main file path to `app.py`.
4. Choose Python 3.11 and deploy.

The trained model artifacts must be committed before deployment. If they are not present yet, run `python train_model.py` locally first and commit the generated `next_word_lstm.keras`, `tokenizer.json`, and `model_metadata.json` files.

## Project structure

```text
app.py                 # Streamlit user interface and inference logic
train_model.py         # Reproducible LSTM training pipeline
qoute_dataset.csv      # Source quotation data (original filename retained)
requirements.txt       # Runtime dependencies
.streamlit/config.toml # Theme and server configuration
```

## Limitations

This is an educational language model trained only on quotations, not a general-purpose text generator. Its suggestions reflect patterns in that dataset and should be treated as writing prompts rather than factual answers.

## Tech stack

Python · Streamlit · TensorFlow/Keras · NumPy · pandas

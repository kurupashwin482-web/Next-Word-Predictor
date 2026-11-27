"""Train a compact, reproducible LSTM next-word model from qoute_dataset.csv.

Usage:
    python train_model.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "qoute_dataset.csv"
MODEL_PATH = BASE_DIR / "next_word_lstm.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
METADATA_PATH = BASE_DIR / "model_metadata.json"

RANDOM_SEED = 42
VOCABULARY_LIMIT = 2_500
CONTEXT_SIZE = 20
EPOCHS = 14
BATCH_SIZE = 256


def set_seed() -> None:
    """Make a retrained model broadly repeatable across runs."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.keras.utils.set_random_seed(RANDOM_SEED)


def load_quotes() -> list[str]:
    dataset = pd.read_csv(DATASET_PATH)
    if "quote" not in dataset.columns:
        raise ValueError("The dataset must contain a 'quote' column.")
    quotes = dataset["quote"].dropna().astype(str).str.strip()
    quotes = quotes[quotes.str.len() > 0]
    if quotes.empty:
        raise ValueError("No non-empty quotes were found in the dataset.")
    return quotes.tolist()


def make_examples(tokenizer: Tokenizer, quotes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Create fixed-context next-token examples without wasting padding memory."""
    vocabulary_size = min(VOCABULARY_LIMIT, len(tokenizer.word_index) + 1)
    contexts: list[list[int]] = []
    targets: list[int] = []

    for tokens in tokenizer.texts_to_sequences(quotes):
        for token_position in range(1, len(tokens)):
            target = tokens[token_position]
            if target >= vocabulary_size:
                continue
            context = tokens[max(0, token_position - CONTEXT_SIZE) : token_position]
            contexts.append(context)
            targets.append(target)

    if not contexts:
        raise ValueError("The dataset did not create any training examples.")

    features = pad_sequences(contexts, maxlen=CONTEXT_SIZE, padding="pre", truncating="pre")
    return features.astype("int32"), np.asarray(targets, dtype="int32")


def build_model(vocabulary_size: int) -> Sequential:
    """Build a small LSTM suited to an educational quotation dataset."""
    model = Sequential(
        [
            Embedding(vocabulary_size, 64, mask_zero=True),
            LSTM(64, dropout=0.15),
            Dropout(0.2),
            Dense(vocabulary_size, activation="softmax"),
        ],
        name="next_word_lstm",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )
    return model


def main() -> None:
    set_seed()
    quotes = load_quotes()

    tokenizer = Tokenizer(num_words=VOCABULARY_LIMIT, oov_token="<OOV>")
    tokenizer.fit_on_texts(quotes)
    vocabulary_size = min(VOCABULARY_LIMIT, len(tokenizer.word_index) + 1)
    features, targets = make_examples(tokenizer, quotes)

    print(f"Loaded {len(quotes):,} quotes and created {len(features):,} next-word examples.")
    print(f"Training a vocabulary of {vocabulary_size - 1:,} words with a {CONTEXT_SIZE}-word context window.")

    model = build_model(vocabulary_size)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(
        features,
        targets,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
        shuffle=True,
    )

    TOKENIZER_PATH.write_text(tokenizer.to_json(), encoding="utf-8")
    best_validation_loss = min(float(value) for value in history.history["val_loss"])
    metadata = {
        "architecture": "Embedding → LSTM → Dropout → Softmax",
        "context_size": CONTEXT_SIZE,
        "dataset_rows": len(quotes),
        "training_examples": int(len(features)),
        "vocabulary_size": vocabulary_size,
        "best_validation_loss": round(best_validation_loss, 4),
        "seed": RANDOM_SEED,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model to {MODEL_PATH.name}.")

    try:
        from export_weights import main as export_for_web
        export_for_web()
    except Exception as exc:
        print(f"Note: Web weights export skipped: {exc}")


if __name__ == "__main__":
    main()

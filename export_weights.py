"""Export trained Keras LSTM weights and tokenizer vocabulary for browser deployment."""

import json
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "next_word_lstm.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
METADATA_PATH = BASE_DIR / "model_metadata.json"

WEIGHTS_BIN_PATH = BASE_DIR / "weights.bin"
VOCAB_JSON_PATH = BASE_DIR / "tokenizer_vocab.json"
TEST_CASES_PATH = BASE_DIR / "test_cases.json"


def main():
    print("Loading model and tokenizer...")
    model = load_model(MODEL_PATH, compile=False)
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 1. Weights extraction
    emb_w = model.layers[0].get_weights()[0].astype(np.float32)  # (2500, 64)
    lstm_w, lstm_u, lstm_b = [w.astype(np.float32) for w in model.layers[1].get_weights()]  # (64, 256), (64, 256), (256,)
    dense_w, dense_b = [w.astype(np.float32) for w in model.layers[3].get_weights()]  # (64, 2500), (2500,)

    print(f"Embedding shape: {emb_w.shape}")
    print(f"LSTM W shape: {lstm_w.shape}, U shape: {lstm_u.shape}, B shape: {lstm_b.shape}")
    print(f"Dense W shape: {dense_w.shape}, B shape: {dense_b.shape}")

    # Pack into single binary buffer
    # Order:
    # 1. emb_w: 2500 * 64 = 160000 floats
    # 2. lstm_w: 64 * 256 = 16384 floats
    # 3. lstm_u: 64 * 256 = 16384 floats
    # 4. lstm_b: 256 floats
    # 5. dense_w: 64 * 2500 = 160000 floats
    # 6. dense_b: 2500 floats
    # Total = 355524 floats (1422096 bytes)
    weights_buffer = np.concatenate([
        emb_w.flatten(),
        lstm_w.flatten(),
        lstm_u.flatten(),
        lstm_b.flatten(),
        dense_w.flatten(),
        dense_b.flatten()
    ])
    assert len(weights_buffer) == 355524, f"Unexpected count {len(weights_buffer)}"
    weights_buffer.tofile(WEIGHTS_BIN_PATH)
    print(f"Saved weights.bin ({WEIGHTS_BIN_PATH.stat().st_size:,} bytes)")

    # 2. Vocabulary extraction
    cfg = json.loads(tokenizer.to_json())["config"]
    raw_word_index = json.loads(cfg["word_index"]) if isinstance(cfg["word_index"], str) else cfg["word_index"]
    num_words = metadata.get("vocabulary_size", 2500)

    # Filter to only vocabulary within limit
    word_index = {w: int(idx) for w, idx in raw_word_index.items() if int(idx) < num_words}
    index_word = {int(idx): w for w, idx in word_index.items()}

    vocab_data = {
        "num_words": num_words,
        "context_size": metadata.get("context_size", 20),
        "oov_token": "<OOV>",
        "oov_id": word_index.get("<OOV>", 1),
        "word_index": word_index,
        "index_word": index_word,
    }
    with open(VOCAB_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab_data, f, separators=(",", ":"))
    print(f"Saved tokenizer_vocab.json ({VOCAB_JSON_PATH.stat().st_size:,} bytes, {len(word_index)} words)")

    # 3. Generate test cases for automated verification
    test_prompts = [
        "the world as we",
        "it is better to",
        "the only way to",
        "success is not"
    ]
    test_cases = []
    context_size = metadata.get("context_size", 20)

    for prompt in test_prompts:
        seq = tokenizer.texts_to_sequences([prompt])[0]
        padded = pad_sequences([seq[-context_size:]], maxlen=context_size, padding="pre")
        preds = model.predict(padded, verbose=0)[0]
        top_indices = np.argsort(preds)[::-1]
        
        words = []
        for idx in top_indices:
            w = index_word.get(int(idx))
            if w and w != "<OOV>":
                words.append({"word": w, "token_id": int(idx), "probability": float(preds[idx])})
            if len(words) == 5:
                break
        test_cases.append({
            "prompt": prompt,
            "tokens": seq,
            "top_words": words
        })

    with open(TEST_CASES_PATH, "w", encoding="utf-8") as f:
        json.dump(test_cases, f, indent=2)
    print(f"Saved test_cases.json with {len(test_cases)} benchmarks.")


if __name__ == "__main__":
    main()

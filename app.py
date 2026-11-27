"""Interactive Streamlit interface for the next-word LSTM model."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "next_word_lstm.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
METADATA_PATH = BASE_DIR / "model_metadata.json"


st.set_page_config(
    page_title="WordFlow — Next Word Predictor",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading the language model…")
def load_predictor():
    """Load the trained LSTM, its tokenizer, and its model metadata once."""
    missing = [path.name for path in (MODEL_PATH, TOKENIZER_PATH, METADATA_PATH) if not path.exists()]
    if missing:
        message = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing model files: {message}. Run `python train_model.py` from the project folder."
        )

    model = load_model(MODEL_PATH, compile=False)
    tokenizer = tokenizer_from_json(TOKENIZER_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, tokenizer, metadata


def normalise_prompt(text: str) -> str:
    """Keep natural punctuation while collapsing accidental whitespace."""
    return re.sub(r"\s+", " ", text.strip())


def predict_words(model, tokenizer, metadata: dict[str, object], prompt: str, limit: int = 3):
    """Return the strongest usable predictions for a prompt."""
    clean_prompt = normalise_prompt(prompt)
    sequence = tokenizer.texts_to_sequences([clean_prompt])[0]
    if not sequence:
        return [], "I don't recognise any words in that prompt yet. Try a short, common phrase."

    context_size = int(metadata["context_size"])
    padded = pad_sequences([sequence[-context_size:]], maxlen=context_size, padding="pre")
    probabilities = model.predict(padded, verbose=0)[0]

    blocked = {None, "<OOV>"}
    words: list[tuple[str, float]] = []
    seen: set[str] = set()
    for token_id in np.argsort(probabilities)[::-1]:
        word = tokenizer.index_word.get(int(token_id))
        if word in blocked or word in seen or not word:
            continue
        seen.add(word)
        words.append((word, float(probabilities[token_id])))
        if len(words) == limit:
            break

    return words, None


def use_example(example: str) -> None:
    st.session_state.prompt = example
    st.session_state.should_predict = True


def continue_with(word: str) -> None:
    current = normalise_prompt(st.session_state.get("prompt", ""))
    st.session_state.prompt = f"{current} {word}".strip()
    st.session_state.should_predict = True


st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(circle at 12% 8%, rgba(63, 132, 255, .20), transparent 29rem),
          radial-gradient(circle at 89% 18%, rgba(160, 88, 255, .17), transparent 25rem),
          #07111f;
        color: #eef4ff;
      }
      .block-container { max-width: 1180px; padding-top: 3rem; padding-bottom: 3rem; }
      [data-testid="stHeader"] { background: transparent; }
      .hero-kicker { color: #83adff; font-weight: 700; font-size: .86rem; letter-spacing: .13em; text-transform: uppercase; }
      .hero-title { font-size: clamp(2.5rem, 6vw, 5.8rem); font-weight: 800; line-height: .95; letter-spacing: -.07em; margin: .4rem 0 1.1rem; }
      .hero-copy { color: #b6c6dc; font-size: 1.12rem; line-height: 1.7; max-width: 43rem; }
      .glass-card { background: rgba(12, 27, 48, .82); border: 1px solid rgba(156, 186, 230, .18); border-radius: 22px; padding: 1.3rem 1.35rem; box-shadow: 0 15px 42px rgba(0, 0, 0, .18); }
      .metric-value { color: #e9f2ff; font-size: 1.45rem; font-weight: 750; margin: 0; }
      .metric-label { color: #8ea7c9; font-size: .85rem; margin: .25rem 0 0; }
      .prediction-label { color: #86a6d9; font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; margin-bottom: .55rem; }
      .prediction-word { color: #ffffff; font-size: 1.65rem; font-weight: 750; margin: 0; }
      .prediction-score { color: #9aafd0; font-size: .9rem; margin-top: .35rem; }
      div[data-testid="stTextArea"] textarea { border-radius: 15px; background: rgba(7, 18, 33, .68); color: #eef4ff; border-color: rgba(145, 177, 225, .38); font-size: 1.05rem; }
      div.stButton > button { border-radius: 999px; border: 1px solid rgba(135, 176, 255, .45); background: rgba(32, 65, 108, .58); color: #f6f9ff; padding: .55rem 1rem; }
      div.stButton > button:hover { border-color: #98b9ff; background: rgba(56, 99, 161, .75); color: white; }
      div[data-testid="stForm"] button { background: linear-gradient(100deg, #4e83ff, #8b5cf6); border: 0; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    model, tokenizer, metadata = load_predictor()
except FileNotFoundError as error:
    st.error(str(error))
    st.code("python train_model.py", language="bash")
    st.stop()

hero, model_facts = st.columns([1.65, 1], gap="large")
with hero:
    st.markdown('<div class="hero-kicker">LSTM language model</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Let the sentence<br>find its next word.</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-copy">WordFlow predicts the most likely continuation of your writing using a neural network trained on a curated collection of quotations.</p>',
        unsafe_allow_html=True,
    )

with model_facts:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<p class="metric-value">{:,}</p><p class="metric-label">training phrases</p>'.format(int(metadata["training_examples"])), unsafe_allow_html=True)
    st.markdown('<hr style="border-color: rgba(156,186,230,.14); margin: 1rem 0;">', unsafe_allow_html=True)
    st.markdown('<p class="metric-value">{:,}</p><p class="metric-label">active vocabulary terms</p>'.format(int(metadata["vocabulary_size"]) - 1), unsafe_allow_html=True)
    st.markdown('<hr style="border-color: rgba(156,186,230,.14); margin: 1rem 0;">', unsafe_allow_html=True)
    st.markdown('<p class="metric-value">{} words</p><p class="metric-label">prediction context</p>'.format(int(metadata["context_size"])), unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
examples = ["the world as we", "it is better to", "the only way to", "success is not"]
example_columns = st.columns(len(examples))
for column, example in zip(example_columns, examples, strict=True):
    with column:
        st.button(f"Try: “{example}”", key=f"example-{example}", use_container_width=True, on_click=use_example, args=(example,))

if "prompt" not in st.session_state:
    st.session_state.prompt = "the world as we"

with st.form("prediction-form", clear_on_submit=False):
    prompt = st.text_area(
        "Your text",
        key="prompt",
        height=132,
        placeholder="Begin a sentence…",
        help="Use a few words for the most useful prediction.",
    )
    submitted = st.form_submit_button("Predict next word ✦", use_container_width=True)

if submitted:
    st.session_state.should_predict = True

if st.session_state.get("should_predict", False):
    cleaned = normalise_prompt(st.session_state.get("prompt", ""))
    if not cleaned:
        st.warning("Write a few words first, then ask for a prediction.")
    else:
        predictions, error = predict_words(model, tokenizer, metadata, cleaned)
        if error:
            st.info(error)
        elif predictions:
            st.markdown("### Suggested continuations")
            prediction_columns = st.columns(len(predictions))
            prompt_hash = abs(hash(cleaned)) % 100000
            for rank, (column, (word, probability)) in enumerate(zip(prediction_columns, predictions, strict=True), start=1):
                with column:
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="prediction-label">choice {rank}</div>', unsafe_allow_html=True)
                    st.markdown(f'<p class="prediction-word">{word}</p>', unsafe_allow_html=True)
                    st.markdown(f'<p class="prediction-score">confidence · {probability:.1%}</p>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.button(f"Continue with “{word}”", key=f"continue-{rank}-{word}-{prompt_hash}", use_container_width=True, on_click=continue_with, args=(word,))

st.markdown("<br><p style='color:#8197b9; text-align:center;'>Built with TensorFlow, an LSTM network, and Streamlit · Predictions are suggestions, not facts.</p>", unsafe_allow_html=True)

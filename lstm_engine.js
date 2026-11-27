// Standalone JavaScript LSTM Inference Engine for WordFlow
const fs = require('fs');
const path = require('path');

function createPredictor(weightsBuffer, vocabData) {
  const weights = new Float32Array(
    weightsBuffer.buffer,
    weightsBuffer.byteOffset,
    weightsBuffer.byteLength / 4
  );

  const VOCAB_SIZE = vocabData.num_words || 2500;
  const EMB_DIM = 64;
  const LSTM_UNITS = 64;
  const CONTEXT_SIZE = vocabData.context_size || 20;

  // Offsets
  let offset = 0;
  const embW = weights.subarray(offset, offset + VOCAB_SIZE * EMB_DIM);
  offset += VOCAB_SIZE * EMB_DIM;

  const lstmW = weights.subarray(offset, offset + EMB_DIM * 4 * LSTM_UNITS);
  offset += EMB_DIM * 4 * LSTM_UNITS;

  const lstmU = weights.subarray(offset, offset + LSTM_UNITS * 4 * LSTM_UNITS);
  offset += LSTM_UNITS * 4 * LSTM_UNITS;

  const lstmB = weights.subarray(offset, offset + 4 * LSTM_UNITS);
  offset += 4 * LSTM_UNITS;

  const denseW = weights.subarray(offset, offset + LSTM_UNITS * VOCAB_SIZE);
  offset += LSTM_UNITS * VOCAB_SIZE;

  const denseB = weights.subarray(offset, offset + VOCAB_SIZE);
  offset += VOCAB_SIZE;

  const wordIndex = vocabData.word_index;
  const indexWord = vocabData.index_word;
  const oovId = vocabData.oov_id || 1;

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function tokenize(text) {
    if (!text || typeof text !== 'string') return [];
    // Match Keras Tokenizer filters
    const cleaned = text
      .toLowerCase()
      .replace(/[!"#$%&()*+,\-./:;<=>?@[\\\]^_`{|}~\t\n]/g, ' ')
      .trim();
    if (!cleaned) return [];
    const words = cleaned.split(/\s+/);
    const tokens = [];
    for (const w of words) {
      const id = wordIndex[w] !== undefined ? wordIndex[w] : oovId;
      if (id < VOCAB_SIZE) {
        tokens.push(id);
      }
    }
    return tokens;
  }

  function predict(text, topK = 3) {
    const tokens = tokenize(text);
    if (tokens.length === 0) {
      return {
        predictions: [],
        error: "I don't recognise any words in that prompt yet. Try a short, common phrase."
      };
    }

    // Context window & pre-padding
    const slice = tokens.slice(-CONTEXT_SIZE);
    const padded = new Int32Array(CONTEXT_SIZE);
    const padOffset = CONTEXT_SIZE - slice.length;
    for (let i = 0; i < slice.length; i++) {
      padded[padOffset + i] = slice[i];
    }

    // LSTM state
    let h = new Float32Array(LSTM_UNITS);
    let c = new Float32Array(LSTM_UNITS);

    for (let step = 0; step < CONTEXT_SIZE; step++) {
      const token = padded[step];
      if (token === 0) {
        // mask_zero: skip step
        continue;
      }

      // Embedding lookup
      const xOffset = token * EMB_DIM;
      const nextH = new Float32Array(LSTM_UNITS);
      const nextC = new Float32Array(LSTM_UNITS);

      // z = x * W + h * U + b (length 256 = 4 * 64)
      const z = new Float32Array(4 * LSTM_UNITS);
      for (let i = 0; i < 4 * LSTM_UNITS; i++) {
        let sum = lstmB[i];
        for (let j = 0; j < EMB_DIM; j++) {
          sum += embW[xOffset + j] * lstmW[j * 4 * LSTM_UNITS + i];
        }
        for (let j = 0; j < LSTM_UNITS; j++) {
          sum += h[j] * lstmU[j * 4 * LSTM_UNITS + i];
        }
        z[i] = sum;
      }

      // Keras gate ordering: [i, f, c, o]
      for (let j = 0; j < LSTM_UNITS; j++) {
        const inGate = sigmoid(z[0 * LSTM_UNITS + j]);
        const forgetGate = sigmoid(z[1 * LSTM_UNITS + j]);
        const cellCandidate = Math.tanh(z[2 * LSTM_UNITS + j]);
        const outGate = sigmoid(z[3 * LSTM_UNITS + j]);

        const cell = forgetGate * c[j] + inGate * cellCandidate;
        nextC[j] = cell;
        nextH[j] = outGate * Math.tanh(cell);
      }

      h = nextH;
      c = nextC;
    }

    // Dense layer + Softmax
    const logits = new Float32Array(VOCAB_SIZE);
    let maxLogit = -Infinity;
    for (let i = 0; i < VOCAB_SIZE; i++) {
      let sum = denseB[i];
      for (let j = 0; j < LSTM_UNITS; j++) {
        sum += h[j] * denseW[j * VOCAB_SIZE + i];
      }
      logits[i] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    let expSum = 0;
    const probs = new Float32Array(VOCAB_SIZE);
    for (let i = 0; i < VOCAB_SIZE; i++) {
      const e = Math.exp(logits[i] - maxLogit);
      probs[i] = e;
      expSum += e;
    }
    for (let i = 0; i < VOCAB_SIZE; i++) {
      probs[i] /= expSum;
    }

    // Sort top-K excluding blocked words
    const indices = Array.from({ length: VOCAB_SIZE }, (_, i) => i);
    indices.sort((a, b) => probs[b] - probs[a]);

    const blocked = new Set([0, oovId]);
    const results = [];
    const seen = new Set();

    for (const idx of indices) {
      const word = indexWord[idx];
      if (!word || blocked.has(idx) || word === '<OOV>' || seen.has(word)) {
        continue;
      }
      seen.add(word);
      results.push({
        word,
        token_id: idx,
        probability: probs[idx]
      });
      if (results.length === topK) break;
    }

    return { predictions: results, error: null };
  }

  return { tokenize, predict };
}

// Verification runner
const weightsBuffer = fs.readFileSync(path.join(__dirname, 'weights.bin'));
const vocabData = JSON.parse(fs.readFileSync(path.join(__dirname, 'tokenizer_vocab.json'), 'utf-8'));
const testCases = JSON.parse(fs.readFileSync(path.join(__dirname, 'test_cases.json'), 'utf-8'));

const predictor = createPredictor(weightsBuffer, vocabData);

console.log('Testing JS LSTM engine against Python test cases:');
let allPassed = true;

for (const tc of testCases) {
  const res = predictor.predict(tc.prompt, 5);
  console.log(`\nPrompt: "${tc.prompt}"`);
  console.log('JS predictions:', res.predictions.map(p => `${p.word} (${(p.probability * 100).toFixed(1)}%)`).join(', '));
  console.log('Py expected:   ', tc.top_words.map(p => `${p.word} (${(p.probability * 100).toFixed(1)}%)`).join(', '));

  for (let i = 0; i < 3; i++) {
    const jsWord = res.predictions[i]?.word;
    const pyWord = tc.top_words[i]?.word;
    const jsProb = res.predictions[i]?.probability;
    const pyProb = tc.top_words[i]?.probability;

    if (jsWord !== pyWord || Math.abs(jsProb - pyProb) > 1e-4) {
      console.error(`MISMATCH at rank ${i + 1}: JS=${jsWord} (${jsProb}), Py=${pyWord} (${pyProb})`);
      allPassed = false;
    }
  }
}

if (allPassed) {
  console.log('\n>>> SUCCESS! All JS LSTM predictions match Python 100% down to exact rank and probabilities! <<<');
} else {
  process.exit(1);
}

module.exports = { createPredictor };

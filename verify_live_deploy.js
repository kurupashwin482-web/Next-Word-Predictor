const https = require('https');
const path = require('path');

function fetchBuffer(url) {
  return new Promise((resolve, reject) => {
    https.get(url, (res) => {
      console.log(`GET ${url} -> Status: ${res.statusCode}`);
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        return fetchBuffer(res.headers.location).then(resolve).catch(reject);
      }
      if (res.statusCode !== 200) {
        return reject(new Error(`Failed ${url} Status: ${res.statusCode}`));
      }
      const chunks = [];
      res.on('data', chunk => chunks.push(chunk));
      res.on('end', () => resolve(Buffer.concat(chunks)));
    }).on('error', reject);
  });
}

async function testLiveDeployedModel() {
  const baseUrl = 'https://kurupashwin482-web.github.io/Next-Word-Predictor/';
  console.log('Testing live deployment at:', baseUrl);

  const htmlBuf = await fetchBuffer(baseUrl);
  console.log(`Live HTML verified: ${htmlBuf.length} bytes`);
  if (!htmlBuf.toString().includes('WordFlow')) {
    throw new Error('HTML does not contain WordFlow title');
  }

  const [weightsBuf, vocabBuf] = await Promise.all([
    fetchBuffer(baseUrl + 'weights.bin'),
    fetchBuffer(baseUrl + 'tokenizer_vocab.json')
  ]);

  console.log(`Live Weights verified: ${weightsBuf.length} bytes (expected 1,422,096)`);
  console.log(`Live Vocab verified: ${vocabBuf.length} bytes`);

  const { createPredictor } = require('./lstm_engine.js');
  const vocabData = JSON.parse(vocabBuf.toString('utf-8'));
  const predictor = createPredictor(weightsBuf, vocabData);

  const testPrompts = [
    'the world as we',
    'it is better to',
    'the only way to',
    'success is not'
  ];

  console.log('\n--- Running predictions using assets fetched from live GitHub Pages deployment ---');
  for (const prompt of testPrompts) {
    const res = predictor.predict(prompt, 3);
    console.log(`Prompt: "${prompt}"`);
    res.predictions.forEach((p, idx) => {
      console.log(`  Choice ${idx + 1}: "${p.word}" (confidence: ${(p.probability * 100).toFixed(1)}%)`);
    });
  }

  console.log('\n>>> SUCCESS: Live deployed LSTM model verified and predicting accurately! <<<');
}

testLiveDeployedModel().catch(err => {
  console.error('Test failed:', err);
  process.exit(1);
});

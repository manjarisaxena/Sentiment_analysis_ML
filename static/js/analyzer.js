const input = document.getElementById('reviewInput');
const charCount = document.getElementById('charCount');
const analyzeBtn = document.getElementById('analyzeBtn');
const statusText = document.getElementById('statusText');
const resultBox = document.getElementById('resultBox');

input.addEventListener('input', () => {
  charCount.textContent = `${input.value.length} / 5000`;
});

document.querySelectorAll('.chip').forEach(chip => {
  chip.addEventListener('click', () => {
    input.value = chip.dataset.sample;
    charCount.textContent = `${input.value.length} / 5000`;
    input.focus();
  });
});

function renderResult(data) {
  const { label, emoji, confidence, scores, polarity } = data;

  document.getElementById('resultEmoji').textContent = emoji;
  document.getElementById('resultLabel').textContent = label;
  document.getElementById('resultLabel').style.color =
    label === 'Positive' ? 'var(--positive)' : label === 'Negative' ? 'var(--negative)' : 'var(--neutral)';
  document.getElementById('resultConf').textContent = `${Math.round(confidence * 100)}% confidence`;

  document.getElementById('meterMarker').style.left = `${polarity}%`;

  document.getElementById('barNeg').style.width = `${scores.Negative * 100}%`;
  document.getElementById('barNeu').style.width = `${scores.Neutral * 100}%`;
  document.getElementById('barPos').style.width = `${scores.Positive * 100}%`;
  document.getElementById('valNeg').textContent = `${Math.round(scores.Negative * 100)}%`;
  document.getElementById('valNeu').textContent = `${Math.round(scores.Neutral * 100)}%`;
  document.getElementById('valPos').textContent = `${Math.round(scores.Positive * 100)}%`;

  resultBox.classList.add('show');
}

async function analyze() {
  const text = input.value.trim();
  if (!text) {
    statusText.textContent = 'Type something first';
    setTimeout(() => statusText.textContent = '', 1800);
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<span class="spinner"></span> Analyzing...';

  try {
    const res = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Something went wrong');
    renderResult(data);
  } catch (err) {
    statusText.textContent = err.message;
    setTimeout(() => statusText.textContent = '', 2500);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = 'Analyze sentiment';
  }
}

analyzeBtn.addEventListener('click', analyze);
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) analyze();
});

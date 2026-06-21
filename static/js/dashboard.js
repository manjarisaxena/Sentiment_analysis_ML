const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const columnPicker = document.getElementById('columnPicker');
const columnSelect = document.getElementById('columnSelect');
const confirmColumnBtn = document.getElementById('confirmColumnBtn');
const sampleBtn = document.getElementById('sampleBtn');
const uploadStatus = document.getElementById('uploadStatus');
const emptyState = document.getElementById('emptyState');
const dashboardResults = document.getElementById('dashboardResults');

let pendingFile = null;
let allRows = [];
let donutChart = null;
let ratingChart = null;

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

async function handleFile(file) {
  if (!file.name.toLowerCase().endsWith('.csv')) {
    uploadStatus.textContent = '⚠️ Only .csv files are supported.';
    return;
  }
  pendingFile = file;
  uploadStatus.textContent = `Reading columns from ${file.name}...`;

  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/upload?columns_only=1', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Upload failed');

    columnSelect.innerHTML = data.columns.map(c =>
      `<option value="${c}" ${c === data.suggested ? 'selected' : ''}>${c}</option>`
    ).join('');
    columnPicker.style.display = 'block';
    uploadStatus.textContent = `Detected ${data.columns.length} columns. Suggested text column: "${data.suggested}"`;
  } catch (err) {
    uploadStatus.textContent = `⚠️ ${err.message}`;
  }
}

confirmColumnBtn.addEventListener('click', async () => {
  if (!pendingFile) return;
  await runBatchAnalysis(pendingFile, columnSelect.value);
});

sampleBtn.addEventListener('click', async () => {
  uploadStatus.textContent = 'Loading sample dataset...';
  try {
    const res = await fetch('/api/sample-dataset');
    if (!res.ok) throw new Error('Sample dataset unavailable');
    const blob = await res.blob();
    const file = new File([blob], 'sample_reviews.csv', { type: 'text/csv' });
    await runBatchAnalysis(file, null);
  } catch (err) {
    uploadStatus.textContent = `⚠️ ${err.message}`;
  }
});

async function runBatchAnalysis(file, column) {
  uploadStatus.innerHTML = '<span class="spinner"></span> Analyzing reviews, this can take a few seconds...';
  const formData = new FormData();
  formData.append('file', file);
  if (column) formData.append('column', column);

  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Analysis failed');

    uploadStatus.textContent = `✅ Analyzed ${data.total} reviews from column "${data.text_column}".`;
    renderDashboard(data);
  } catch (err) {
    uploadStatus.textContent = `⚠️ ${err.message}`;
  }
}

function renderDashboard(data) {
  emptyState.style.display = 'none';
  dashboardResults.style.display = 'block';
  allRows = data.rows.map(r => ({ ...r, _text: r[data.text_column] }));

  document.getElementById('kpiTotal').textContent = data.total;
  document.getElementById('kpiPos').textContent = `${data.summary.Positive || 0}%`;
  document.getElementById('kpiNeu').textContent = `${data.summary.Neutral || 0}%`;
  document.getElementById('kpiNeg').textContent = `${data.summary.Negative || 0}%`;

  renderDonut(data.summary);
  renderRatingChart(data.rating_by_sentiment);
  renderKeywords(data.keywords);
  renderTable(allRows);
}

function renderDonut(summary) {
  const ctx = document.getElementById('donutChart');
  if (donutChart) donutChart.destroy();
  donutChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Positive', 'Neutral', 'Negative'],
      datasets: [{
        data: [summary.Positive || 0, summary.Neutral || 0, summary.Negative || 0],
        backgroundColor: ['#2bd9b9', '#ffc857', '#ff5d73'],
        borderColor: '#1a212c',
        borderWidth: 3,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'bottom', labels: { color: '#9aa3b5', font: { family: 'Inter' } } } }
    }
  });
}

function renderRatingChart(ratingBySentiment) {
  const ctx = document.getElementById('ratingChart');
  if (ratingChart) ratingChart.destroy();

  if (!ratingBySentiment) {
    ctx.parentElement.innerHTML = '<p style="color:var(--text-faint); font-size:13px; padding-top:80px; text-align:center;">No rating column detected in this dataset.</p>';
    return;
  }

  const labels = Object.keys(ratingBySentiment);
  const values = Object.values(ratingBySentiment);
  const colors = labels.map(l => l === 'Positive' ? '#2bd9b9' : l === 'Negative' ? '#ff5d73' : '#ffc857');

  ratingChart = new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets: [{ label: 'Avg rating', data: values, backgroundColor: colors, borderRadius: 6 }] },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, max: 5, ticks: { color: '#9aa3b5' }, grid: { color: '#232a37' } },
        x: { ticks: { color: '#9aa3b5' }, grid: { display: false } }
      },
      plugins: { legend: { display: false } }
    }
  });
}

function renderKeywords(keywords) {
  const map = { Positive: 'kwPositive', Neutral: 'kwNeutral', Negative: 'kwNegative' };
  for (const [label, elId] of Object.entries(map)) {
    const el = document.getElementById(elId);
    const words = keywords[label] || [];
    el.innerHTML = words.length
      ? words.map(w => `<span class="keyword-pill">${w.word} · ${w.count}</span>`).join('')
      : '<span style="color:var(--text-faint); font-size:13px;">Not enough data</span>';
  }
}

function renderTable(rows) {
  const tbody = document.getElementById('resultsTableBody');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="3" style="text-align:center; color:var(--text-faint); padding:30px;">No results</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td class="review-cell">${escapeHtml(String(r._text || '').slice(0, 180))}</td>
      <td><span class="badge ${r.sentiment}">${r.sentiment}</span></td>
      <td>${Math.round((r.confidence || 0) * 100)}%</td>
    </tr>
  `).join('');
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

document.getElementById('searchInput').addEventListener('input', applyFilters);
document.getElementById('filterSelect').addEventListener('change', applyFilters);

function applyFilters() {
  const q = document.getElementById('searchInput').value.toLowerCase();
  const filter = document.getElementById('filterSelect').value;
  const filtered = allRows.filter(r => {
    const matchesSearch = String(r._text || '').toLowerCase().includes(q);
    const matchesFilter = filter === 'all' || r.sentiment === filter;
    return matchesSearch && matchesFilter;
  });
  renderTable(filtered);
}

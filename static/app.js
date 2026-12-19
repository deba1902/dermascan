// DermaScan page: pick an image, send it to /predict, show the answer.

const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const dropText = document.getElementById('dropText');
const preview = document.getElementById('preview');
const analyzeBtn = document.getElementById('analyze');
const result = document.getElementById('result');
const badge = document.getElementById('badge');
const score = document.getElementById('score');
const fill = document.getElementById('fill');
const heatmap = document.getElementById('heatmap');
const explain = document.getElementById('explain');
const errorBox = document.getElementById('error');

let currentFile = null;

function choose(file) {
  if (!file || !file.type.startsWith('image/')) return;

  currentFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  dropText.hidden = true;
  analyzeBtn.disabled = false;
  result.hidden = true;
  errorBox.hidden = true;
}

drop.addEventListener('dragover', (event) => {
  event.preventDefault();
  drop.classList.add('over');
});

drop.addEventListener('dragleave', () => drop.classList.remove('over'));

drop.addEventListener('drop', (event) => {
  event.preventDefault();
  drop.classList.remove('over');
  choose(event.dataTransfer.files[0]);
});

fileInput.addEventListener('change', (event) => choose(event.target.files[0]));

analyzeBtn.addEventListener('click', async () => {
  if (!currentFile) return;

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = 'Scoring...';
  errorBox.hidden = true;

  const body = new FormData();
  body.append('file', currentFile);

  try {
    const response = await fetch('/predict', { method: 'POST', body });
    const data = await response.json();

    if (!response.ok) throw new Error(data.detail || 'The server refused the image.');

    show(data);
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
    result.hidden = true;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = 'Analyze image';
  }
});

function show(data) {
  const percent = Math.round(data.score * 100);
  const malignant = data.answer === 'malignant';

  badge.textContent = malignant ? 'Malignant' : 'Benign';
  badge.style.background = malignant ? '#b02a2a' : '#0d6e63';
  score.textContent = percent + '% malignant, threshold ' + Math.round(data.threshold * 100) + '%';

  fill.style.width = percent + '%';
  fill.style.background = malignant ? '#b02a2a' : '#0d6e63';

  heatmap.src = 'data:image/png;base64,' + data.heatmap_png_base64;
  explain.textContent = data.explanation;

  result.hidden = false;
}

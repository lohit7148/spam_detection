const input = document.getElementById('message-input');
const charCount = document.getElementById('char-count');
const scanBtn = document.getElementById('scan-btn');
const statusPill = document.getElementById('status-pill');
const wave = document.getElementById('wave');
const waveLine = document.getElementById('wave-line');
const consoleEl = document.getElementById('console');
const resultEl = document.getElementById('result');
const resultBadge = document.getElementById('result-badge');
const resultLabel = document.getElementById('result-label');
const meterFill = document.getElementById('meter-fill');
const meterValue = document.getElementById('meter-value');
const signalsEl = document.getElementById('signals');

input.addEventListener('input', () => {
  charCount.textContent = input.value.length;
});

let waveAnimId = null;
function animateWave() {
  let t = 0;
  const points = 40;
  function frame() {
    t += 0.18;
    let pts = [];
    for (let i = 0; i <= points; i++) {
      const x = (600 / points) * i;
      const y = 30 + Math.sin(i * 0.5 + t) * 14 * Math.exp(-Math.abs(i - points / 2) / 18);
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    waveLine.setAttribute('points', pts.join(' '));
    waveAnimId = requestAnimationFrame(frame);
  }
  frame();
}
function stopWave() {
  if (waveAnimId) cancelAnimationFrame(waveAnimId);
  waveLine.setAttribute('points', '0,30 600,30');
}

function addLine(html, delay) {
  return new Promise((resolve) => {
    setTimeout(() => {
      const div = document.createElement('div');
      div.className = 'line';
      div.innerHTML = html;
      consoleEl.appendChild(div);
      resolve();
    }, delay);
  });
}

async function runScan() {
  const message = input.value.trim();
  if (!message) {
    input.focus();
    return;
  }

  scanBtn.disabled = true;
  resultEl.classList.remove('visible');
  consoleEl.innerHTML = '';
  statusPill.textContent = 'scanning';
  statusPill.className = 'status-pill scanning';
  wave.classList.add('active');
  animateWave();

  const steps = [
    ['<span>&gt; reading message</span>', 120],
    ['<span>&gt; cleaning text <span class="ok">ok</span></span>', 260],
    ['<span>&gt; extracting tf-idf features <span class="ok">ok</span></span>', 260],
    ['<span>&gt; running classifier&hellip;</span>', 300],
  ];

  let apiPromise = fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message })
  }).then(r => r.json()).catch(() => null);

  for (const [html, delay] of steps) {
    await addLine(html, delay);
  }

  const data = await apiPromise;

  stopWave();
  wave.classList.remove('active');
  scanBtn.disabled = false;

  if (!data || data.error) {
    await addLine('<span style="color:var(--spam)">&gt; error: could not reach scanner</span>', 100);
    statusPill.textContent = 'error';
    statusPill.className = 'status-pill';
    return;
  }

  const isSpam = data.is_spam;
  statusPill.textContent = isSpam ? 'spam detected' : 'looks clean';
  statusPill.className = 'status-pill ' + (isSpam ? 'done-spam' : 'done-ham');

  resultBadge.className = 'result-badge ' + (isSpam ? 'spam' : 'ham');
  resultLabel.textContent = data.label;

  meterFill.className = 'meter-fill ' + (isSpam ? 'spam' : 'ham');
  const conf = data.confidence != null ? data.confidence : 0;
  meterValue.textContent = conf + '%';
  requestAnimationFrame(() => { meterFill.style.width = conf + '%'; });

  signalsEl.innerHTML = '';
  if (data.signals && data.signals.length) {
    data.signals.forEach(s => {
      const chip = document.createElement('span');
      chip.className = 'signal-chip';
      chip.textContent = s;
      signalsEl.appendChild(chip);
    });
  } else {
    const chip = document.createElement('span');
    chip.className = 'signal-chip';
    chip.textContent = 'no obvious spam markers';
    signalsEl.appendChild(chip);
  }

  resultEl.classList.add('visible');
}

scanBtn.addEventListener('click', runScan);
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) runScan();
});

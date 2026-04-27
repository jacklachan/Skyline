// SKY-LINE GCS Dashboard — Clean Rewrite
// Accurate flight simulation + TensorFlow.js real object detection

const STATES = { CRUISE: 'CRUISE', AVOID: 'AVOID', LANDING_SEARCH: 'LANDING_SEARCH', ANALYSIS: 'ANALYSIS' };
let currentState = STATES.CRUISE;

// Flight dynamics
let distToWp = 120.0;
let currentAlt = 25.0;
let currentSpeed = 5.0;
let heading = 42;
let avoidTimer = 0;
let bgScrollY = 0;

// Charts
Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = "'JetBrains Mono', monospace";
const maxPts = 40;
const timeLabels = Array(maxPts).fill('');
const altData = Array(maxPts).fill(25.0);
const speedData = Array(maxPts).fill(5.0);
const chartOpts = {
    responsive: true, maintainAspectRatio: false, animation: { duration: 0 },
    plugins: { legend: { display: false } },
    scales: { x: { display: false }, y: { grid: { color: 'rgba(255,255,255,0.05)' }, border: { display: false } } }
};
const altChart = new Chart(document.getElementById('altChart').getContext('2d'), {
    type: 'line',
    data: { labels: timeLabels, datasets: [{ data: altData, borderColor: '#00e5ff', borderWidth: 2, tension: 0.4, pointRadius: 0, fill: true, backgroundColor: 'rgba(0,229,255,0.05)' }] },
    options: { ...chartOpts, scales: { ...chartOpts.scales, y: { ...chartOpts.scales.y, min: 20, max: 35 } }, plugins: { title: { display: true, text: 'ALTITUDE (m)', color: '#e2e8f0', font: { size: 10 } } } }
});
const speedChart = new Chart(document.getElementById('speedChart').getContext('2d'), {
    type: 'line',
    data: { labels: timeLabels, datasets: [{ data: speedData, borderColor: '#00ff88', borderWidth: 2, tension: 0.4, pointRadius: 0, fill: true, backgroundColor: 'rgba(0,255,136,0.05)' }] },
    options: { ...chartOpts, scales: { ...chartOpts.scales, y: { ...chartOpts.scales.y, min: 0, max: 8 } }, plugins: { title: { display: true, text: 'GROUND SPEED (m/s)', color: '#e2e8f0', font: { size: 10 } } } }
});

// --- Utilities ---
function logMsg(msg, type = 'info') {
    const term = document.getElementById('terminal');
    const line = document.createElement('div');
    line.className = 'log-line';
    const ts = new Date().toISOString().split('T')[1].substring(0, 8);
    const cls = { warn: 'log-warn', err: 'log-err', success: 'log-success' }[type] || 'log-info';
    line.innerHTML = `<span class="log-time">[${ts}]</span><span class="${cls}">${msg}</span>`;
    term.appendChild(line);
    term.scrollTop = term.scrollHeight;
    if (term.childElementCount > 50) term.removeChild(term.firstChild);
}

function setMode(mode) {
    const el = document.getElementById('flight-mode');
    el.textContent = mode;
    el.className = 'status-item mode-indicator';
    if (mode === 'AVOID') el.classList.add('avoid');
    else if (mode === 'LANDING_SEARCH') el.classList.add('landing');
    else if (mode === 'ANALYZING') el.classList.add('analyzing');
}

function clearBBoxes() {
    document.getElementById('sim-bbox').style.display = 'none';
    document.getElementById('static-bboxes').innerHTML = '';
}

function showThreat(cls, conf, score) {
    const list = document.getElementById('threat-list');
    const isDanger = score > 0.4;
    list.innerHTML = `
        <div class="threat-item ${isDanger ? 'danger' : ''}">
            <div class="threat-info">
                <span class="threat-class">${cls.toUpperCase()}</span>
                <span class="threat-meta">TRACKING | CONF: ${(conf * 100).toFixed(0)}%</span>
            </div>
            <div class="threat-score">${score.toFixed(2)}</div>
        </div>`;
}

function clearThreats() {
    document.getElementById('threat-list').innerHTML =
        '<div style="color: #64748b; text-align: center; margin-top: 20px; font-family: var(--font-mono); font-size: 0.8rem;">NO ACTIVE THREATS</div>';
}

// --- Init ---
logMsg('SKY-LINE GCS Initialised');
logMsg('Connected to telemetry stream (SIMULATED)');
logMsg('MAVLink Heartbeat OK');
clearThreats();

// Sim state for bbox
let simThreat = null; // { y }

// --- Main 10Hz Loop ---
setInterval(() => {
    document.getElementById('sys-time').textContent = new Date().toISOString().split('T')[1].split('.')[0] + ' UTC';
    if (currentState === STATES.ANALYSIS) return; // pause sim during image analysis

    // Telemetry noise
    currentAlt += (Math.random() - 0.5) * 0.2;
    currentSpeed += (Math.random() - 0.5) * 0.15;
    currentAlt = Math.max(22, Math.min(28, currentAlt));
    currentSpeed = Math.max(3, Math.min(6, currentSpeed));

    // Scroll background image to simulate forward flight
    bgScrollY += currentSpeed * 0.4;
    const bgImg = document.getElementById('bg-image');
    if (bgImg) bgImg.style.objectPosition = `center ${bgScrollY}px`;

    // State machine
    if (currentState === STATES.CRUISE) {
        distToWp -= currentSpeed * 0.08;
        heading += (Math.random() - 0.5) * 0.5;

        if (!simThreat && distToWp > 30 && Math.random() < 0.012) {
            // Spawn obstacle
            simThreat = { y: 15 };
            currentState = STATES.AVOID;
            avoidTimer = 40;
            logMsg('⚠ Obstacle detected in flight path!', 'warn');
            logMsg('Executing lateral avoidance manoeuvre');
            setMode('AVOID');
        }

        if (distToWp <= 0) {
            distToWp = 0;
            currentState = STATES.LANDING_SEARCH;
            logMsg('Waypoint reached. Transitioning to LANDING_SEARCH');
            setMode('LANDING_SEARCH');
        }
    }

    if (currentState === STATES.AVOID) {
        avoidTimer--;
        currentSpeed *= 0.97;
        heading -= 0.8;

        if (simThreat) {
            simThreat.y += 1.2; // threat scrolls down as drone moves
            const bbox = document.getElementById('sim-bbox');
            bbox.style.display = 'block';
            bbox.style.left = '35%';
            bbox.style.top = simThreat.y + '%';
            bbox.style.width = '25%';
            bbox.style.height = '25%';
            // Add jitter for realism
            const jx = (Math.random() - 0.5) * 3;
            const jy = (Math.random() - 0.5) * 3;
            bbox.style.transform = `translate(${jx}px, ${jy}px)`;
            bbox.querySelector('.label').textContent = `power_line ${(88 + Math.random() * 6).toFixed(0)}%`;
            bbox.style.borderColor = 'var(--danger)';
            bbox.querySelector('.label').style.backgroundColor = 'var(--danger)';
            showThreat('power_line', 0.91, 0.72);
        }

        if (avoidTimer <= 0 || (simThreat && simThreat.y > 85)) {
            simThreat = null;
            currentState = STATES.CRUISE;
            document.getElementById('sim-bbox').style.display = 'none';
            clearThreats();
            logMsg('✓ Path clear. Rejoining planned trajectory.', 'success');
            setMode('CRUISE');
        }
    }

    if (currentState === STATES.LANDING_SEARCH) {
        currentSpeed *= 0.97;
        currentAlt -= 0.05;
        heading += 0.5;

        if (Math.random() < 0.03) {
            logMsg('Scanning for landing site...', 'info');
        }
    }

    // Charts
    altData.push(currentAlt); altData.shift();
    speedData.push(currentSpeed); speedData.shift();
    altChart.update(); speedChart.update();

    // Nav stats
    document.getElementById('dist-wp').textContent = distToWp.toFixed(1) + 'm';
    document.getElementById('alt-val').textContent = currentAlt.toFixed(1) + 'm';
    document.getElementById('speed-val').textContent = currentSpeed.toFixed(1) + 'm/s';
    document.getElementById('hdg-val').textContent = (((heading % 360) + 360) % 360).toFixed(0).padStart(3, '0') + '°';
    document.getElementById('drone-marker').style.transform = `translate(-50%, 50%) rotate(${heading}deg)`;

}, 100);

// ================================================================
// TensorFlow.js COCO-SSD — Real Object Detection on Uploaded Images
// ================================================================
let cocoModel = null;
const modelBadge = document.getElementById('model-status');

(async () => {
    try {
        cocoModel = await cocoSsd.load();
        logMsg('✓ TensorFlow.js COCO-SSD model loaded', 'success');
        modelBadge.innerHTML = '<i class="fa-solid fa-brain"></i> MODEL READY';
        modelBadge.classList.add('ready');
    } catch (e) {
        logMsg('TF.js model failed to load: ' + e.message, 'err');
        modelBadge.innerHTML = '<i class="fa-solid fa-brain"></i> MODEL ERROR';
    }
})();

// --- File Upload ---
const vf = document.getElementById('video-feed');
const fileIn = document.getElementById('file-input');

// Click to upload
document.getElementById('upload-btn').addEventListener('click', () => fileIn.click());

// Drag & drop
vf.addEventListener('dragover', e => { e.preventDefault(); vf.classList.add('drag-over'); });
vf.addEventListener('dragleave', () => vf.classList.remove('drag-over'));
vf.addEventListener('drop', e => {
    e.preventDefault();
    vf.classList.remove('drag-over');
    if (e.dataTransfer.files.length) {
        fileIn.files = e.dataTransfer.files;
        fileIn.dispatchEvent(new Event('change'));
    }
});

fileIn.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    // Pause simulation
    currentState = STATES.ANALYSIS;
    setMode('ANALYZING');
    clearBBoxes();
    clearThreats();

    logMsg(`Loading frame: ${file.name}`);

    // Read file and display
    const url = URL.createObjectURL(file);
    const bgImg = document.getElementById('bg-image');
    bgImg.src = url;
    bgImg.style.objectFit = 'contain';
    bgImg.style.objectPosition = 'center';
    bgImg.style.background = '#0a0c11';

    // Show scan line
    document.getElementById('scan-line').style.display = 'block';
    logMsg('Running COCO-SSD inference...');

    // Wait for image to load
    await new Promise(resolve => { bgImg.onload = resolve; });

    if (!cocoModel) {
        logMsg('Model not loaded yet. Please wait.', 'err');
        document.getElementById('scan-line').style.display = 'none';
        return;
    }

    // Run real inference
    const predictions = await cocoModel.detect(bgImg);
    document.getElementById('scan-line').style.display = 'none';

    if (predictions.length === 0) {
        logMsg('Inference complete — no objects detected.', 'info');
        setMode('ANALYSIS DONE');
        return;
    }

    logMsg(`Inference complete — ${predictions.length} object(s) detected:`, 'success');

    // Map bounding boxes from image coords to container coords
    const containerW = vf.clientWidth;
    const containerH = vf.clientHeight;
    const imgW = bgImg.naturalWidth;
    const imgH = bgImg.naturalHeight;

    // object-fit: contain scaling
    const scale = Math.min(containerW / imgW, containerH / imgH);
    const scaledW = imgW * scale;
    const scaledH = imgH * scale;
    const offX = (containerW - scaledW) / 2;
    const offY = (containerH - scaledH) / 2;

    const threatItems = [];
    predictions.forEach(p => {
        const [bx, by, bw, bh] = p.bbox;
        const conf = p.score;

        logMsg(`  → ${p.class} (${(conf * 100).toFixed(1)}%)`, 'warn');

        const box = document.createElement('div');
        box.className = 'bounding-box';
        box.style.display = 'block';
        box.style.left = (offX + bx * scale) + 'px';
        box.style.top = (offY + by * scale) + 'px';
        box.style.width = (bw * scale) + 'px';
        box.style.height = (bh * scale) + 'px';
        box.style.borderColor = conf > 0.6 ? 'var(--danger)' : 'var(--warning)';
        box.style.backgroundColor = conf > 0.6 ? 'rgba(255,51,102,0.1)' : 'rgba(255,170,0,0.1)';
        box.innerHTML = `<span class="label" style="background:${conf > 0.6 ? 'var(--danger)' : 'var(--warning)'};">${p.class} ${(conf * 100).toFixed(0)}%</span>`;
        document.getElementById('static-bboxes').appendChild(box);

        threatItems.push({ cls: p.class, conf, score: conf * 0.95 });
    });

    // Show all threats in panel
    const list = document.getElementById('threat-list');
    list.innerHTML = '';
    threatItems.forEach(t => {
        const isDanger = t.score > 0.5;
        const item = document.createElement('div');
        item.className = `threat-item ${isDanger ? 'danger' : ''}`;
        item.innerHTML = `
            <div class="threat-info">
                <span class="threat-class">${t.cls.toUpperCase()}</span>
                <span class="threat-meta">DETECTED | CONF: ${(t.conf * 100).toFixed(0)}%</span>
            </div>
            <div class="threat-score">${t.score.toFixed(2)}</div>`;
        list.appendChild(item);
    });

    setMode('ANALYSIS DONE');
});

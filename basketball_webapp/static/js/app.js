/**
 * Basketball Analysis Dashboard - Frontend Logic
 * Fixes: state reset on new video, scrolling, model selector, loading overlay
 */

const state = {
    currentScreen: 'upload',
    isProcessing: false,
    uploadedFile: null,
    score: { team_0: 0, team_1: 0 },
    statusInterval: null,
    results: null,
    videoInfo: null,
    pipelineAvailable: false,
    selectedModel: null,
    teamDescriptions: {
        team0: 'yellow',
        team1: 'dark blue',
    },
    models: [],
};

const STEP_MAP = {
    'detection & tracking': 'detection', 'detection': 'detection', 'tracking': 'tracking',
    'trajectory': 'tracking', 'possession': 'tracking',
    'shot': 'shots', 'shots': 'shots',
    'landmark': 'landmarks', 'court landmark': 'landmarks',
    'homography': 'homography',
    're-encoding': 'encoding', 'dashboard': 'encoding', 'complete': 'encoding',
};

const elements = {
    navItems:         document.querySelectorAll('.nav-item'),
    screens:          document.querySelectorAll('.screen'),
    pageTitle:        document.getElementById('pageTitle'),
    uploadArea:       document.getElementById('uploadArea'),
    fileInput:        document.getElementById('fileInput'),
    uploadedFile:     document.getElementById('uploadedFile'),
    fileName:         document.getElementById('fileName'),
    fileIcon:         document.getElementById('fileIcon'),
    fileStatus:       document.getElementById('fileStatus'),
    fileMeta:         document.getElementById('fileMeta'),
    processBtn:       document.getElementById('processBtn'),
    progressPanel:    document.getElementById('progressPanel'),
    previewPanel:     document.getElementById('previewPanel'),
    previewVideo:     document.getElementById('previewVideo'),
    progressBar:      document.getElementById('progressBar'),
    progressText:     document.getElementById('progressText'),
    stepIndicator:    document.getElementById('stepIndicator'),
    logContent:       document.getElementById('logContent'),
    scoreTeam0:       document.getElementById('scoreTeam0'),
    scoreTeam1:       document.getElementById('scoreTeam1'),
    processingStatus: document.getElementById('processingStatus'),
    modelSelector:    document.getElementById('modelSelector'),
    modelGrid:        document.getElementById('modelGrid'),
};

// =============================================================================
//  NAVIGATION
// =============================================================================
function initNavigation() {
    elements.navItems.forEach(item => {
        item.addEventListener('click', () => switchScreen(item.dataset.screen));
    });
}

function switchScreen(screenId) {
    elements.navItems.forEach(item => item.classList.toggle('active', item.dataset.screen === screenId));
    elements.screens.forEach(screen => screen.classList.toggle('active', screen.id === `screen-${screenId}`));
    const titles = {
        upload: 'Upload Video',
        tracking: 'Detection & Tracking',
        landmarks: 'Court Landmarks',
        dashboard: 'Analytics Dashboard'
    };
    elements.pageTitle.textContent = titles[screenId] || 'Basketball Analysis';
    state.currentScreen = screenId;
    if (screenId === 'dashboard' && state.results) loadReports();
}

// =============================================================================
//  UPLOAD
// =============================================================================
function initUpload() {
    // Click is handled natively by <label for="fileInput"> in HTML — no JS click handler needed
    if (!elements.uploadArea || !elements.fileInput) {
        console.error('Upload elements not found in DOM');
        return;
    }
    elements.uploadArea.addEventListener('dragover', e => {
        e.preventDefault(); elements.uploadArea.classList.add('dragover');
    });
    elements.uploadArea.addEventListener('dragleave', () => {
        elements.uploadArea.classList.remove('dragover');
    });
    elements.uploadArea.addEventListener('drop', e => {
        e.preventDefault(); elements.uploadArea.classList.remove('dragover');
        if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });
    elements.fileInput.addEventListener('change', e => {
        if (e.target.files.length) handleFile(e.target.files[0]);
    });
}

async function handleFile(file) {
    resetForNewVideo();  // FIX 1: clear everything before new upload
    const formData = new FormData();
    formData.append('file', file);
    try {
        const response = await fetch('/upload', { method: 'POST', body: formData });
        const data = await response.json();
        if (data.success) {
            state.uploadedFile = data;
            state.videoInfo = data.video_info;
            state.pipelineAvailable = data.pipeline_available;
            showUploadedFile(data.filename, data.is_video, data.video_info);
            if (data.is_video) showVideoPreview();
            updatePipelineBadge(data.pipeline_available);
            showModelSelector();  // FIX 3: show model selector after upload
        } else {
            alert('Upload failed: ' + data.error);
        }
    } catch (err) {
        console.error('Upload error:', err);
        alert('Upload failed. Please try again.');
    }
}

// FIX 1: Reset all state + video players when new video is selected
function resetForNewVideo() {
    state.results = null;
    state.selectedModel = null;
    state.teamDescriptions = {
        team0: 'yellow',
        team1: 'dark blue',
    };

    // Restore upload area to initial state
    if (elements.uploadArea)   elements.uploadArea.classList.remove('hidden');
    if (elements.uploadedFile) elements.uploadedFile.classList.add('hidden');
    if (elements.previewPanel) elements.previewPanel.classList.add('hidden');
    if (elements.progressPanel) elements.progressPanel.classList.add('hidden');

    // Clear all video players
    ['trackingVideo', 'landmarksVideo', 'finalVideo', 'previewVideo'].forEach(id => {
        const v = document.getElementById(id);
        if (!v) return;
        v.pause(); v.removeAttribute('src');
        while (v.firstChild) v.removeChild(v.firstChild);
        v.load();
    });
    // Re-lock nav
    document.querySelectorAll('.nav-item:not([data-screen="upload"])').forEach(item => {
        item.style.opacity = '0.5'; item.style.pointerEvents = 'none';
    });
    if (elements.processBtn) {
        elements.processBtn.disabled = false;
        elements.processBtn.innerHTML = '<i class="fas fa-play"></i> Start Analysis';
    }
    if (elements.modelSelector) elements.modelSelector.classList.add('hidden');
    const teamConfig = document.getElementById('teamConfig');
    if (teamConfig) teamConfig.classList.add('hidden');
    const t0 = document.getElementById('team0Desc');
    const t1 = document.getElementById('team1Desc');
    if (t0) t0.value = state.teamDescriptions.team0;
    if (t1) t1.value = state.teamDescriptions.team1;
    hideOverlay();
}

function updatePipelineBadge(available) {
    const badge = document.getElementById('pipelineBadge');
    const statusText = document.getElementById('pipelineStatus');
    if (!badge || !statusText) return;
    if (available) {
        statusText.textContent = 'AI Pipeline Ready'; badge.style.color = '#00FF88';
        badge.querySelector('i').className = 'fas fa-check-circle';
    } else {
        statusText.textContent = 'DEMO MODE (No AI)'; badge.style.color = '#FF8C00';
        badge.querySelector('i').className = 'fas fa-exclamation-triangle';
    }
}

function showUploadedFile(filename, isVideo, videoInfo) {
    elements.uploadArea.classList.add('hidden');
    elements.uploadedFile.classList.remove('hidden');
    elements.fileName.textContent = filename;
    elements.fileIcon.className = isVideo ? 'fas fa-file-video' : 'fas fa-file-image';
    elements.fileStatus.textContent = 'Ready for processing';
    if (videoInfo && videoInfo.frames) {
        elements.fileMeta.textContent =
            `${videoInfo.width}×${videoInfo.height} • ${videoInfo.fps} FPS • ${videoInfo.frames} frames • ${videoInfo.duration}s`;
    }
}

function showVideoPreview() {
    elements.previewPanel.classList.remove('hidden');
    const v = elements.previewVideo;
    v.removeAttribute('src');
    while (v.firstChild) v.removeChild(v.firstChild);
    const src = document.createElement('source');
    src.src = '/uploaded_video?t=' + Date.now(); src.type = 'video/mp4';
    v.appendChild(src); v.load();
}

// =============================================================================
//  FIX 3: MODEL SELECTOR
// =============================================================================
async function loadModels() {
    try {
        const res = await fetch('/models');
        state.models = await res.json();
    } catch (e) { state.models = []; }
}

function showModelSelector() {
    if (!elements.modelSelector || !elements.modelGrid) return;
    elements.modelSelector.classList.remove('hidden');

    // Also show team config
    const teamConfig = document.getElementById('teamConfig');
    if (teamConfig) teamConfig.classList.remove('hidden');

    if (!state.models || state.models.length === 0) {
        elements.modelGrid.innerHTML = '<div class="model-none"><i class="fas fa-exclamation-circle"></i> No model weights found. The trained weights are private: put your own .pt files in models/weights/ and reload.</div>';
        return;
    }

    elements.modelGrid.innerHTML = state.models.map((m, i) => `
        <div class="model-card ${i === 0 ? 'selected' : ''}" onclick="selectModel(this)" data-path="${escHtml(m.path)}">
            <div class="model-card-icon"><i class="fas fa-brain"></i></div>
            <div class="model-card-info">
                <span class="model-card-name" title="${m.filename}">${m.name}</span>
                <span class="model-card-size">${m.size_mb} MB</span>
            </div>
            <i class="fas fa-check-circle model-card-check"></i>
        </div>
    `).join('');

    if (state.models.length > 0) state.selectedModel = state.models[0].path;
}

function selectModel(card) {
    document.querySelectorAll('.model-card').forEach(c => c.classList.remove('selected'));
    card.classList.add('selected');
    state.selectedModel = card.dataset.path;
}

// =============================================================================
//  FIX 4: PIPELINE LOADING OVERLAY
// =============================================================================
function showOverlay() {
    const ov = document.getElementById('pipelineOverlay');
    if (!ov) return;
    document.getElementById('overlayProcessing').style.display = 'block';
    document.getElementById('overlayComplete').classList.remove('show');
    // Reset step indicators
    ['detection','tracking','shots','landmarks','homography','encoding'].forEach(k => {
        const el = document.getElementById(`ostep-${k}`);
        if (el) { el.classList.remove('active','done'); }
    });
    ov.classList.add('active');
}

function hideOverlay() {
    const ov = document.getElementById('pipelineOverlay');
    if (ov) ov.classList.remove('active');
}

function showOverlayComplete() {
    document.getElementById('overlayProcessing').style.display = 'none';
    document.getElementById('overlayComplete').classList.add('show');
}

function onOverlayViewResults() {
    hideOverlay();
    document.querySelectorAll('.nav-item').forEach(item => {
        item.style.opacity = '1'; item.style.pointerEvents = 'auto';
    });
    switchScreen('tracking');
}

function updateOverlay(status) {
    const fill = document.getElementById('overlayProgressFill');
    const pct  = document.getElementById('overlayProgressPct');
    if (fill) fill.style.width = `${status.progress}%`;
    if (pct)  pct.textContent  = `${status.progress}%`;

    const stepEl = document.getElementById('overlayStep');
    if (stepEl && status.current_step) stepEl.textContent = status.current_step;

    // Determine which step is active
    const stepLower = (status.current_step || '').toLowerCase();
    let activeStep = null;
    for (const [keyword, stepId] of Object.entries(STEP_MAP)) {
        if (stepLower.includes(keyword)) { activeStep = stepId; break; }
    }
    const stepOrder = ['detection','tracking','shots','landmarks','homography','encoding'];
    const activeIdx = stepOrder.indexOf(activeStep);
    stepOrder.forEach((key, idx) => {
        const el = document.getElementById(`ostep-${key}`);
        if (!el) return;
        el.classList.remove('active','done');
        if (activeIdx >= 0) {
            if (idx === activeIdx)       el.classList.add('active');
            else if (idx < activeIdx)    el.classList.add('done');
        }
    });

    // Log tail
    const logEl = document.getElementById('overlayLog');
    if (logEl && status.logs && status.logs.length) {
        const tail = status.logs.slice(-5);
        logEl.innerHTML = tail.map((line, i) =>
            `<div class="overlay-log-line ${i === tail.length-1 ? 'latest' : ''}">${escHtml(line)}</div>`
        ).join('');
    }
}

function togglePipelineLog() {
    const panel = document.getElementById('trackingLogPanel');
    const chevron = document.getElementById('logChevron');
    if (!panel) return;
    const open = panel.style.display === 'none';
    panel.style.display = open ? 'block' : 'none';
    if (chevron) chevron.className = open ? 'fas fa-chevron-up' : 'fas fa-chevron-down';
    if (open) populateTrackingLog();
}

function populateTrackingLog() {
    fetch('/status').then(r => r.json()).then(status => {
        const el = document.getElementById('trackingLogContent');
        if (!el || !status.logs) return;
        el.innerHTML = status.logs.map(line => {
            const color = line.includes('❌') ? 'var(--accent-red)' :
                          line.includes('✅') ? 'var(--accent-green)' : 'var(--text-muted)';
            return `<div style="color:${color}">${escHtml(line)}</div>`;
        }).join('');
        el.scrollTop = el.scrollHeight;
    });
}

function escHtml(t) {
    return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// =============================================================================
//  PROCESSING
// =============================================================================
async function startProcessing() {
    if (!state.uploadedFile) return;
    elements.processBtn.disabled = true;
    elements.processBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Starting...';
    showOverlay();

    // Read jersey color from inputs and assemble full CLIP sentence
    const team0Input = document.getElementById('team0Desc');
    const team1Input = document.getElementById('team1Desc');
    const team0Color = (team0Input && team0Input.value.trim()) || state.teamDescriptions.team0;
    const team1Color = (team1Input && team1Input.value.trim()) || state.teamDescriptions.team1;
    const team0Desc  = `a basketball player wearing a ${team0Color} jersey`;
    const team1Desc  = `a basketball player wearing a ${team1Color} jersey`;
    state.teamDescriptions = { team0: team0Color, team1: team1Color };

    try {
        const response = await fetch('/process', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                model_path: state.selectedModel,
                team_0_desc: team0Desc,
                team_1_desc: team1Desc,
            })
        });
        const data = await response.json();
        if (data.success) {
            state.isProcessing = true;
            updateProcessingStatus('processing');
            startStatusPolling();
        } else {
            hideOverlay();
            elements.processBtn.disabled = false;
            elements.processBtn.innerHTML = '<i class="fas fa-play"></i> Start Analysis';
            alert('Could not start: ' + (data.error || 'unknown error'));
        }
    } catch (err) {
        console.error('Process error:', err);
        hideOverlay();
        elements.processBtn.disabled = false;
        elements.processBtn.innerHTML = '<i class="fas fa-play"></i> Start Analysis';
    }
}

function startStatusPolling() {
    if (state.statusInterval) clearInterval(state.statusInterval);
    state.statusInterval = setInterval(async () => {
        try {
            const status = await fetch('/status').then(r => r.json());
            updateOverlay(status);
            updateProgressUI(status);

            if (!status.is_processing && status.error) {
                clearInterval(state.statusInterval);
                state.isProcessing = false;
                updateProcessingStatus('idle');
                hideOverlay();
                elements.processBtn.disabled = false;
                elements.processBtn.innerHTML = '<i class="fas fa-play"></i> Start Analysis';
                alert('Analysis failed: ' + status.error);
                return;
            }

            if (!status.is_processing && status.has_results) {
                clearInterval(state.statusInterval);
                state.isProcessing = false;
                updateProcessingStatus('idle');
                elements.processBtn.innerHTML = '<i class="fas fa-check"></i> Complete!';
                state.results = await fetch('/results').then(r => r.json());
                loadAllVideoSources();  // FIX 1: fresh sources for new video
                loadReports();
                showOverlayComplete();  // FIX 4: show completion
            }
        } catch (err) { console.error('Poll error:', err); }
    }, 1500);
}

function updateProgressUI(status) {
    if (elements.progressBar)  elements.progressBar.style.setProperty('--progress', `${status.progress}%`);
    if (elements.progressText) elements.progressText.textContent = `${status.progress}%`;
    if (elements.stepIndicator && status.current_step) elements.stepIndicator.textContent = status.current_step;
    if (status.logs && elements.logContent) {
        elements.logContent.innerHTML = status.logs.map(l => `<div class="log-line">${escHtml(l)}</div>`).join('');
        elements.logContent.scrollTop = elements.logContent.scrollHeight;
    }
    if (status.score) {
        if (elements.scoreTeam0) elements.scoreTeam0.textContent = status.score.team_0;
        if (elements.scoreTeam1) elements.scoreTeam1.textContent = status.score.team_1;
    }
}

function updateProcessingStatus(status) {
    const dot  = document.querySelector('.status-dot');
    const text = document.querySelector('.processing-status span');
    if (dot)  dot.className = 'status-dot ' + status;
    if (text) text.textContent = status === 'processing' ? 'Processing...' : 'Ready';
}

// FIX: trackingVideo → possession video (tracking_possession.mp4)
// FIX: removed homographyVideo (tab deleted)
function loadAllVideoSources() {
    const t = Date.now();
    const sources = {
        trackingVideo:  `/video/possession?t=${t}`,  // tracking_possession.mp4
        landmarksVideo: `/video/landmarks?t=${t}`,
        finalVideo:     `/video/final?t=${t}`
    };
    Object.entries(sources).forEach(([id, src]) => {
        const v = document.getElementById(id);
        if (!v) return;
        v.pause(); v.removeAttribute('src');
        while (v.firstChild) v.removeChild(v.firstChild);
        const s = document.createElement('source');
        s.src = src; s.type = 'video/mp4';
        v.appendChild(s); v.load();
    });
}

// =============================================================================
//  PLAYER STATISTICS (Tracking Tab Sidebar)
// =============================================================================
// Shown wherever the analysis produced no value.
const NO_DATA = '—';

function setText(id, value, suffix = '') {
    const el = document.getElementById(id);
    if (el) el.textContent = value === null || value === undefined ? NO_DATA : `${value}${suffix}`;
}

function fetchReport(name) {
    return fetch(`/analytics/${name}`).then(r => r.json()).catch(() => ({ available: false }));
}

function teamName(team) {
    return team === 0 ? 'Yellow' : team === 1 ? 'Blue' : NO_DATA;
}

function playerTeam(label) {
    const t = (label || '').toLowerCase();
    if (t === 't1' || t === 'team 0') return 0;
    if (t === 't2' || t === 'team 1') return 1;
    return null;
}

function emptyRow(columns, text) {
    return `<tr><td colspan="${columns}" class="empty">${text}</td></tr>`;
}

// Fill every panel from the files the pipeline wrote.
async function loadReports() {
    const [possession, shots, landmarks, playerReport] = await Promise.all(
        ['possession', 'shots', 'landmarks', 'player_stats'].map(fetchReport)
    );
    const players = playerReport.players || [];
    const stats = (state.results && state.results.stats) || {};

    setText('dashPlayers', stats.players_detected);
    setText('dashShots', stats.shots_made);
    setText('dashSpeed', stats.avg_speed_m_s);
    setText('dashDistance', stats.total_distance_m);
    setText('playersCount', stats.players_detected, ' Players');
    setText('totalFrames', stats.total_frames);
    setText('fps', stats.fps);
    const video = state.videoInfo;
    setText('resolution', video && video.width ? `${video.width}×${video.height}` : null);

    updatePossession(possession);
    updateShots(shots.available ? shots.made_shots : null);
    updateCourt(landmarks);
    updatePlayerTables(players);
    drawSpeedChart(players);
}

function updatePlayerTables(players) {
    const sidebar = document.getElementById('playerStatsBody');
    const report  = document.getElementById('distanceTableBody');
    const show = (v, unit) => v === null ? NO_DATA : `${v.toFixed(1)}<span style="color:var(--text-muted);font-size:10px"> ${unit}</span>`;

    if (sidebar) sidebar.innerHTML = players.map(p => {
        const team = playerTeam(p.team);
        return `<tr>
            <td>${escHtml(p.id)}</td>
            <td><span class="ps-team-badge ps-team-${team === null ? 'unknown' : team}">${teamName(team)}</span></td>
            <td class="dist-val">${show(p.distance_m, 'm')}</td>
            <td class="speed-val">${show(p.speed_m_s, 'm/s')}</td>
        </tr>`;
    }).join('') || emptyRow(4, 'No player data');

    if (report) report.innerHTML = players.map(p => `<tr>
        <td>${escHtml(p.id)}</td><td>${show(p.distance_m, 'm')}</td><td>${show(p.speed_m_s, 'm/s')}</td>
    </tr>`).join('') || emptyRow(3, 'No player data');
}

async function updateScore(team, action) {
    try {
        if (action === 'reset') {
            await fetch('/score', { method:'POST', headers:{'Content-Type':'application/json'},
                body: JSON.stringify({action:'reset'}) });
            if (elements.scoreTeam0) elements.scoreTeam0.textContent = '0';
            if (elements.scoreTeam1) elements.scoreTeam1.textContent = '0';
            return;
        }
        const data = await fetch('/score', { method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({team, action}) }).then(r => r.json());
        if (data.success) {
            if (elements.scoreTeam0) elements.scoreTeam0.textContent = data.score.team_0;
            if (elements.scoreTeam1) elements.scoreTeam1.textContent = data.score.team_1;
            const el = document.getElementById(team === 'team_0' ? 'scoreTeam0' : 'scoreTeam1');
            if (el) { el.style.transform = 'scale(1.4)'; setTimeout(() => el.style.transform = '', 200); }
        }
    } catch (err) { console.error('Score error:', err); }
}

// =============================================================================
//  DASHBOARD
// =============================================================================
function updatePossession(p) {
    const t0 = p.available ? p.team_0_pct : null;
    const t1 = p.available ? p.team_1_pct : null;
    const c = 2 * Math.PI * 80;

    // The second segment starts where the first one ends.
    const d0 = document.getElementById('donutTeam0'), d1 = document.getElementById('donutTeam1');
    if (d0) { d0.style.strokeDasharray = `${c * (t0 || 0) / 100} ${c}`; d0.style.strokeDashoffset = 0; }
    if (d1) { d1.style.strokeDasharray = `${c * (t1 || 0) / 100} ${c}`; d1.style.strokeDashoffset = -c * (t0 || 0) / 100; }

    const text = v => v === null ? null : Math.round(v);
    setText('donutPct', text(t0), '%');
    setText('legendTeam0', text(t0), '%');
    setText('legendTeam1', text(t1), '%');
    setText('possessionText0', text(t0), '%');
    setText('possessionText1', text(t1), '%');
    const b0 = document.getElementById('possessionBar0'), b1 = document.getElementById('possessionBar1');
    if (b0) b0.style.width = `${t0 === null ? 50 : t0}%`;
    if (b1) b1.style.width = `${t1 === null ? 50 : t1}%`;
}

// `shots` is null when there is no report, and [] when no shot was made.
function updateShots(shots) {
    const list  = document.getElementById('shotsList');
    const table = document.getElementById('shotTableBody');
    const made  = team => (shots || []).filter(s => s.team === team).length;
    const team0 = made(0), team1 = made(1), total = team0 + team1;
    const pct0  = total ? team0 / total * 100 : 50;

    setText('shotCountTeam0', shots ? team0 : null);
    setText('shotCountTeam1', shots ? team1 : null);
    setText('shotPropLabelTeam0', total ? Math.round(pct0) : null, '%');
    setText('shotPropLabelTeam1', total ? Math.round(100 - pct0) : null, '%');
    const bar0 = document.getElementById('shotPropTeam0'), bar1 = document.getElementById('shotPropTeam1');
    if (bar0) bar0.style.width = `${pct0}%`;
    if (bar1) bar1.style.width = `${100 - pct0}%`;

    const none = shots ? 'No shots detected' : 'No results yet';
    const color = team => team === 0 ? '#FF8C00' : team === 1 ? '#2E6BAA' : '#888888';
    if (list) list.innerHTML = (shots || []).map((s, i) => `<div class="shot-item">
        <div class="shot-num">${i + 1}</div>
        <div class="shot-info">
            <span class="shot-time">Frames ${escHtml(s.frames)}</span>
            <span class="shot-team-tag" style="background:${color(s.team)}22;color:${color(s.team)}">${teamName(s.team)}</span>
        </div>
        <span class="shot-conf">${(s.confidence * 100).toFixed(0)}%</span>
    </div>`).join('') || `<div class="empty-state">${none}</div>`;
    if (table) table.innerHTML = (shots || []).map((s, i) => `<tr>
        <td>${i + 1}</td><td>${escHtml(s.frames)}</td>
        <td><span style="color:${color(s.team)}">${teamName(s.team)}</span></td>
        <td>${(s.confidence * 100).toFixed(0)}%</td>
        <td><span style="color:var(--accent-green)">✓ Made</span></td>
    </tr>`).join('') || emptyRow(5, none);
}

// Share of frames in which the court was found. This is not an accuracy score.
function updateCourt(court) {
    const pct = court.available ? court.visible_pct : null;
    const ring = document.getElementById('courtCircle');
    if (ring) {
        ring.style.opacity = pct ? 1 : 0;
        ring.style.strokeDasharray = 2 * Math.PI * 45;
        ring.style.strokeDashoffset = 2 * Math.PI * 45 * (1 - (pct || 0) / 100);
    }
    setText('courtValue', pct, '%');
    setText('courtFrames', court.available ? `${court.frames_with_court} / ${court.total_frames}` : null);
    setText('courtKeypoints', court.available ? court.avg_keypoints : null);
}

function drawSpeedChart(players) {
    const canvas = document.getElementById('speedChart');
    if (!canvas) return;
    const ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
    const data = players.filter(p => p.speed_m_s !== null);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'center';
    if (!data.length) {
        ctx.fillStyle = 'rgba(255,255,255,0.5)';
        ctx.fillText('No results yet', w / 2, h / 2);
        return;
    }

    const top = 20, bottom = h - 36, left = 40;
    const max = Math.ceil(Math.max(...data.map(p => p.speed_m_s))) || 1;
    for (let i = 0; i <= 4; i++) {
        const y = bottom - (bottom - top) * i / 4;
        ctx.strokeStyle = 'rgba(255,255,255,0.08)';
        ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(w - 10, y); ctx.stroke();
        ctx.fillStyle = 'rgba(255,255,255,0.5)';
        ctx.fillText((max * i / 4).toFixed(1), left - 18, y + 4);
    }
    const slot = (w - left - 10) / data.length, bar = Math.min(36, slot * 0.6);
    data.forEach((p, i) => {
        const x = left + slot * (i + 0.5), height = (bottom - top) * p.speed_m_s / max;
        const team = playerTeam(p.team);
        ctx.fillStyle = team === 0 ? '#FF8C00' : team === 1 ? '#2E6BAA' : '#888888';
        ctx.fillRect(x - bar / 2, bottom - height, bar, height);
        ctx.fillStyle = 'rgba(255,255,255,0.8)';
        ctx.fillText(p.speed_m_s.toFixed(1), x, bottom - height - 5);
        ctx.fillText(`#${p.id}`, x, bottom + 15);
    });
}

// =============================================================================
//  INIT
// =============================================================================
document.addEventListener('DOMContentLoaded', async () => {
    initNavigation();
    initUpload();
    loadReports();
    await loadModels();  // FIX 3: pre-load model list
    fetch('/status').then(r=>r.json()).then(s=>updatePipelineBadge(s.pipeline_available)).catch(()=>{
        const st=document.getElementById('pipelineStatus'); if(st) st.textContent='Offline';
    });
    document.querySelectorAll('.nav-item:not([data-screen="upload"])').forEach(item=>{
        item.style.opacity='0.5'; item.style.pointerEvents='none';
    });
});

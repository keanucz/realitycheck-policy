"""Interactive visual run-inspection viewer + 6-task benchmark scoreboard for Reality Check.

Serves all recorded episodes under ../runs/ with:
  - 6-Task Benchmark Scoreboard (P1, P2 public + H1..H4 hidden, weights, pass/score per mode)
  - Synchronized 3-camera MP4 player (speed controls, frame stepping)
  - Clickable stage timeline (jump straight to any stage)
  - Initial perception diagnostic crops (Green=true vs Magenta=estimated)
  - Human failure tagging & diagnosis notes persisted to ../runs/notes.json

Usage:
  python server.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE.parent / "runs"
NOTES_FILE = RUNS_DIR / "notes.json"

BENCHMARK_TASKS = [
    {
        "code": "P1",
        "task": "bolt_to_tray",
        "title": "Part to Tray",
        "visibility": "Public",
        "weight_pct": 12.5,
        "summary": "Even seeds: M30x100 bolt (lying/leaning/standing) -> tray. Odd seeds: M33 washer -> tray. Clutter: M12-M24 nuts.",
    },
    {
        "code": "P2",
        "task": "bolt_and_nut_to_fixture",
        "title": "Bolt & Nut to Fixture",
        "visibility": "Public",
        "weight_pct": 12.5,
        "summary": "Smaller bolt (M16x50, ignoring M24x70 decoy) -> bore_m16, plus M30 nut -> hex_m30. Clutter: M12-M20 washers.",
    },
    {
        "code": "H1",
        "task": "h1_washer_bolt_stack",
        "title": "H1: Washer-then-Bolt Stack (bore_m30)",
        "visibility": "Hidden pattern",
        "weight_pct": 18.75,
        "summary": "Ordered: M33 washer flat over bore_m30 (<=5 mm), then M30x100 bolt inserted through washer so head rests on it.",
    },
    {
        "code": "H2",
        "task": "h2_washer_on_bolt",
        "title": "H2: Ring Toss (Washer onto Standing Bolt)",
        "visibility": "Hidden pattern",
        "weight_pct": 18.75,
        "summary": "M30x100 bolt starts standing on head; drop M33 washer around shank without tipping or nudging > 3 cm.",
    },
    {
        "code": "H3",
        "task": "h3_stand_bolt_tray",
        "title": "H3: Stand Bolt Upright in Tray",
        "visibility": "Hidden pattern",
        "weight_pct": 18.75,
        "summary": "Pick up M30x100 bolt and stand it vertically on its head (shank up, within 10 deg of vertical) inside the tray.",
    },
    {
        "code": "H4",
        "task": "h1_m24_and_m36",
        "title": "H4: Unused Kit (M24 Bolt + M36 Nut + Decoys)",
        "visibility": "Hidden pattern",
        "weight_pct": 18.75,
        "summary": "M24x70 bolt -> bore_m24 + M36 nut -> hex_m36 with M16 decoy bolt, spawn swap, and washer clutter.",
    },
]

TASK_LOOKUP = {t["task"]: t for t in BENCHMARK_TASKS}

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Reality Check — Benchmark & Visual Run Inspector</title>
<style>
  :root {
    --bg: #0f1117; --panel: #171a23; --panel2: #1e2230; --border: #2a3042;
    --text: #e6e9f2; --muted: #8b93a7; --ok: #2ecc71; --bad: #e74c3c;
    --accent: #5b9cf6; --warn: #f1c40f; --mag: #f050f0;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); display: grid; grid-template-columns: 330px 1fr; height: 100vh; overflow: hidden; }
  aside { background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
  .aside-hdr { padding: 14px 14px 10px; border-bottom: 1px solid var(--border); }
  .aside-hdr h1 { font-size: 15px; margin: 0 0 8px; letter-spacing: .2px; display: flex; justify-content: space-between; align-items: center; }
  .filters { display: flex; gap: 6px; flex-wrap: wrap; }
  .filters select, .filters button { background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 7px; font-size: 12px; cursor: pointer; }
  .run-list { overflow-y: auto; flex: 1; padding: 8px; display: flex; flex-direction: column; gap: 6px; }
  .run-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
              cursor: pointer; transition: border-color .15s; }
  .run-card:hover { border-color: var(--accent); }
  .run-card.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
  .run-card .top { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; font-weight: 600; gap: 6px; }
  .code-pill { font-size: 10.5px; font-weight: 700; padding: 1px 6px; border-radius: 4px; background: rgba(91,156,246,.2); color: #9fc5ff; }
  .code-pill.hidden { background: rgba(139,147,167,.16); color: var(--muted); }
  .badge { font-size: 11px; padding: 2px 6px; border-radius: 999px; font-weight: 600; white-space: nowrap; }
  .badge.ok { background: rgba(46,204,113,.16); color: var(--ok); }
  .badge.bad { background: rgba(231,76,60,.16); color: var(--bad); }
  .badge.na { background: rgba(139,147,167,.14); color: var(--muted); }
  .run-card .sub { font-size: 11px; color: var(--muted); margin-top: 4px; display: flex; justify-content: space-between; }
  .run-card .tags-mini { margin-top: 4px; display: flex; gap: 4px; flex-wrap: wrap; }
  .tag-mini { font-size: 10px; padding: 1px 5px; border-radius: 4px; background: rgba(91,156,246,.18); color: #a8cbff; }

  main { overflow-y: auto; padding: 14px 20px 24px; display: flex; flex-direction: column; gap: 14px; }
  .bench-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .bench-hdr { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  .bench-hdr h2 { margin: 0; font-size: 14px; text-transform: uppercase; letter-spacing: .6px; color: var(--muted); }
  .bench-hdr .right { display: flex; align-items: center; gap: 10px; font-size: 12px; }
  .bench-hdr select { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; font-size: 12px; }
  .bench-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  .bench-table th { text-align: left; color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase;
                    letter-spacing: .4px; padding: 5px 8px; border-bottom: 1px solid var(--border); }
  .bench-table td { padding: 7px 8px; border-bottom: 1px solid rgba(42,48,66,.55); vertical-align: middle; }
  .bench-table tr.clickable { cursor: pointer; }
  .bench-table tr.clickable:hover { background: rgba(91,156,246,.08); }
  .bench-table tr.selected-task { background: rgba(91,156,246,.14); }
  .bench-table tr.dim { opacity: .65; }
  .formula-note { margin-top: 8px; font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .formula-note b { color: var(--text); }

  .header-row { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
  .header-row h2 { margin: 0; font-size: 17px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .meta-pills { display: flex; gap: 8px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
  .pill { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }

  .video-wrap { background: #000; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  video { width: 100%; display: block; max-height: 48vh; background: #000; }
  .controls { display: flex; align-items: center; gap: 8px; padding: 8px 12px; background: var(--panel); border-top: 1px solid var(--border); flex-wrap: wrap; }
  .controls button { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px;
                     padding: 4px 9px; font-size: 12px; cursor: pointer; }
  .controls button:hover, .controls button.active { border-color: var(--accent); color: #fff; }
  .controls .spacer { flex: 1; }
  .controls .time { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; color: var(--muted); }

  .section { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .section h3 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: .6px; color: var(--muted); }
  .timeline { display: flex; gap: 6px; flex-wrap: wrap; }
  .stage-btn { background: var(--panel2); border: 1px solid var(--border); color: var(--text); border-radius: 6px;
               padding: 5px 10px; font-size: 12px; cursor: pointer; display: flex; gap: 6px; align-items: center; }
  .stage-btn:hover { border-color: var(--accent); }
  .stage-btn .t { color: var(--muted); font-family: ui-monospace, monospace; font-size: 11px; }
  .stage-btn.timeout { border-color: var(--warn); }

  .grid2 { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; }
  @media (max-width: 1100px) { .grid2 { grid-template-columns: 1fr; } }

  .diags { display: flex; gap: 12px; flex-wrap: wrap; }
  .diag-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 8px; width: 250px; }
  .diag-card img { width: 100%; border-radius: 6px; display: block; margin-bottom: 6px; }
  .diag-card .title { font-weight: 600; font-size: 13px; }
  .diag-card .kv { font-size: 12px; color: var(--muted); margin-top: 3px; line-height: 1.4; }
  .diag-card .kv b { color: var(--text); }

  .tag-row { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }
  .tag-chip { background: var(--panel2); border: 1px solid var(--border); color: var(--muted); border-radius: 999px;
              padding: 4px 10px; font-size: 12px; cursor: pointer; }
  .tag-chip.on { background: rgba(91,156,246,.22); border-color: var(--accent); color: #fff; }
  textarea { width: 100%; min-height: 78px; background: var(--panel2); color: var(--text); border: 1px solid var(--border);
             border-radius: 8px; padding: 8px 10px; font-family: inherit; font-size: 13px; resize: vertical; }
  .save-row { display: flex; justify-content: space-between; align-items: center; margin-top: 8px; }
  .save-btn { background: var(--accent); color: #0b1020; font-weight: 600; border: none; border-radius: 6px;
              padding: 6px 14px; font-size: 12px; cursor: pointer; }
  .save-status { font-size: 12px; color: var(--ok); }
</style>
</head>
<body>
<aside>
  <div class="aside-hdr">
    <h1>Runs <button style="background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:11px;cursor:pointer" onclick="loadAll()">Refresh</button></h1>
    <div class="filters">
      <select id="taskFilter">
        <option value="">All tasks</option>
        <option value="bolt_to_tray">P1: Part to Tray</option>
        <option value="bolt_and_nut_to_fixture">P2: Bolt & Nut</option>
        <option value="h1_washer_bolt_stack">H1: Washer+Bolt Stack</option>
        <option value="h2_washer_on_bolt">H2: Ring Toss</option>
        <option value="h3_stand_bolt_tray">H3: Stand Bolt in Tray</option>
        <option value="h1_m24_and_m36">H4: Unused Kit (M24+M36)</option>
      </select>
      <select id="modeFilter"><option value="">All modes</option></select>
      <select id="statusFilter">
        <option value="">All results</option>
        <option value="pass">Pass</option>
        <option value="fail">Fail</option>
      </select>
    </div>
  </div>
  <div class="run-list" id="runList"></div>
</aside>

<main>
  <div class="bench-card" id="benchCard"></div>
  <div id="runDetail" style="display:flex;flex-direction:column;gap:14px">
    <div style="color:var(--muted);padding:24px 0">Select a run from the left panel or click a task row above.</div>
  </div>
</main>

<script>
const TAGS = ["pose_err", "cam_jitter", "grasp_slip", "insert_jam", "nut_edge", "bolt_lean", "timeout", "ok"];
let BENCH = [], RUNS = [], NOTES = {}, CUR = null;

async function loadAll() {
  const [bRes, rRes, nRes] = await Promise.all([fetch('/api/benchmark'), fetch('/api/runs'), fetch('/api/notes')]);
  BENCH = await bRes.json();
  RUNS = await rRes.json();
  NOTES = await nRes.json();
  const sel = document.getElementById('modeFilter');
  const prev = sel.value;
  const modes = [...new Set(RUNS.map(r => r.mode))];
  sel.innerHTML = '<option value="">All modes</option>' + modes.map(m => `<option value="${m}">${m}</option>`).join('');
  sel.value = prev;
  renderBenchmark();
  renderList();
  if (!CUR && RUNS.length) selectRun(RUNS[0].run_id);
  else if (CUR) {
    const found = RUNS.find(r => r.run_id === CUR.run_id);
    if (found) selectRun(found.run_id, true);
  }
}

function renderBenchmark() {
  const modes = [...new Set(RUNS.map(r => r.mode))];
  const bSel = document.getElementById('benchMode');
  const defaultMode = modes.includes('offline_rgb') ? 'offline_rgb' : (modes.includes('wrist_survey') ? 'wrist_survey' : (modes.includes('fitted_wrist_right') ? 'fitted_wrist_right' : (modes[0] || '')));
  const chosenMode = (bSel && modes.includes(bSel.value)) ? bSel.value : defaultMode;
  const curTaskFilter = document.getElementById('taskFilter').value;

  let weightedSum = 0, weightCovered = 0;
  const rowsHtml = BENCH.map(t => {
    const matching = RUNS.filter(r => r.task === t.task && (!chosenMode || r.mode === chosenMode));
    const isProxy = t.visibility !== 'Public';
    let passCell = '<span class="badge na">Not recorded</span>';
    let scoreCell = '—';
    if (matching.length) {
      const ok = matching.filter(r => r.success).length;
      const mean = matching.reduce((s, r) => s + r.score, 0) / matching.length;
      passCell = `<span class="badge ${ok === matching.length ? 'ok' : (ok === 0 ? 'bad' : 'na')}">${ok}/${matching.length} pass</span>`;
      scoreCell = `<b>${mean.toFixed(1)}</b>`;
      weightedSum += mean * (t.weight_pct / 100);
      weightCovered += t.weight_pct;
    }
    const cls = `clickable ${curTaskFilter === t.task ? 'selected-task' : ''}`;
    const onclick = `onclick="filterByTask('${t.task}')"`;
    return `<tr class="${cls}" ${onclick}>
      <td><span class="code-pill ${isProxy ? 'hidden' : ''}">${t.code}</span></td>
      <td><b>${t.title}</b><div style="font-size:11px;color:var(--muted);margin-top:2px">${t.summary}</div></td>
      <td style="white-space:nowrap">${t.visibility} · ${t.weight_pct}%</td>
      <td style="white-space:nowrap">${passCell}</td>
      <td style="white-space:nowrap">${scoreCell}</td>
    </tr>`;
  }).join('');

  document.getElementById('benchCard').innerHTML = `
    <div class="bench-hdr">
      <h2>6-Task Benchmark Overview (click any row P1–H4 to filter runs)</h2>
      <div class="right">
        <span>Scoreboard mode:</span>
        <select id="benchMode" onchange="renderBenchmark()">
          ${modes.map(m => `<option value="${m}" ${m === chosenMode ? 'selected' : ''}>${m}</option>`).join('')}
        </select>
        ${curTaskFilter ? `<button style="background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:11px;cursor:pointer" onclick="filterByTask('')">Show all tasks</button>` : ''}
      </div>
    </div>
    <table class="bench-table">
      <thead><tr><th>Test</th><th>What it actually asks the robot to do</th><th>Weight</th><th>Recorded</th><th>Mean score</th></tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table>
    <div class="formula-note">
      <span>Official formula: <b>Total = (P1 + P2 + 1.5 × (H1 + H2 + H3 + H4)) / 8</b> (Hidden = 75% of score; 4 reps each)</span>
      <span>Weighted total (${chosenMode || 'none'}, ${weightCovered.toFixed(0)}% weight recorded): <b>${weightedSum.toFixed(1)} pts</b></span>
    </div>
  `;
}

function filterByTask(task) {
  document.getElementById('taskFilter').value = task;
  renderBenchmark();
  renderList();
  const tf = task;
  const mf = document.getElementById('modeFilter').value;
  const sf = document.getElementById('statusFilter').value;
  const first = RUNS.find(r => (!tf || r.task === tf) && (!mf || r.mode === mf) && (!sf || (sf === 'pass' ? r.success : !r.success)));
  if (first) selectRun(first.run_id);
}

function renderList() {
  const tf = document.getElementById('taskFilter').value;
  const mf = document.getElementById('modeFilter').value;
  const sf = document.getElementById('statusFilter').value;
  const list = document.getElementById('runList');
  const filtered = RUNS.filter(r => (!tf || r.task === tf) && (!mf || r.mode === mf) && (!sf || (sf === 'pass' ? r.success : !r.success)));
  list.innerHTML = filtered.map(r => {
    const n = NOTES[r.run_id] || {};
    const tags = (n.tags || []).map(t => `<span class="tag-mini">${t}</span>`).join('');
    const goalsStr = Object.entries(r.goals_met || {}).map(([k, v]) => `${k.replace('small_', '')}:${v ? 'OK' : 'X'}`).join(' ');
    return `<div class="run-card ${CUR && CUR.run_id === r.run_id ? 'active' : ''}" onclick="selectRun('${r.run_id}')">
      <div class="top">
        <span><span class="code-pill">${r.task_code}</span> s${r.seed} · ${r.mode}</span>
        <span class="badge ${r.success ? 'ok' : 'bad'}">${r.success ? 'PASS' : 'FAIL'} ${r.score}</span>
      </div>
      <div class="sub"><span>${r.variant_desc || r.task_title}</span><span>${r.steps} st</span></div>
      <div class="sub"><span>${goalsStr}</span></div>
      ${tags ? `<div class="tags-mini">${tags}</div>` : ''}
    </div>`;
  }).join('') || '<div style="color:var(--muted);padding:12px;font-size:12px">No matching runs.</div>';
}

function selectRun(id, keepTime=false) {
  const r = RUNS.find(x => x.run_id === id);
  if (!r) return;
  const oldVid = document.getElementById('vid');
  const prevT = (keepTime && oldVid) ? oldVid.currentTime : 0;
  CUR = r;
  renderList();
  const note = NOTES[r.run_id] || {tags: [], text: ""};
  const timeouts = new Set(r.timeouts || []);
  const goalPills = Object.entries(r.goals_met || {}).map(([k, v]) => `<span class="pill">${k}: <b>${v ? 'seated' : 'missed'}</b></span>`).join('');

  const shortcuts = r.shortcuts || (r.mode === 'true' ? ['privileged true poses'] : (r.mode === 'wrist_survey' ? ['MuJoCo seg masks (Track B pending)'] : ['MuJoCo seg masks', 'true seats/cam fallback']));
  const shortcutPill = shortcuts.length
    ? `<span class="pill" style="border-color:var(--warn);color:var(--warn)">shortcuts: ${shortcuts.join(' · ')}</span>`
    : `<span class="pill" style="border-color:var(--ok);color:var(--ok)">ZERO SHORTCUTS</span>`;

  document.getElementById('runDetail').innerHTML = `
    <div class="header-row">
      <h2><span class="code-pill" style="font-size:13px;padding:2px 8px">${r.task_code}</span> ${r.task_title} — seed ${r.seed} <span class="badge ${r.success ? 'ok' : 'bad'}">${r.success ? 'PASS' : 'FAIL'} · ${r.score}</span></h2>
      <div class="meta-pills">
        <span class="pill">${r.variant_desc || r.task}</span>
        <span class="pill">mode: <b>${r.mode}</b></span>
        <span class="pill">steps: <b>${r.steps}</b></span>
        ${goalPills}
        ${shortcutPill}
        ${(r.timeouts || []).length ? `<span class="pill" style="border-color:var(--warn)">timeouts: ${r.timeouts.join(', ')}</span>` : ''}
      </div>
    </div>

    <div class="video-wrap">
      <video id="vid" controls playsinline src="/runs/${r.run_id}/${r.video}"></video>
      <div class="controls">
        <button onclick="stepFrame(-1)">-1 frame</button>
        <button onclick="stepFrame(1)">+1 frame</button>
        <button onclick="setRate(0.25)">0.25x</button>
        <button onclick="setRate(0.5)">0.5x</button>
        <button onclick="setRate(1)" class="active">1x</button>
        <button onclick="setRate(2)">2x</button>
        <span class="spacer"></span>
        <span class="time" id="timeReadout">0.00s / ${r.video_sec}s</span>
      </div>
    </div>

    <div class="section">
      <h3>Stage Timeline (click to jump)</h3>
      <div class="timeline">
        ${r.stages.map(s => `<button class="stage-btn ${timeouts.has(s.stage) ? 'timeout' : ''}" onclick="seekTo(${s.video_sec})">
          <span>${s.stage}</span><span class="t">step ${s.step} · ${s.video_sec}s</span>
        </button>`).join('')}
      </div>
    </div>

    <div class="grid2">
      <div class="section">
        <h3>Initial Perception Diagnostics (t = 0)</h3>
        <div class="diags">
          ${r.diagnostics.map(d => `<div class="diag-card">
            ${d.crop ? `<img src="/runs/${r.run_id}/${d.crop}" alt="${d.part}" />` : ''}
            <div class="title">${d.part_id || d.part} (${d.state})</div>
            <div class="kv">
              cam: <b>${d.camera}</b><br/>
              err: <b>${d.pos_err_mm} mm / ${d.yaw_err_deg}°</b>${d.flipped ? ' <b style="color:var(--bad)">FLIPPED</b>' : ''}<br/>
              ${d.fit_sec ? `fit: <b>${d.fit_sec}s</b> · cost: <b>${d.cost}</b>` : ''}
              ${d.note ? `<br/><span style="color:var(--warn)">${d.note}</span>` : ''}
            </div>
          </div>`).join('')}
        </div>
      </div>

      <div class="section">
        <h3>Diagnosis & Feedback (saved to runs/notes.json)</h3>
        <div class="tag-row" id="tagRow">
          ${TAGS.map(t => `<button class="tag-chip ${(note.tags || []).includes(t) ? 'on' : ''}" onclick="toggleTag('${t}')">${t}</button>`).join('')}
        </div>
        <textarea id="noteText" placeholder="What went wrong or what should we fix next?">${note.text || ''}</textarea>
        <div class="save-row">
          <span class="save-status" id="saveStatus"></span>
          <button class="save-btn" onclick="saveNote()">Save diagnosis</button>
        </div>
      </div>
    </div>
  `;
  const vid = document.getElementById('vid');
  if (prevT) vid.currentTime = prevT;
  vid.addEventListener('timeupdate', () => {
    const el = document.getElementById('timeReadout');
    if (el) el.textContent = `${vid.currentTime.toFixed(2)}s / ${r.video_sec}s`;
  });
}

function seekTo(sec) { const v = document.getElementById('vid'); if (v) { v.currentTime = sec; v.play(); } }
function setRate(rate) { const v = document.getElementById('vid'); if (v) v.playbackRate = rate; }
function stepFrame(dir) { const v = document.getElementById('vid'); if (v && CUR) { v.pause(); v.currentTime = Math.max(0, v.currentTime + dir / (CUR.video_fps || 20)); } }

function toggleTag(t) {
  if (!CUR) return;
  NOTES[CUR.run_id] = NOTES[CUR.run_id] || {tags: [], text: ""};
  const arr = NOTES[CUR.run_id].tags;
  const i = arr.indexOf(t);
  if (i >= 0) arr.splice(i, 1); else arr.push(t);
  document.querySelectorAll('#tagRow .tag-chip').forEach(el => el.classList.toggle('on', arr.includes(el.textContent)));
}

async function saveNote() {
  if (!CUR) return;
  const text = document.getElementById('noteText').value;
  const tags = (NOTES[CUR.run_id] && NOTES[CUR.run_id].tags) || [];
  NOTES[CUR.run_id] = {tags, text};
  await fetch('/api/notes', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({run_id: CUR.run_id, tags, text})});
  document.getElementById('saveStatus').textContent = 'Saved';
  setTimeout(() => { const s = document.getElementById('saveStatus'); if (s) s.textContent = ''; }, 1800);
  renderList();
}

document.getElementById('taskFilter').onchange = () => { renderBenchmark(); renderList(); };
document.getElementById('modeFilter').onchange = renderList;
document.getElementById('statusFilter').onchange = renderList;
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'ArrowLeft') stepFrame(-1);
  if (e.key === 'ArrowRight') stepFrame(1);
});
loadAll();
</script>
</body>
</html>
"""


def _load_notes() -> dict:
    if NOTES_FILE.exists():
        try:
            return json.loads(NOTES_FILE.read_text())
        except Exception:
            return {}
    return {}


def _list_runs() -> list[dict]:
    runs = []
    if RUNS_DIR.exists():
        for p in sorted(RUNS_DIR.glob("*/run.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                r = json.loads(p.read_text())
                t = TASK_LOOKUP.get(r.get("task", ""), {})
                r.setdefault("task_code", t.get("code", "?"))
                r.setdefault("task_title", t.get("title", r.get("task", "")))
                runs.append(r)
            except Exception:
                pass
    return runs


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            data = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/benchmark":
            return self._send_json(BENCHMARK_TASKS)
        if path == "/api/runs":
            return self._send_json(_list_runs())
        if path == "/api/notes":
            return self._send_json(_load_notes())
        if path.startswith("/runs/"):
            rel = path[len("/runs/"):]
            target = (RUNS_DIR / rel).resolve()
            if not str(target).startswith(str(RUNS_DIR.resolve())) or not target.is_file():
                self.send_error(404)
                return
            size = target.stat().st_size
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[6:].split("-", 1)
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
                end = min(end, size - 1)
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with target.open("rb") as f:
                    f.seek(start)
                    self.wfile.write(f.read(length))
            else:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                self.wfile.write(target.read_bytes())
            return
        self.send_error(404)

    def do_POST(self):
        if urlparse(self.path).path == "/api/notes":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode())
            notes = _load_notes()
            notes[body["run_id"]] = {"tags": body.get("tags", []), "text": body.get("text", "")}
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            NOTES_FILE.write_text(json.dumps(notes, indent=2))
            return self._send_json({"ok": True})
        self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"Visual Run Inspector listening on http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

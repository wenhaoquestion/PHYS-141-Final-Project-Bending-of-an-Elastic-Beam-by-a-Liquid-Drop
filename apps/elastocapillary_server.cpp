#include "elastocapillary/constants.hpp"
#include "elastocapillary/solver.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int default_port = 8090;

const char* index_html = R"HTML(
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PHYS 141 Elastocapillary C++ Interface</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #1b1f27;
      --muted: #68707d;
      --line: #d9dee7;
      --blue: #2563eb;
      --teal: #0f9f8f;
      --rose: #d1495b;
      --amber: #b7791f;
      --shadow: 0 10px 30px rgba(30, 38, 55, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }
    .app {
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
      padding: 18px 24px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.9);
      backdrop-filter: blur(10px);
      position: sticky;
      top: 0;
      z-index: 4;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .mark {
      width: 36px;
      height: 36px;
      display: grid;
      place-items: center;
      border: 1px solid #b9c8ff;
      background: #eaf0ff;
      color: var(--blue);
      border-radius: 8px;
      flex: 0 0 auto;
    }
    h1 {
      font-size: 18px;
      line-height: 1.2;
      margin: 0;
      font-weight: 760;
    }
    .subtitle {
      margin-top: 3px;
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 72vw;
    }
    .status {
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
      flex: 0 0 auto;
    }
    .dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--teal);
      box-shadow: 0 0 0 4px rgba(15,159,143,0.13);
    }
    main {
      display: grid;
      grid-template-columns: minmax(260px, 330px) minmax(0, 1fr);
      gap: 16px;
      padding: 16px;
    }
    aside, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }
    aside {
      padding: 16px;
      align-self: start;
      position: sticky;
      top: 88px;
    }
    .stack { display: grid; gap: 16px; }
    .section-title {
      margin: 0 0 12px;
      font-size: 13px;
      text-transform: uppercase;
      color: var(--muted);
      font-weight: 750;
    }
    label {
      display: grid;
      gap: 7px;
      font-size: 13px;
      color: #303744;
      font-weight: 650;
      margin: 0 0 13px;
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 92px;
      gap: 9px;
      align-items: center;
    }
    input[type="range"] { width: 100%; accent-color: var(--blue); }
    input[type="number"] {
      width: 100%;
      height: 34px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 0 9px;
      font-size: 13px;
      font-weight: 620;
      color: var(--ink);
      background: #fff;
    }
    .button-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 9px;
      margin-top: 14px;
    }
    button {
      height: 38px;
      border: 1px solid #1f55c8;
      background: var(--blue);
      color: #fff;
      border-radius: 6px;
      font-weight: 760;
      font-size: 13px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
    }
    button.secondary {
      color: #1d2939;
      background: #fff;
      border-color: var(--line);
    }
    button:disabled { opacity: 0.56; cursor: wait; }
    .content {
      display: grid;
      gap: 16px;
      min-width: 0;
    }
    .viz-panel {
      display: grid;
      grid-template-rows: auto minmax(320px, 56vh);
      overflow: hidden;
    }
    .panel-head {
      padding: 14px 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      border-bottom: 1px solid var(--line);
    }
    .panel-title {
      margin: 0;
      font-size: 15px;
      font-weight: 780;
    }
    .panel-note {
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
    }
    canvas {
      display: block;
      width: 100%;
      height: 100%;
      background: #fbfcfe;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }
    .metric {
      padding: 13px 14px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    .metric span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 7px;
    }
    .metric strong {
      display: block;
      font-size: 20px;
      line-height: 1.1;
      font-weight: 800;
      overflow-wrap: anywhere;
    }
    .bottom-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    .bench-panel { padding: 16px; }
    .bench-controls {
      display: grid;
      grid-template-columns: repeat(4, minmax(78px, 1fr));
      gap: 10px;
      align-items: end;
    }
    .bench-controls label { margin: 0; }
    .bench-controls button {
      grid-column: 1 / -1;
      width: 100%;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 14px;
      font-size: 13px;
    }
    th, td {
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
    }
    th { color: var(--muted); font-size: 12px; }
    .bar-wrap {
      height: 10px;
      background: #eef1f6;
      border-radius: 999px;
      overflow: hidden;
      min-width: 80px;
    }
    .bar {
      height: 100%;
      background: var(--teal);
      width: 0;
    }
    .log {
      padding: 16px;
      min-height: 180px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      line-height: 1.55;
      color: #2d3440;
      overflow: auto;
      white-space: pre-wrap;
    }
    .ok { color: var(--teal); font-weight: 800; }
    .warn { color: var(--amber); font-weight: 800; }
    .fail { color: var(--rose); font-weight: 800; }
    svg.icon {
      width: 16px;
      height: 16px;
      stroke-width: 2.2;
      fill: none;
      stroke: currentColor;
      stroke-linecap: round;
      stroke-linejoin: round;
    }
    @media (max-width: 920px) {
      header { align-items: flex-start; flex-direction: column; }
      .subtitle { white-space: normal; max-width: none; }
      main { grid-template-columns: 1fr; }
      aside { position: static; }
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .bottom-grid { grid-template-columns: 1fr; }
      .bench-controls { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .bench-controls button { grid-column: 1 / -1; }
    }
    @media (max-width: 560px) {
      main { padding: 10px; }
      .metrics { grid-template-columns: 1fr; }
      .button-row { grid-template-columns: 1fr; }
      .bench-controls { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <div class="mark" aria-hidden="true">
          <svg class="icon" viewBox="0 0 24 24"><path d="M3 15c4-8 14-8 18 0"/><path d="M4 15h16"/><path d="M8 15c1 4 7 4 8 0"/></svg>
        </div>
        <div>
          <h1>PHYS 141 Elastocapillary C++ Interface</h1>
          <div class="subtitle">C++ solver, browser visualization, and Python/C++ timing comparison</div>
        </div>
      </div>
      <div class="status"><span class="dot"></span><span id="serverStatus">C++ server ready</span></div>
    </header>

    <main>
      <aside>
        <div class="section-title">Solve controls</div>
        <label>Gamma
          <div class="row"><input id="gammaRange" type="range" min="0.01" max="8" step="0.01" value="1"><input id="Gamma" type="number" min="0.01" max="8" step="0.01" value="1"></div>
        </label>
        <label>alpha degrees
          <div class="row"><input id="alphaRange" type="range" min="20" max="170" step="1" value="90"><input id="alphaDeg" type="number" min="20" max="170" step="1" value="90"></div>
        </label>
        <label>A
          <input id="A" type="number" min="0.05" max="5" step="0.05" value="1">
        </label>
        <label>kappa
          <input id="kappa" type="number" min="0.05" max="10" step="0.05" value="1">
        </label>
        <label>plot points
          <input id="points" type="number" min="40" max="900" step="10" value="350">
        </label>
        <label>residual tolerance
          <input id="tol" type="number" min="0.000001" max="0.001" step="0.000001" value="0.00001">
        </label>
        <div class="button-row">
          <button id="solveBtn" title="Run one C++ solve">
            <svg class="icon" viewBox="0 0 24 24"><path d="M5 3l14 9-14 9z"/></svg>
            Solve
          </button>
          <button id="csvBtn" class="secondary" title="Download current trajectory CSV">
            <svg class="icon" viewBox="0 0 24 24"><path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 21h14"/></svg>
            CSV
          </button>
        </div>
      </aside>

      <section class="content">
        <div class="panel viz-panel">
          <div class="panel-head">
            <h2 class="panel-title">2D equilibrium shape</h2>
            <div class="panel-note" id="solveTime">waiting for solve</div>
          </div>
          <canvas id="shapeCanvas" width="1200" height="720"></canvas>
        </div>

        <div class="metrics">
          <div class="metric"><span>beta</span><strong id="mBeta">--</strong></div>
          <div class="metric"><span>theta(D)</span><strong id="mTheta">--</strong></div>
          <div class="metric"><span>D</span><strong id="mD">--</strong></div>
          <div class="metric"><span>scaled residual</span><strong id="mResidual">--</strong></div>
        </div>

        <div class="bottom-grid">
          <div class="panel bench-panel">
            <h2 class="panel-title">Efficiency benchmark</h2>
            <div class="bench-controls">
              <label>runs<input id="benchRuns" type="number" min="1" max="100" step="1" value="10"></label>
              <label>points<input id="benchPoints" type="number" min="40" max="350" step="10" value="120"></label>
              <label>max nfev<input id="benchNfev" type="number" min="200" max="3000" step="100" value="1200"></label>
              <label>tol<input id="benchTol" type="number" min="0.000001" max="0.001" step="0.000001" value="0.00001"></label>
              <button id="benchBtn" title="Compare C++ and original Python solver">
                <svg class="icon" viewBox="0 0 24 24"><path d="M4 19V5"/><path d="M4 19h16"/><path d="M8 16v-4"/><path d="M12 16V8"/><path d="M16 16v-7"/></svg>
                Benchmark
              </button>
            </div>
            <table>
              <thead><tr><th>solver</th><th>avg ms</th><th>status</th><th>relative</th></tr></thead>
              <tbody id="benchBody"></tbody>
            </table>
          </div>
          <div class="panel log" id="log">Interface loaded. Press Solve or Benchmark.</div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);
    const state = { solution: null };

    function syncPair(rangeId, numberId) {
      const range = $(rangeId);
      const number = $(numberId);
      range.addEventListener('input', () => { number.value = range.value; });
      number.addEventListener('input', () => { range.value = number.value; });
    }
    syncPair('gammaRange', 'Gamma');
    syncPair('alphaRange', 'alphaDeg');

    function params(extra = {}) {
      const base = {
        Gamma: $('Gamma').value,
        alpha_deg: $('alphaDeg').value,
        A: $('A').value,
        kappa: $('kappa').value,
        points: $('points').value,
        residual_tol: $('tol').value
      };
      return new URLSearchParams({ ...base, ...extra }).toString();
    }

    function fmt(value, digits = 5) {
      if (value === null || value === undefined || !Number.isFinite(Number(value))) return '--';
      const n = Number(value);
      if (Math.abs(n) >= 1000 || Math.abs(n) < 0.001 && n !== 0) return n.toExponential(2);
      return n.toFixed(digits).replace(/\.?0+$/, '');
    }

    function log(text) {
      $('log').textContent = text;
    }

    async function solve() {
      $('solveBtn').disabled = true;
      $('solveTime').textContent = 'solving in C++...';
      try {
        const res = await fetch('/api/solve?' + params());
        const data = await res.json();
        state.solution = data;
        updateMetrics(data);
        draw(data);
        const ok = data.success ? 'ok' : 'warning';
        $('solveTime').innerHTML = `<span class="${data.success ? 'ok' : 'warn'}">${ok}</span> · ${fmt(data.elapsed_ms, 3)} ms`;
        log(JSON.stringify({
          message: data.message,
          success: data.success,
          elapsed_ms: data.elapsed_ms,
          beta_deg: data.beta_deg,
          theta_D_deg: data.theta_D_deg,
          scaled_residual_norm: data.scaled_residual_norm
        }, null, 2));
      } catch (err) {
        $('solveTime').innerHTML = '<span class="fail">request failed</span>';
        log(String(err));
      } finally {
        $('solveBtn').disabled = false;
      }
    }

    function updateMetrics(data) {
      $('mBeta').textContent = fmt(data.beta_deg, 3) + ' deg';
      $('mTheta').textContent = fmt(data.theta_D_deg, 3) + ' deg';
      $('mD').textContent = fmt(data.D, 5);
      $('mResidual').textContent = fmt(data.scaled_residual_norm, 2);
    }

    function circularSegmentArc(xContact, yContact, beta, n = 160) {
      const r = xContact / Math.sin(beta);
      const cy = yContact - r * Math.cos(beta);
      const pts = [];
      for (let i = 0; i < n; i++) {
        const phi = -beta + (2 * beta * i) / (n - 1);
        pts.push({ x: r * Math.sin(phi), y: cy + r * Math.cos(phi) });
      }
      return pts;
    }

    function draw(data) {
      const canvas = $('shapeCanvas');
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      if (!data || !data.trajectory || !data.trajectory.x.length) return;

      const xr = data.trajectory.x.map(Number);
      const yr = data.trajectory.y.map(Number);
      const right = xr.map((x, i) => ({ x, y: yr[i] }));
      const left = right.slice().reverse().map(p => ({ x: -p.x, y: p.y }));
      const wet = left.concat(right.slice(1));
      const arc = circularSegmentArc(data.x_D, data.y_D, data.beta_rad);
      const all = wet.concat(arc);
      const xs = all.map(p => p.x);
      const ys = all.map(p => p.y);
      let minX = Math.min(...xs), maxX = Math.max(...xs);
      let minY = Math.min(...ys), maxY = Math.max(...ys);
      const padX = Math.max(0.25, (maxX - minX) * 0.18);
      const padY = Math.max(0.20, (maxY - minY) * 0.28);
      minX -= padX; maxX += padX; minY -= padY; maxY += padY;
      const scale = Math.min(rect.width / (maxX - minX), rect.height / (maxY - minY));
      const ox = (rect.width - (maxX - minX) * scale) / 2 - minX * scale;
      const oy = (rect.height - (maxY - minY) * scale) / 2 + maxY * scale;
      const px = (x) => ox + x * scale;
      const py = (y) => oy - y * scale;

      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';

      ctx.beginPath();
      arc.forEach((p, i) => i ? ctx.lineTo(px(p.x), py(p.y)) : ctx.moveTo(px(p.x), py(p.y)));
      wet.slice().reverse().forEach(p => ctx.lineTo(px(p.x), py(p.y)));
      ctx.closePath();
      ctx.fillStyle = 'rgba(86, 165, 226, 0.25)';
      ctx.fill();

      ctx.beginPath();
      arc.forEach((p, i) => i ? ctx.lineTo(px(p.x), py(p.y)) : ctx.moveTo(px(p.x), py(p.y)));
      ctx.strokeStyle = '#0b5d8e';
      ctx.lineWidth = 3;
      ctx.stroke();

      ctx.beginPath();
      wet.forEach((p, i) => i ? ctx.lineTo(px(p.x), py(p.y)) : ctx.moveTo(px(p.x), py(p.y)));
      ctx.strokeStyle = '#2563eb';
      ctx.lineWidth = 5;
      ctx.stroke();

      const dryLen = Math.max(0.35, data.D * 0.35);
      const tx = Math.cos(data.theta_D_rad) * dryLen;
      const ty = Math.sin(data.theta_D_rad) * dryLen;
      ctx.setLineDash([8, 7]);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#7a7f87';
      ctx.beginPath();
      ctx.moveTo(px(data.x_D), py(data.y_D));
      ctx.lineTo(px(data.x_D + tx), py(data.y_D + ty));
      ctx.moveTo(px(-data.x_D), py(data.y_D));
      ctx.lineTo(px(-data.x_D - tx), py(data.y_D + ty));
      ctx.stroke();
      ctx.setLineDash([]);

      for (const sign of [-1, 1]) {
        ctx.beginPath();
        ctx.arc(px(sign * data.x_D), py(data.y_D), 5.5, 0, Math.PI * 2);
        ctx.fillStyle = '#d1495b';
        ctx.fill();
      }
    }

    function csvDownload() {
      const data = state.solution;
      if (!data || !data.trajectory) return;
      const rows = ['s,x,y,theta,m,lambda,mu,area_integral'];
      const t = data.trajectory;
      for (let i = 0; i < t.s.length; i++) {
        rows.push([t.s[i], t.x[i], t.y[i], t.theta[i], t.m[i], t.lambda[i], t.mu[i], t.area_integral[i]].join(','));
      }
      const blob = new Blob([rows.join('\n') + '\n'], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'cpp_elastocapillary_solution.csv';
      a.click();
      URL.revokeObjectURL(url);
    }

    function benchRow(name, avg, status, ratio, cls) {
      const width = ratio ? Math.max(5, Math.min(100, ratio * 100)) : 0;
      return `<tr><td><strong>${name}</strong></td><td>${avg}</td><td class="${cls}">${status}</td><td><div class="bar-wrap"><div class="bar" style="width:${width}%"></div></div></td></tr>`;
    }

    async function benchmark() {
      $('benchBtn').disabled = true;
      $('benchBody').innerHTML = '<tr><td colspan="4">running...</td></tr>';
      try {
        const query = params({
          runs: $('benchRuns').value,
          points: $('benchPoints').value,
          max_nfev: $('benchNfev').value,
          residual_tol: $('benchTol').value
        });
        const res = await fetch('/api/benchmark?' + query);
        const data = await res.json();
        const cppAvg = data.cpp.avg_ms;
        let rows = '';
        rows += benchRow('C++', fmt(cppAvg, 3), data.cpp.success ? 'ok' : 'failed', 1, data.cpp.success ? 'ok' : 'fail');
        if (data.python.available) {
          const pyAvg = data.python.avg_ms;
          const slowest = Math.max(cppAvg, pyAvg);
          rows = '';
          rows += benchRow('C++', fmt(cppAvg, 3), data.cpp.success ? 'ok' : 'failed', cppAvg / slowest, data.cpp.success ? 'ok' : 'fail');
          rows += benchRow('Python', fmt(pyAvg, 3), data.python.success ? 'ok' : 'failed', pyAvg / slowest, data.python.success ? 'ok' : 'fail');
          const speedup = pyAvg / cppAvg;
          log(`C++ average: ${fmt(cppAvg, 3)} ms\nPython average: ${fmt(pyAvg, 3)} ms\nSpeedup: ${fmt(speedup, 2)}x\nRuns: ${data.cpp.runs}`);
        } else {
          rows += `<tr><td><strong>Python</strong></td><td>--</td><td class="warn">not available</td><td>${data.python.error || 'missing dependencies'}</td></tr>`;
          log(`C++ average: ${fmt(cppAvg, 3)} ms\nPython benchmark unavailable: ${data.python.error || 'missing dependencies'}\nInstall the original Python requirements if you want live Python comparison.`);
        }
        $('benchBody').innerHTML = rows;
      } catch (err) {
        $('benchBody').innerHTML = `<tr><td colspan="4" class="fail">${String(err)}</td></tr>`;
      } finally {
        $('benchBtn').disabled = false;
      }
    }

    $('solveBtn').addEventListener('click', solve);
    $('csvBtn').addEventListener('click', csvDownload);
    $('benchBtn').addEventListener('click', benchmark);
    window.addEventListener('resize', () => draw(state.solution));
    solve();
  </script>
</body>
</html>
)HTML";

double deg_to_rad(double degrees) {
    return degrees * elastocapillary::pi / 180.0;
}

std::string json_escape(const std::string& input) {
    std::ostringstream out;
    for (const char ch : input) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch);
                } else {
                    out << ch;
                }
        }
    }
    return out.str();
}

std::string url_decode(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '%' && i + 2 < input.size()) {
            const std::string hex = input.substr(i + 1, 2);
            out.push_back(static_cast<char>(std::strtol(hex.c_str(), nullptr, 16)));
            i += 2;
        } else if (input[i] == '+') {
            out.push_back(' ');
        } else {
            out.push_back(input[i]);
        }
    }
    return out;
}

std::map<std::string, std::string> parse_query(const std::string& target) {
    std::map<std::string, std::string> query;
    const std::size_t qpos = target.find('?');
    if (qpos == std::string::npos) {
        return query;
    }
    std::string rest = target.substr(qpos + 1);
    std::size_t start = 0;
    while (start <= rest.size()) {
        const std::size_t amp = rest.find('&', start);
        const std::string pair = rest.substr(start, amp == std::string::npos ? std::string::npos : amp - start);
        const std::size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            query[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
        }
        if (amp == std::string::npos) {
            break;
        }
        start = amp + 1;
    }
    return query;
}

double get_double(const std::map<std::string, std::string>& query, const std::string& key, double fallback) {
    const auto it = query.find(key);
    if (it == query.end()) {
        return fallback;
    }
    try {
        return std::stod(it->second);
    } catch (...) {
        return fallback;
    }
}

int get_int(const std::map<std::string, std::string>& query, const std::string& key, int fallback) {
    const auto it = query.find(key);
    if (it == query.end()) {
        return fallback;
    }
    try {
        return std::stoi(it->second);
    } catch (...) {
        return fallback;
    }
}

std::string json_array(const std::vector<double>& values) {
    std::ostringstream out;
    out << std::setprecision(17) << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ']';
    return out.str();
}

std::string solution_json(const elastocapillary::ShootingSolution& solution, double elapsed_ms) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << '{'
        << "\"success\":" << (solution.success ? "true" : "false") << ','
        << "\"message\":\"" << json_escape(solution.message) << "\","
        << "\"elapsed_ms\":" << elapsed_ms << ','
        << "\"Gamma\":" << solution.Gamma << ','
        << "\"gamma_gl\":" << solution.gamma << ','
        << "\"alpha_deg\":" << solution.alpha_degrees() << ','
        << "\"beta_rad\":" << solution.beta() << ','
        << "\"beta_deg\":" << solution.beta_degrees() << ','
        << "\"theta_D_rad\":" << solution.Theta() << ','
        << "\"theta_D_deg\":" << solution.theta_degrees() << ','
        << "\"D\":" << solution.D() << ','
        << "\"x_D\":" << solution.X() << ','
        << "\"y_D\":" << solution.Y() << ','
        << "\"P\":" << solution.P() << ','
        << "\"area_half\":" << solution.area_half << ','
        << "\"residual_norm\":" << solution.residual_norm << ','
        << "\"scaled_residual_norm\":" << solution.scaled_residual_norm << ','
        << "\"trajectory\":{"
        << "\"s\":" << json_array(solution.s) << ','
        << "\"x\":" << json_array(solution.x) << ','
        << "\"y\":" << json_array(solution.y) << ','
        << "\"theta\":" << json_array(solution.theta) << ','
        << "\"m\":" << json_array(solution.m) << ','
        << "\"lambda\":" << json_array(solution.lam) << ','
        << "\"mu\":" << json_array(solution.mu) << ','
        << "\"area_integral\":" << json_array(solution.area_integral)
        << "}}";
    return out.str();
}

std::string shell_quote(const std::filesystem::path& path) {
    std::string input = path.string();
    std::string out = "'";
    for (const char ch : input) {
        if (ch == '\'') {
            out += "'\\''";
        } else {
            out += ch;
        }
    }
    out += "'";
    return out;
}

std::string shell_quote_value(const std::string& value) {
    std::string out = "'";
    for (const char ch : value) {
        if (ch == '\'') {
            out += "'\\''";
        } else {
            out += ch;
        }
    }
    out += "'";
    return out;
}

std::string capture_command(const std::string& command) {
    std::string output;
    FILE* pipe = popen(command.c_str(), "r");
    if (!pipe) {
        return "";
    }
    char buffer[4096];
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        output += buffer;
    }
    pclose(pipe);
    return output;
}

std::string last_json_object_line(const std::string& output) {
    std::istringstream in(output);
    std::string line;
    std::string best;
    while (std::getline(in, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first != std::string::npos && line[first] == '{') {
            best = line.substr(first);
        }
    }
    return best;
}

std::filesystem::path project_root_from_executable(const char* argv0) {
    std::filesystem::path exe = std::filesystem::weakly_canonical(argv0);
    std::filesystem::path dir = exe.parent_path();
    if (dir.filename() == "build") {
        return dir.parent_path();
    }
    return dir;
}

std::string python_benchmark_json(
    const std::filesystem::path& project_root,
    const std::map<std::string, std::string>& query) {
    const std::filesystem::path script = project_root / "benchmarks" / "python_benchmark.py";
    const std::filesystem::path original_project = project_root.parent_path() / "finialproject";
    const std::filesystem::path venv_python = project_root / ".venv-benchmark" / "bin" / "python";
    const std::string python = std::filesystem::exists(venv_python) ? shell_quote(venv_python) : "python3";
    if (!std::filesystem::exists(script)) {
        return "{\"available\":false,\"error\":\"python benchmark script missing\"}";
    }
    if (!std::filesystem::exists(original_project)) {
        return "{\"available\":false,\"error\":\"original Python project folder not found\"}";
    }

    std::ostringstream cmd;
    cmd << python << ' ' << shell_quote(script)
        << " --project " << shell_quote(original_project)
        << " --runs " << shell_quote_value(std::to_string(get_int(query, "runs", 10)))
        << " --Gamma " << shell_quote_value(std::to_string(get_double(query, "Gamma", 1.0)))
        << " --alpha-deg " << shell_quote_value(std::to_string(get_double(query, "alpha_deg", 90.0)))
        << " --A " << shell_quote_value(std::to_string(get_double(query, "A", 1.0)))
        << " --kappa " << shell_quote_value(std::to_string(get_double(query, "kappa", 1.0)))
        << " --points " << shell_quote_value(std::to_string(get_int(query, "points", 120)))
        << " --max-nfev " << shell_quote_value(std::to_string(get_int(query, "max_nfev", 1200)))
        << " --residual-tol " << shell_quote_value(std::to_string(get_double(query, "residual_tol", 1.0e-5)))
        << " 2>&1";

    const std::string output = capture_command(cmd.str());
    const std::string json = last_json_object_line(output);
    if (!json.empty()) {
        return json;
    }
    return std::string("{\"available\":false,\"error\":\"") + json_escape(output.empty() ? "python3 produced no output" : output) + "\"}";
}

std::string solve_endpoint(const std::map<std::string, std::string>& query) {
    const double Gamma = get_double(query, "Gamma", 1.0);
    const double alpha_deg = get_double(query, "alpha_deg", 90.0);
    const double A = get_double(query, "A", 1.0);
    const double kappa = get_double(query, "kappa", 1.0);
    const int points = std::clamp(get_int(query, "points", 350), 20, 1200);
    const int max_nfev = std::clamp(get_int(query, "max_nfev", 1200), 100, 5000);
    const double residual_tol = get_double(query, "residual_tol", 1.0e-5);

    const auto start = Clock::now();
    const auto solution = elastocapillary::solve_shooting(
        Gamma,
        deg_to_rad(alpha_deg),
        A,
        kappa,
        points,
        std::nullopt,
        elastocapillary::default_beta_min,
        residual_tol,
        max_nfev);
    const auto stop = Clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    return solution_json(solution, elapsed_ms);
}

std::string benchmark_endpoint(
    const std::map<std::string, std::string>& query,
    const std::filesystem::path& project_root) {
    const int runs = std::clamp(get_int(query, "runs", 10), 1, 100);
    const double Gamma = get_double(query, "Gamma", 1.0);
    const double alpha_deg = get_double(query, "alpha_deg", 90.0);
    const double A = get_double(query, "A", 1.0);
    const double kappa = get_double(query, "kappa", 1.0);
    const int points = std::clamp(get_int(query, "points", 120), 20, 1200);
    const int max_nfev = std::clamp(get_int(query, "max_nfev", 1200), 100, 5000);
    const double residual_tol = get_double(query, "residual_tol", 1.0e-5);

    elastocapillary::solve_shooting(
        Gamma,
        deg_to_rad(alpha_deg),
        A,
        kappa,
        points,
        std::nullopt,
        elastocapillary::default_beta_min,
        residual_tol,
        max_nfev);

    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(runs));
    elastocapillary::ShootingSolution last;
    for (int i = 0; i < runs; ++i) {
        const auto start = Clock::now();
        last = elastocapillary::solve_shooting(
            Gamma,
            deg_to_rad(alpha_deg),
            A,
            kappa,
            points,
            std::nullopt,
            elastocapillary::default_beta_min,
            residual_tol,
            max_nfev);
        const auto stop = Clock::now();
        timings.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    const double total = std::accumulate(timings.begin(), timings.end(), 0.0);
    const double avg = total / static_cast<double>(timings.size());
    const auto [min_it, max_it] = std::minmax_element(timings.begin(), timings.end());

    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"cpp\":{"
        << "\"available\":true,"
        << "\"runs\":" << runs << ','
        << "\"avg_ms\":" << avg << ','
        << "\"min_ms\":" << *min_it << ','
        << "\"max_ms\":" << *max_it << ','
        << "\"success\":" << (last.success ? "true" : "false") << ','
        << "\"scaled_residual_norm\":" << last.scaled_residual_norm
        << "},\"python\":" << python_benchmark_json(project_root, query)
        << "}";
    return out.str();
}

std::string content_type_for(const std::string& path) {
    if (path == "/" || path == "/index.html") {
        return "text/html; charset=utf-8";
    }
    return "application/json; charset=utf-8";
}

std::string http_response(int status, const std::string& content_type, const std::string& body) {
    std::ostringstream out;
    out << "HTTP/1.1 " << status << (status == 200 ? " OK" : " Error") << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "Cache-Control: no-store\r\n"
        << "\r\n"
        << body;
    return out.str();
}

void send_all(int client_fd, const std::string& response) {
    const char* data = response.data();
    std::size_t remaining = response.size();
    while (remaining > 0) {
        const ssize_t sent = send(client_fd, data, remaining, 0);
        if (sent <= 0) {
            return;
        }
        data += sent;
        remaining -= static_cast<std::size_t>(sent);
    }
}

std::string route_request(const std::string& target, const std::filesystem::path& project_root) {
    const std::string path = target.substr(0, target.find('?'));
    const auto query = parse_query(target);
    if (path == "/" || path == "/index.html") {
        return http_response(200, content_type_for(path), index_html);
    }
    if (path == "/favicon.ico") {
        return http_response(200, "image/x-icon", "");
    }
    try {
        if (path == "/api/solve") {
            return http_response(200, "application/json; charset=utf-8", solve_endpoint(query));
        }
        if (path == "/api/benchmark") {
            return http_response(200, "application/json; charset=utf-8", benchmark_endpoint(query, project_root));
        }
        if (path == "/api/health") {
            return http_response(200, "application/json; charset=utf-8", "{\"ok\":true}");
        }
    } catch (const std::exception& exc) {
        const std::string body = std::string("{\"error\":\"") + json_escape(exc.what()) + "\"}";
        return http_response(500, "application/json; charset=utf-8", body);
    }
    return http_response(404, "application/json; charset=utf-8", "{\"error\":\"not found\"}");
}

int parse_port(int argc, char** argv) {
    int port = default_port;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--port" || arg == "-p") && i + 1 < argc) {
            port = std::stoi(argv[++i]);
        }
    }
    return port;
}

}  // namespace

int main(int argc, char** argv) {
    const int port = parse_port(argc, argv);
    const std::filesystem::path project_root = project_root_from_executable(argv[0]);

    const int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        std::cerr << "socket failed\n";
        return 1;
    }
    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<uint16_t>(port));

    if (bind(server_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        std::cerr << "bind failed on 127.0.0.1:" << port << "\n";
        close(server_fd);
        return 1;
    }
    if (listen(server_fd, 16) < 0) {
        std::cerr << "listen failed\n";
        close(server_fd);
        return 1;
    }

    std::cout << "C++ elastocapillary interface running at http://127.0.0.1:" << port << "\n";
    std::cout << "Project root: " << project_root << "\n";

    while (true) {
        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        const int client_fd = accept(server_fd, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd < 0) {
            continue;
        }

        char buffer[65536];
        const ssize_t read_count = recv(client_fd, buffer, sizeof(buffer) - 1, 0);
        if (read_count <= 0) {
            close(client_fd);
            continue;
        }
        buffer[read_count] = '\0';
        std::istringstream request(buffer);
        std::string method;
        std::string target;
        request >> method >> target;
        if (method != "GET") {
            send_all(client_fd, http_response(405, "application/json; charset=utf-8", "{\"error\":\"method not allowed\"}"));
        } else {
            send_all(client_fd, route_request(target, project_root));
        }
        close(client_fd);
    }
}

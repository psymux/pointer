from __future__ import annotations

import json
import pathlib
import socket
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from pointer_targets import (
    AmbiguousTargetError,
    TargetResolutionError,
    TargetResolver,
    TargetSpec,
)


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pointer Control</title>
  <style>
    :root {
      --bg: #07151b;
      --panel: #10252d;
      --accent: #ffd166;
      --text: #ecf6f8;
      --muted: #9bb8bf;
      --danger: #ef476f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, sans-serif;
      background:
        radial-gradient(circle at top, rgba(255, 209, 102, 0.15), transparent 35%),
        linear-gradient(180deg, #07151b 0%, #091e26 100%);
      color: var(--text);
    }
    main { max-width: 980px; margin: 0 auto; padding: 16px; display: grid; gap: 16px; }
    section {
      background: rgba(16, 37, 45, 0.88);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 16px;
      padding: 18px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.28);
    }
    h1, h2 { margin: 0 0 12px; }
    h1 { font-size: 1.6rem; }
    h2 { font-size: 1.1rem; color: var(--accent); }
    .row { display: flex; flex-wrap: wrap; gap: 10px; }
    input, select, button {
      border-radius: 10px;
      border: 1px solid rgba(255, 255, 255, 0.1);
      padding: 12px 14px;
      font: inherit;
      font-size: 1rem;
      color: var(--text);
      background: rgba(0, 0, 0, 0.15);
      min-height: 44px;
    }
    input, select { min-width: 160px; flex: 1; }
    button {
      background: var(--accent);
      color: #1d1b17;
      border: none;
      cursor: pointer;
      font-weight: 700;
      flex: 1 0 auto;
    }
    button.secondary { background: rgba(255,255,255,0.08); color: var(--text); }
    button.danger { background: var(--danger); color: white; }
    ul { list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; }
    li {
      padding: 12px;
      border-radius: 12px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.05);
      display: grid;
      gap: 8px;
    }
    li.active { border-color: var(--accent); background: rgba(255, 209, 102, 0.08); }
    .muted { color: var(--muted); }
    pre {
      margin: 0;
      white-space: pre-wrap;
      font-size: 0.92rem;
      color: var(--muted);
    }
    .status-empty { color: var(--muted); }
    .status-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
    .status-name { font-size: 1.15rem; font-weight: 700; }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
    }
    .badge.up { background: rgba(6, 214, 160, 0.18); color: #06d6a0; }
    .badge.down { background: rgba(239, 71, 111, 0.18); color: var(--danger); }
    .status-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
      gap: 10px;
    }
    .stat { background: rgba(0, 0, 0, 0.18); border-radius: 10px; padding: 10px 12px; }
    .stat .label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }
    .stat .value { font-size: 1.25rem; font-weight: 700; font-variant-numeric: tabular-nums; }
    .error-banner {
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 10px;
      background: rgba(239, 71, 111, 0.15);
      color: var(--danger);
      font-size: 0.9rem;
    }
    .slider-field { display: grid; gap: 6px; margin-top: 14px; }
    .slider-field label { display: flex; justify-content: space-between; font-size: 0.9rem; color: var(--muted); }
    .slider-field input[type="range"] {
      width: 100%;
      min-width: 0;
      min-height: 32px;
      padding: 0;
      background: transparent;
      border: none;
    }
  </style>
</head>
<body>
  <main>
    <section>
      <h1>Pointer Control</h1>
      <form class="row" id="search-form">
        <input
          id="query"
          placeholder="Target name, ID, or catalog entry"
          autocomplete="off"
          autocapitalize="off"
          autocorrect="off"
          spellcheck="false"
          enterkeyhint="search"
        >
        <select id="kind">
          <option value="auto">Auto</option>
          <option value="satellite">Earth satellite</option>
          <option value="solar-system">Solar system</option>
          <option value="spacecraft">Interplanetary spacecraft</option>
          <option value="star">Star</option>
          <option value="constellation">Constellation</option>
          <option value="dso">Deep sky</option>
        </select>
        <button type="submit">Search</button>
      </form>
      <div id="action-error" class="error-banner" style="display: none;"></div>
    </section>

    <section>
      <h2>Active Status</h2>
      <div id="status" class="status-empty">Loading…</div>
    </section>

    <section>
      <h2>Search Results</h2>
      <ul id="results"><li class="muted">No search yet.</li></ul>
    </section>

    <section>
      <h2>Saved Presets</h2>
      <div class="row">
        <input id="preset-name" placeholder="Preset name">
        <button class="secondary" onclick="savePreset()">Save current target</button>
      </div>
      <div class="row" style="margin-top: 10px;">
        <button id="horizon-mode-btn" class="secondary" onclick="toggleHorizonMode()">Horizon mode: …</button>
      </div>
      <div id="horizon-mode-note" class="muted" style="display: none; margin-top: 6px;"></div>
      <ul id="presets" style="margin-top: 10px;"><li class="muted">Loading presets…</li></ul>
    </section>

    <section>
      <h2>Manual Control</h2>
      <div class="row">
        <button id="torque-btn" class="secondary" onclick="toggleTorque()" disabled>Torque: …</button>
      </div>
      <div class="slider-field">
        <label for="az-slider"><span>Azimuth</span><span id="az-value">–°</span></label>
        <input type="range" id="az-slider" min="0" max="360" step="0.5" disabled>
      </div>
      <div class="slider-field">
        <label for="alt-slider"><span>Altitude</span><span id="alt-value">–°</span></label>
        <input type="range" id="alt-slider" min="-90" max="90" step="0.5" disabled>
      </div>
      <div id="servo-status" class="status-grid" style="margin-top: 14px;"></div>
      <div id="servo-error" class="error-banner" style="display: none;"></div>
    </section>

    <section>
      <h2>Space-Track.org Credentials</h2>
      <div id="spacetrack-status" class="muted">Loading…</div>
      <form class="row" id="spacetrack-form" style="margin-top: 10px;">
        <input id="spacetrack-identity" placeholder="Username or email" autocomplete="off">
        <input id="spacetrack-password" type="password" placeholder="Password" autocomplete="off">
        <button type="submit">Save</button>
      </form>
      <div id="spacetrack-error" class="error-banner" style="display: none;"></div>
    </section>
  </main>
  <script>
    let activeSpec = null;
    let horizonModeEnabled = false;

    function specKey(spec) {
      if (!spec) return '';
      return [spec.kind, spec.query, spec.identifier || '', spec.source || ''].join('|');
    }

    function showActionError(message) {
      const el = document.getElementById('action-error');
      el.textContent = message;
      el.style.display = '';
    }
    function clearActionError() {
      document.getElementById('action-error').style.display = 'none';
    }

    const COMPASS_POINTS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
    function degToCompass(deg) {
      const normalized = ((deg % 360) + 360) % 360;
      return COMPASS_POINTS[Math.round(normalized / 22.5) % 16];
    }
    function formatAzDeg(deg) {
      return `${deg.toFixed(1)}° ${degToCompass(deg)}`;
    }
    function formatAltDeg(deg) {
      return `${deg.toFixed(1)}°`;
    }

    async function request(path, options) {
      const response = await fetch(path, options);
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || response.statusText);
      }
      return payload;
    }

    function renderTargetRow(result, onClickLabel, onClick, isActive) {
      const li = document.createElement('li');
      if (isActive) li.classList.add('active');
      const title = document.createElement('div');
      title.textContent = `${result.display_name} [${result.kind}]`;
      li.appendChild(title);

      const metaParts = [];
      if (result.description) metaParts.push(result.description);
      if (result.launch_date) metaParts.push(`Launched ${result.launch_date}`);
      if (metaParts.length) {
        const meta = document.createElement('div');
        meta.className = 'muted';
        meta.textContent = metaParts.join(' — ');
        li.appendChild(meta);
      }

      if (result.state) {
        const badge = document.createElement('span');
        badge.className = `badge ${result.state.is_visible ? 'up' : 'down'}`;
        badge.textContent = result.state.is_visible
          ? `Above horizon — ${formatAzDeg(result.state.az_deg)}, ${formatAltDeg(result.state.alt_deg)}`
          : `Below horizon — ${formatAltDeg(result.state.alt_deg)}`;
        li.appendChild(badge);
      } else if (result.state_error) {
        const err = document.createElement('div');
        err.className = 'muted';
        err.textContent = result.state_error;
        li.appendChild(err);
      }

      const button = document.createElement('button');
      button.textContent = isActive ? 'Tracking' : onClickLabel;
      button.onclick = onClick;
      li.appendChild(button);
      return li;
    }

    function renderStatus(payload) {
      const el = document.getElementById('status');
      if (!payload.active_target) {
        el.className = 'status-empty';
        el.textContent = payload.horizon_mode
          ? (payload.error || 'Horizon mode is on, waiting for a preset to rise above the horizon.')
          : 'No target selected. Search above and tap Track.';
        return;
      }
      const state = payload.state;
      el.className = '';
      el.innerHTML = '';

      const head = document.createElement('div');
      head.className = 'status-head';
      const name = document.createElement('div');
      name.className = 'status-name';
      name.textContent = state ? state.display_name : payload.active_target.query;
      head.appendChild(name);
      if (state) {
        const badge = document.createElement('span');
        badge.className = `badge ${state.is_visible ? 'up' : 'down'}`;
        badge.textContent = state.is_visible ? 'Above horizon' : 'Below horizon';
        head.appendChild(badge);
      }
      el.appendChild(head);

      if (state) {
        const grid = document.createElement('div');
        grid.className = 'status-grid';
        const stats = [
          ['Azimuth', formatAzDeg(state.az_deg)],
          ['Altitude', formatAltDeg(state.alt_deg)],
        ];
        if (state.distance != null) {
          stats.push(['Distance', `${state.distance.toFixed(2)} ${state.distance_unit || ''}`.trim()]);
        }
        stats.push(['Kind', payload.active_target.kind]);
        for (const [label, value] of stats) {
          const stat = document.createElement('div');
          stat.className = 'stat';
          stat.innerHTML = `<div class="label">${label}</div><div class="value">${value}</div>`;
          grid.appendChild(stat);
        }
        el.appendChild(grid);
      }

      if (!payload.servo_enabled) {
        const note = document.createElement('div');
        note.className = 'muted';
        note.style.marginTop = '10px';
        note.textContent = 'Servo output is disabled (preview only).';
        el.appendChild(note);
      }

      if (payload.horizon_mode) {
        const note = document.createElement('div');
        note.className = 'muted';
        note.style.marginTop = '10px';
        note.textContent = 'Selected automatically (horizon mode) — highest-priority saved preset currently above the horizon.';
        el.appendChild(note);
      }

      if (payload.error) {
        const err = document.createElement('div');
        err.className = 'error-banner';
        err.textContent = payload.error;
        el.appendChild(err);
      }
    }

    async function refreshStatus() {
      try {
        const payload = await request('/api/status');
        activeSpec = payload.active_target;
        horizonModeEnabled = payload.horizon_mode;
        setHorizonModeButtonLabel(horizonModeEnabled);
        renderStatus(payload);
      } catch (error) {
        const el = document.getElementById('status');
        el.className = 'status-empty';
        el.textContent = error.message;
      }
    }

    async function reorderPreset(names, from, to) {
      const reordered = names.slice();
      [reordered[from], reordered[to]] = [reordered[to], reordered[from]];
      try {
        await request('/api/presets/reorder', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ names: reordered })
        });
        clearActionError();
        await refreshPresets();
      } catch (error) {
        showActionError(`Couldn't reorder presets: ${error.message}`);
      }
    }

    async function refreshPresets() {
      try {
        const payload = await request('/api/presets/status');
        const list = document.getElementById('presets');
        list.innerHTML = '';
        if (!payload.presets.length) {
          list.innerHTML = '<li class="muted">No presets saved.</li>';
          return;
        }
        const names = payload.presets.map((preset) => preset.name);
        payload.presets.forEach((preset, index) => {
          const li = document.createElement('li');
          if (specKey(preset.spec) === specKey(activeSpec)) li.classList.add('active');
          li.innerHTML = `<strong>${preset.name}</strong><div class="muted">${preset.spec.kind}: ${preset.spec.query}</div>`;

          if (preset.state) {
            const badge = document.createElement('span');
            badge.className = `badge ${preset.state.is_visible ? 'up' : 'down'}`;
            badge.textContent = preset.state.is_visible
              ? `Above horizon — ${formatAzDeg(preset.state.az_deg)}, ${formatAltDeg(preset.state.alt_deg)}`
              : `Below horizon — ${formatAltDeg(preset.state.alt_deg)}`;
            li.appendChild(badge);
          } else if (preset.error) {
            const err = document.createElement('div');
            err.className = 'muted';
            err.textContent = preset.error;
            li.appendChild(err);
          }

          const row = document.createElement('div');
          row.className = 'row';

          const up = document.createElement('button');
          up.className = 'secondary';
          up.textContent = '▲';
          up.disabled = index === 0;
          up.onclick = () => reorderPreset(names, index, index - 1);
          row.appendChild(up);

          const down = document.createElement('button');
          down.className = 'secondary';
          down.textContent = '▼';
          down.disabled = index === names.length - 1;
          down.onclick = () => reorderPreset(names, index, index + 1);
          row.appendChild(down);

          const activate = document.createElement('button');
          activate.textContent = 'Activate';
          activate.onclick = async () => {
            try {
              await request(`/api/presets/${encodeURIComponent(preset.name)}/activate`, { method: 'POST' });
              clearActionError();
              await refreshStatus();
              await refreshPresets();
            } catch (error) {
              showActionError(`Couldn't activate preset '${preset.name}': ${error.message}`);
            }
          };
          row.appendChild(activate);

          const remove = document.createElement('button');
          remove.className = 'danger';
          remove.textContent = 'Delete';
          remove.onclick = async () => {
            try {
              await request(`/api/presets/${encodeURIComponent(preset.name)}`, { method: 'DELETE' });
              clearActionError();
              await refreshPresets();
            } catch (error) {
              showActionError(`Couldn't delete preset '${preset.name}': ${error.message}`);
            }
          };
          row.appendChild(remove);
          li.appendChild(row);
          list.appendChild(li);
        });
      } catch (error) {
        document.getElementById('presets').innerHTML = `<li class="muted">${error.message}</li>`;
      }
    }

    function setHorizonModeButtonLabel(enabled) {
      const btn = document.getElementById('horizon-mode-btn');
      btn.textContent = enabled ? 'Horizon mode: ON (tap to disable)' : 'Horizon mode: OFF (tap to enable)';
      btn.className = enabled ? 'danger' : 'secondary';
      const note = document.getElementById('horizon-mode-note');
      note.style.display = enabled ? '' : 'none';
      note.textContent = 'Points at the highest-priority saved preset (top of the list) that is currently above the horizon.';
    }

    async function toggleHorizonMode() {
      const enabling = !horizonModeEnabled;
      try {
        await request('/api/horizon-mode', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: enabling })
        });
        horizonModeEnabled = enabling;
        setHorizonModeButtonLabel(enabling);
        clearActionError();
        await refreshStatus();
        await refreshPresets();
      } catch (error) {
        showActionError(`Couldn't toggle horizon mode: ${error.message}`);
      }
    }

    async function searchTargets() {
      const query = document.getElementById('query').value.trim();
      const kind = document.getElementById('kind').value;
      if (!query) return;
      const list = document.getElementById('results');
      list.innerHTML = '<li class="muted">Searching…</li>';
      const payload = await request(`/api/search?q=${encodeURIComponent(query)}&kind=${encodeURIComponent(kind)}`);
      list.innerHTML = '';
      if (!payload.matches.length) {
        list.innerHTML = '<li class="muted">No matches.</li>';
        return;
      }
      for (const result of payload.matches) {
        const resultSpec = {
          kind: result.kind,
          query: result.query,
          identifier: result.identifier,
          source: result.source,
        };
        list.appendChild(renderTargetRow(result, 'Track', async () => {
          try {
            await request('/api/active-target', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ spec: resultSpec })
            });
            clearActionError();
            await refreshStatus();
            await refreshPresets();
          } catch (error) {
            showActionError(`Couldn't track ${result.display_name}: ${error.message}`);
          }
        }, specKey(resultSpec) === specKey(activeSpec)));
      }
    }

    async function savePreset() {
      const name = document.getElementById('preset-name').value.trim();
      if (!name) return;
      try {
        await request('/api/presets', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name })
        });
        clearActionError();
        document.getElementById('preset-name').value = '';
        await refreshPresets();
      } catch (error) {
        showActionError(`Couldn't save preset: ${error.message}`);
      }
    }

    document.getElementById('search-form').addEventListener('submit', (event) => {
      event.preventDefault();
      searchTargets().catch((error) => {
        const list = document.getElementById('results');
        list.innerHTML = `<li class="muted">${error.message}</li>`;
      });
    });

    const azSlider = document.getElementById('az-slider');
    const altSlider = document.getElementById('alt-slider');
    const torqueBtn = document.getElementById('torque-btn');
    let sliderActive = false;
    let sliderDirty = false;
    let lastSliderSend = 0;

    function setTorqueButtonLabel(enabled) {
      torqueBtn.textContent = enabled ? 'Torque: ON (tap to disable)' : 'Torque: OFF (tap to enable)';
      torqueBtn.className = enabled ? 'danger' : 'secondary';
      torqueBtn.dataset.enabled = String(enabled);
    }

    async function toggleTorque() {
      const enabling = torqueBtn.dataset.enabled !== 'true';
      try {
        await request('/api/servo/torque', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: enabling })
        });
        clearActionError();
        setTorqueButtonLabel(enabling);
      } catch (error) {
        showActionError(`Couldn't toggle torque: ${error.message}`);
      }
    }

    function sendManualPoint() {
      const az = parseFloat(azSlider.value);
      const alt = parseFloat(altSlider.value);
      document.getElementById('az-value').textContent = formatAzDeg(az);
      document.getElementById('alt-value').textContent = formatAltDeg(alt);
      const err = document.getElementById('servo-error');
      request('/api/servo/point', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ az_deg: az, alt_deg: alt })
      }).then((payload) => {
        const command = payload.command;
        if (command.az_clamped || command.alt_clamped) {
          err.style.display = '';
          err.textContent = `Requested position exceeds configured limits; clamped to az=${formatAzDeg(command.az_cmd_deg)}, alt=${formatAltDeg(command.alt_cmd_deg)}.`;
        } else {
          err.style.display = 'none';
        }
      }).catch((error) => {
        err.style.display = '';
        err.textContent = error.message;
      });
    }

    function onSliderInput() {
      sliderActive = true;
      const now = Date.now();
      if (now - lastSliderSend < 150) {
        sliderDirty = true;
        return;
      }
      lastSliderSend = now;
      sliderDirty = false;
      sendManualPoint();
    }

    function onSliderRelease() {
      lastSliderSend = Date.now();
      sliderDirty = false;
      sendManualPoint();
      sliderActive = false;
      refreshStatus();
      refreshPresets();
    }

    for (const [slider, valueEl, formatter] of [[azSlider, 'az-value', formatAzDeg], [altSlider, 'alt-value', formatAltDeg]]) {
      slider.addEventListener('input', () => {
        document.getElementById(valueEl).textContent = formatter(parseFloat(slider.value));
        onSliderInput();
      });
      slider.addEventListener('change', onSliderRelease);
      slider.addEventListener('pointerdown', () => { sliderActive = true; });
    }

    setInterval(() => {
      if (sliderDirty && Date.now() - lastSliderSend >= 150) {
        lastSliderSend = Date.now();
        sliderDirty = false;
        sendManualPoint();
      }
    }, 150);

    function renderServoStatus(payload) {
      const grid = document.getElementById('servo-status');
      const err = document.getElementById('servo-error');
      grid.innerHTML = '';

      if (!payload.available) {
        torqueBtn.disabled = true;
        azSlider.disabled = true;
        altSlider.disabled = true;
        setTorqueButtonLabel(false);
        grid.innerHTML = '<div class="muted">Servo output is disabled on the server (--disable-servo).</div>';
        err.style.display = 'none';
        return;
      }

      torqueBtn.disabled = false;
      azSlider.disabled = false;
      altSlider.disabled = false;

      const bothTorqueOn = payload.base.torque_enabled && payload.alt.torque_enabled;
      setTorqueButtonLabel(bothTorqueOn);

      if (!sliderActive) {
        azSlider.value = payload.base.position_deg;
        altSlider.value = payload.alt.position_deg;
        document.getElementById('az-value').textContent = formatAzDeg(payload.base.position_deg);
        document.getElementById('alt-value').textContent = formatAltDeg(payload.alt.position_deg);
      }

      const stats = [
        ['Az angle', formatAzDeg(payload.base.position_deg)],
        ['Az temp', `${payload.base.temperature_c}°C`],
        ['Az voltage', `${payload.base.voltage_v.toFixed(1)} V`],
        ['Az torque', payload.base.torque_enabled ? 'On' : 'Off'],
        ['Alt angle', formatAltDeg(payload.alt.position_deg)],
        ['Alt temp', `${payload.alt.temperature_c}°C`],
        ['Alt voltage', `${payload.alt.voltage_v.toFixed(1)} V`],
        ['Alt torque', payload.alt.torque_enabled ? 'On' : 'Off'],
      ];
      for (const [label, value] of stats) {
        const stat = document.createElement('div');
        stat.className = 'stat';
        stat.innerHTML = `<div class="label">${label}</div><div class="value">${value}</div>`;
        grid.appendChild(stat);
      }

      const hwError = payload.base.hardware_error_status || payload.alt.hardware_error_status;
      if (hwError) {
        err.style.display = '';
        err.textContent = `Servo hardware error status: base=${payload.base.hardware_error_status} alt=${payload.alt.hardware_error_status}`;
      } else {
        err.style.display = 'none';
      }
    }

    async function refreshServoStatus() {
      try {
        const payload = await request('/api/servo/status');
        renderServoStatus(payload);
      } catch (error) {
        const err = document.getElementById('servo-error');
        err.style.display = '';
        err.textContent = error.message;
      }
    }

    async function refreshSpacetrackStatus() {
      const el = document.getElementById('spacetrack-status');
      try {
        const payload = await request('/api/spacetrack/credentials');
        el.textContent = payload.configured
          ? `Configured as ${payload.identity}. Used as a fallback when Celestrak has no data for a search.`
          : 'Not configured. Satellite search only uses Celestrak (no fallback for very new, rare, or docked objects).';
      } catch (error) {
        el.textContent = error.message;
      }
    }

    document.getElementById('spacetrack-form').addEventListener('submit', async (event) => {
      event.preventDefault();
      const identity = document.getElementById('spacetrack-identity').value.trim();
      const password = document.getElementById('spacetrack-password').value;
      const err = document.getElementById('spacetrack-error');
      try {
        await request('/api/spacetrack/credentials', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ identity, password })
        });
        err.style.display = 'none';
        document.getElementById('spacetrack-password').value = '';
        await refreshSpacetrackStatus();
      } catch (error) {
        err.style.display = '';
        err.textContent = error.message;
      }
    });

    refreshStatus();
    refreshPresets();
    refreshServoStatus();
    refreshSpacetrackStatus();
    setInterval(refreshStatus, 1500);
    setInterval(refreshServoStatus, 3000);
    setInterval(refreshPresets, 5000);
  </script>
</body>
</html>
"""


class PointerTrackingService:
    def __init__(
        self,
        *,
        resolver: TargetResolver,
        observer_cfg: dict,
        pointer_factory,
        pointer_config: dict,
        preset_store: pathlib.Path,
        disable_servo: bool = False,
        update_seconds: float = 1.0,
    ):
        self.resolver = resolver
        self.observer_cfg = observer_cfg
        self.pointer_factory = pointer_factory
        self.pointer_config = pointer_config
        self.disable_servo = disable_servo
        self.update_seconds = update_seconds
        self.preset_store = preset_store
        self.preset_store.parent.mkdir(parents=True, exist_ok=True)
        self._observer_context = self.resolver.build_observer_context(observer_cfg)
        self._pointer = None
        self._active_spec: TargetSpec | None = None
        self._active_target = None
        self._last_state = None
        self._last_command = None
        self._last_error = None
        self._horizon_mode_enabled = False
        self._horizon_selected_preset: str | None = None
        self._preset_target_cache: dict[str, object] = {}
        self._lock = threading.Lock()
        self._pointer_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

        if not self.disable_servo:
            if (
                self.pointer_config["servo"].get("base_reference_ticks") is None
                or self.pointer_config["servo"].get("alt_reference_ticks") is None
            ):
                raise RuntimeError("Missing servo reference ticks; run --set-reference before enabling web tracking.")
            self._pointer = self.pointer_factory(self.pointer_config)
            self._pointer.open()

    def start(self):
        self._thread.start()

    def close(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._pointer is not None:
            self._pointer.close()

    def status(self) -> dict:
        with self._lock:
            return {
                "active_target": asdict(self._active_spec) if self._active_spec is not None else None,
                "state": self._last_state.as_dict() if self._last_state is not None else None,
                "servo_command": self._last_command,
                "error": self._last_error,
                "servo_enabled": self._pointer is not None,
                "horizon_mode": self._horizon_mode_enabled,
                "horizon_selected_preset": self._horizon_selected_preset,
            }

    def search(self, query: str, kind: str) -> list[dict]:
        matches = self.resolver.search(query, kind=kind)
        target_time = self.resolver.ts.now()
        results = []
        for match in matches:
            entry = asdict(match)
            entry["state"] = None
            entry["state_error"] = None
            try:
                spec = TargetSpec(kind=match.kind, query=match.query, source=match.source, identifier=match.identifier)
                target = self.resolver.resolve(spec, self.observer_cfg)
                entry["state"] = target.state_at(target_time, self._observer_context).as_dict()
            except Exception as exc:
                entry["state_error"] = str(exc)
            results.append(entry)
        return results

    def set_active_target(self, spec_payload: dict):
        spec = TargetSpec(
            kind=spec_payload.get("kind", "auto"),
            query=spec_payload.get("query", ""),
            source=spec_payload.get("source"),
            identifier=spec_payload.get("identifier"),
        )
        target = self.resolver.resolve(spec, self.observer_cfg)
        with self._lock:
            self._horizon_mode_enabled = False
            self._horizon_selected_preset = None
            self._active_spec = spec
            self._active_target = target
            self._last_error = None

    def list_presets(self) -> list[dict]:
        if not self.preset_store.exists():
            return []
        payload = json.loads(self.preset_store.read_text())
        return payload.get("presets", [])

    def save_current_preset(self, name: str):
        with self._lock:
            if self._active_spec is None:
                raise RuntimeError("No active target to save.")
            presets = self.list_presets()
            filtered = [preset for preset in presets if preset["name"] != name]
            filtered.append({"name": name, "spec": asdict(self._active_spec)})
            self.preset_store.write_text(json.dumps({"presets": filtered}, indent=2, sort_keys=True) + "\n")

    def delete_preset(self, name: str):
        presets = [preset for preset in self.list_presets() if preset["name"] != name]
        self.preset_store.write_text(json.dumps({"presets": presets}, indent=2, sort_keys=True) + "\n")
        self._preset_target_cache.pop(name, None)

    def activate_preset(self, name: str):
        for preset in self.list_presets():
            if preset["name"] == name:
                self.set_active_target(preset["spec"])
                return
        raise RuntimeError(f"Preset '{name}' was not found.")

    def reorder_presets(self, names: list[str]):
        presets = self.list_presets()
        by_name = {preset["name"]: preset for preset in presets}
        if set(names) != set(by_name):
            raise RuntimeError("Reorder list must contain exactly the current preset names.")
        reordered = [by_name[name] for name in names]
        self.preset_store.write_text(json.dumps({"presets": reordered}, indent=2, sort_keys=True) + "\n")

    def set_horizon_mode(self, enabled: bool):
        with self._lock:
            self._horizon_mode_enabled = bool(enabled)
            if enabled:
                self._active_spec = None
                self._active_target = None
            else:
                self._horizon_selected_preset = None

    def _resolve_preset_state(self, name: str, spec_payload: dict, target_time):
        spec = TargetSpec(
            kind=spec_payload.get("kind", "auto"),
            query=spec_payload.get("query", ""),
            source=spec_payload.get("source"),
            identifier=spec_payload.get("identifier"),
        )
        target = self._preset_target_cache.get(name)
        if target is None:
            target = self.resolver.resolve(spec, self.observer_cfg)
            self._preset_target_cache[name] = target
        try:
            state = target.state_at(target_time, self._observer_context)
        except TargetResolutionError:
            target = self.resolver.resolve(spec, self.observer_cfg)
            self._preset_target_cache[name] = target
            state = target.state_at(target_time, self._observer_context)
        return spec, target, state

    def list_presets_with_state(self) -> list[dict]:
        target_time = self.resolver.ts.now()
        results = []
        for preset in self.list_presets():
            name = preset["name"]
            entry = {"name": name, "spec": preset["spec"], "state": None, "error": None}
            try:
                _, _, state = self._resolve_preset_state(name, preset["spec"], target_time)
                entry["state"] = state.as_dict()
            except Exception as exc:
                entry["error"] = str(exc)
            results.append(entry)
        return results

    def _select_horizon_target(self, target_time):
        for preset in self.list_presets():
            name = preset["name"]
            try:
                spec, target, state = self._resolve_preset_state(name, preset["spec"], target_time)
            except Exception:
                continue
            if state.is_visible:
                return name, spec, target, state
        return None

    def set_torque_enabled(self, enabled: bool):
        if self._pointer is None:
            raise RuntimeError("Servo output is disabled (--disable-servo).")
        with self._pointer_lock:
            self._pointer.set_torque_enabled(bool(enabled))

    def manual_point(self, az_deg: float, alt_deg: float) -> dict:
        if self._pointer is None:
            raise RuntimeError("Servo output is disabled (--disable-servo).")
        with self._lock:
            self._horizon_mode_enabled = False
            self._horizon_selected_preset = None
            self._active_spec = None
            self._active_target = None
        with self._pointer_lock:
            command = self._pointer.point(float(az_deg), float(alt_deg))
        with self._lock:
            self._last_command = command
            self._last_state = None
            self._last_error = None
        return command

    def read_servo_status(self) -> dict:
        if self._pointer is None:
            return {"available": False}
        with self._pointer_lock:
            status = self._pointer.read_status()
        status["available"] = True
        return status

    def get_spacetrack_status(self) -> dict:
        return self.resolver.get_spacetrack_status()

    def set_spacetrack_credentials(self, identity: str, password: str) -> None:
        self.resolver.set_spacetrack_credentials(identity, password)

    def _run_loop(self):
        while not self._stop_event.wait(self.update_seconds):
            with self._lock:
                horizon_mode = self._horizon_mode_enabled
                active_spec = self._active_spec
                active_target = self._active_target

            target_time = self.resolver.ts.now()

            if horizon_mode:
                try:
                    selected = self._select_horizon_target(target_time)
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    continue
                if selected is None:
                    with self._lock:
                        self._horizon_selected_preset = None
                        self._active_spec = None
                        self._active_target = None
                        self._last_state = None
                        self._last_error = "No saved presets are currently above the horizon."
                    continue
                name, spec, target, state = selected
                command = None
                if self._pointer is not None:
                    with self._pointer_lock:
                        command = self._pointer.point(state.az_deg, state.alt_deg)
                with self._lock:
                    self._horizon_selected_preset = name
                    self._active_spec = spec
                    self._active_target = target
                    self._last_state = state
                    self._last_command = command
                    self._last_error = None
                continue

            if active_spec is None or active_target is None:
                continue

            try:
                try:
                    state = active_target.state_at(target_time, self._observer_context)
                except TargetResolutionError:
                    active_target = self.resolver.resolve(active_spec, self.observer_cfg)
                    state = active_target.state_at(target_time, self._observer_context)
                command = None
                if self._pointer is not None:
                    with self._pointer_lock:
                        command = self._pointer.point(state.az_deg, state.alt_deg)
                with self._lock:
                    self._active_target = active_target
                    self._last_state = state
                    self._last_command = command
                    self._last_error = None
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)


def _detect_lan_ip() -> str | None:
    """Best-effort guess at this machine's LAN IP (no packets actually sent)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()


def serve_web_app(
    *,
    resolver: TargetResolver,
    observer_cfg: dict,
    pointer_factory,
    pointer_config: dict,
    disable_servo: bool,
    host: str,
    port: int,
    update_seconds: float,
    preset_store: pathlib.Path,
):
    service = PointerTrackingService(
        resolver=resolver,
        observer_cfg=observer_cfg,
        pointer_factory=pointer_factory,
        pointer_config=pointer_config,
        disable_servo=disable_servo,
        update_seconds=update_seconds,
        preset_store=preset_store,
    )
    service.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, payload: dict, *, status: int = HTTPStatus.OK):
            data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                self._send_json(service.status())
                return

            if parsed.path == "/api/search":
                params = parse_qs(parsed.query)
                query = params.get("q", [""])[0]
                kind = params.get("kind", ["auto"])[0]
                self._send_json({"matches": service.search(query, kind)})
                return

            if parsed.path == "/api/presets":
                self._send_json({"presets": service.list_presets()})
                return

            if parsed.path == "/api/presets/status":
                self._send_json({"presets": service.list_presets_with_state()})
                return

            if parsed.path == "/api/servo/status":
                try:
                    self._send_json(service.read_servo_status())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/spacetrack/credentials":
                self._send_json(service.get_spacetrack_status())
                return

            self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/active-target":
                    payload = self._read_json()
                    service.set_active_target(payload["spec"])
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/presets":
                    payload = self._read_json()
                    service.save_current_preset(payload["name"])
                    self._send_json({"ok": True})
                    return

                if parsed.path.startswith("/api/presets/") and parsed.path.endswith("/activate"):
                    name = parsed.path[len("/api/presets/"):-len("/activate")].strip("/")
                    service.activate_preset(name)
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/presets/reorder":
                    payload = self._read_json()
                    service.reorder_presets(payload["names"])
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/horizon-mode":
                    payload = self._read_json()
                    service.set_horizon_mode(bool(payload["enabled"]))
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/servo/torque":
                    payload = self._read_json()
                    service.set_torque_enabled(bool(payload["enabled"]))
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/servo/point":
                    payload = self._read_json()
                    command = service.manual_point(payload["az_deg"], payload["alt_deg"])
                    self._send_json({"ok": True, "command": command})
                    return

                if parsed.path == "/api/spacetrack/credentials":
                    payload = self._read_json()
                    service.set_spacetrack_credentials(payload.get("identity", ""), payload.get("password", ""))
                    self._send_json({"ok": True})
                    return
            except AmbiguousTargetError as exc:
                self._send_json(
                    {"error": str(exc), "matches": [asdict(match) for match in exc.matches]},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def do_DELETE(self):
            parsed = urlparse(self.path)
            if parsed.path.startswith("/api/presets/"):
                name = parsed.path[len("/api/presets/"):].strip("/")
                try:
                    service.delete_preset(name)
                    self._send_json({"ok": True})
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return

            self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        print(f"Serving pointer control UI at http://{host}:{port}")
        if host in ("0.0.0.0", "::"):
            lan_ip = _detect_lan_ip()
            if lan_ip:
                print(f"  From your phone (same network): http://{lan_ip}:{port}")
        server.serve_forever()
    finally:
        server.server_close()
        service.close()

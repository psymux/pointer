from __future__ import annotations

import json
import pathlib
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from pointer_display import DisplayService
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
    .tabs {
      display: flex;
      gap: 8px;
      padding: 6px;
      border-radius: 14px;
      background: rgba(16, 37, 45, 0.88);
      border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .tabs button {
      flex: 1;
      background: transparent;
      color: var(--muted);
      font-weight: 600;
      padding: 10px 8px;
    }
    .tabs button.active { background: var(--accent); color: #1d1b17; font-weight: 700; }
    .tab-panel { display: grid; gap: 16px; }
    .tab-panel[hidden] { display: none; }
    .section-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
    .section-head h2 { margin: 0; }
    .collapse-btn { flex: 0 0 auto; }
    [hidden] { display: none; }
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
    <h1 style="margin: 0;">Pointer Control</h1>
    <nav class="tabs" id="tabs">
      <button type="button" class="active" data-tab="track">Track</button>
      <button type="button" data-tab="control">Control</button>
      <button type="button" data-tab="settings">Settings</button>
    </nav>
    <div id="action-error" class="error-banner" style="display: none;"></div>

    <div class="tab-panel" id="tab-track">
      <section>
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
        <div class="section-head">
          <h2>Saved Presets</h2>
          <button id="presets-collapse" class="secondary collapse-btn" onclick="toggleCollapse('presets')">Hide</button>
        </div>
        <div id="presets-body">
          <div class="row">
            <input id="presets-name" placeholder="Preset name">
            <button class="secondary" onclick="saveCurrentItem('presets')">Save current target</button>
          </div>
          <div class="row" style="margin-top: 10px;">
            <button id="presets-horizon-btn" class="secondary" onclick="toggleHorizonMode('presets')">Horizon mode: …</button>
          </div>
          <div id="presets-horizon-note" class="muted" style="display: none; margin-top: 6px;"></div>
          <ul id="presets-list" style="margin-top: 10px;"><li class="muted">Loading…</li></ul>
        </div>
      </section>

      <section>
        <div class="section-head">
          <h2>Electron Payloads</h2>
          <button id="electron-collapse" class="secondary collapse-btn" onclick="toggleCollapse('electron')">Hide</button>
        </div>
        <div id="electron-body">
          <div class="muted">Rocket Lab Electron payloads (rocket bodies excluded).</div>
          <div class="row" style="margin-top: 10px;">
            <input id="electron-name" placeholder="Item name">
            <button class="secondary" onclick="saveCurrentItem('electron')">Save current target</button>
            <button class="secondary" onclick="resetList('electron')">Reset to default</button>
          </div>
          <div class="row" style="margin-top: 10px;">
            <button id="electron-horizon-btn" class="secondary" onclick="toggleHorizonMode('electron')">Horizon mode: …</button>
          </div>
          <div id="electron-horizon-note" class="muted" style="display: none; margin-top: 6px;"></div>
          <ul id="electron-list" style="margin-top: 10px;"><li class="muted">Loading…</li></ul>
        </div>
      </section>
    </div>

    <div class="tab-panel" id="tab-control" hidden>
      <section>
        <h2>Manual Control</h2>
        <div class="muted">Moving either slider takes over from whatever is being tracked.</div>
        <div class="row" style="margin-top: 12px;">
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
        <h2>Reference Pose</h2>
        <div class="muted">
          Tell the pointer where it is aimed right now; every angle it commands
          afterwards is measured from that pose.
        </div>
        <div id="calibration-assumed" class="error-banner" style="display: none;"></div>
        <div id="calibration-pose" class="status-grid" style="margin-top: 14px;"></div>
        <div class="muted" style="margin-top: 12px;">Turn torque off under Manual Control above to aim the pointer by hand, then save the pose here.</div>
        <div class="row" style="margin-top: 14px;">
          <input id="cal-ref-az" type="number" step="0.1" placeholder="Azimuth now (°)" inputmode="decimal">
          <input id="cal-ref-alt" type="number" step="0.1" placeholder="Altitude now (°)" inputmode="decimal">
          <button onclick="setReferencePose()">Save as current pose</button>
        </div>
        <div class="row" style="margin-top: 10px;">
          <button class="secondary" onclick="setReferencePose(0, 0)">It's at north / horizon</button>
          <button class="secondary" onclick="homePointer()">Point at north / horizon</button>
        </div>
        <div id="calibration-error" class="error-banner" style="display: none;"></div>
        <div id="calibration-note" class="muted" style="display: none; margin-top: 10px;"></div>
      </section>

      <section>
        <h2>Direction of Rotation</h2>
        <div class="muted">Reverse an axis that swings away from the target instead of towards it.</div>
        <div class="row" style="margin-top: 14px;">
          <button id="cal-base-dir-btn" class="secondary" onclick="toggleDirection('base_dir')">Azimuth: …</button>
          <button id="cal-alt-dir-btn" class="secondary" onclick="toggleDirection('alt_dir')">Altitude: …</button>
        </div>
        <div class="muted" style="margin-top: 10px;">
          Reversing an axis keeps the reference pose, so the pointer stays correct at that
          pose and moves the other way from it.
        </div>
      </section>

      <section>
        <h2>Trim</h2>
        <div class="muted">A constant nudge added to every commanded angle — for correcting a small, even aiming error.</div>
        <form class="row" id="cal-offsets-form" style="margin-top: 14px;">
          <input id="cal-az-offset" type="number" step="0.1" placeholder="Azimuth trim (°)" inputmode="decimal">
          <input id="cal-alt-offset" type="number" step="0.1" placeholder="Altitude trim (°)" inputmode="decimal">
          <button type="submit">Save trim</button>
        </form>
      </section>
    </div>

    <div class="tab-panel" id="tab-settings" hidden>
      <section id="display-section" style="display: none;">
        <h2>e-Paper Display</h2>
        <div id="display-status"></div>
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
    </div>
  </main>
  <script>
    let activeSpec = null;
    let horizonModeList = null;
    const MANAGED_LISTS = ['presets', 'electron'];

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
        el.textContent = payload.horizon_mode_list
          ? (payload.error || `Horizon mode ("${payload.horizon_mode_list}") is on, waiting for an item to rise above the horizon.`)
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
        // A servo that was switched off is normal; one that will not attach is not.
        const note = document.createElement('div');
        note.style.marginTop = '10px';
        if (payload.servo_disabled) {
          note.className = 'muted';
          note.textContent = 'Servo output is disabled (preview only).';
        } else {
          note.className = 'error-banner';
          note.textContent = payload.servo_error
            ? `Servo is not connected: ${payload.servo_error} — still tracking, retrying in the background.`
            : 'Servo is not connected — still tracking, retrying in the background.';
        }
        el.appendChild(note);
      }

      if (payload.horizon_mode_list) {
        const note = document.createElement('div');
        note.className = 'muted';
        note.style.marginTop = '10px';
        note.textContent = `Selected automatically (horizon mode: ${payload.horizon_mode_list}) — highest-priority item currently above the horizon.`;
        el.appendChild(note);
      }

      if (payload.error) {
        const err = document.createElement('div');
        err.className = 'error-banner';
        err.textContent = payload.error;
        el.appendChild(err);
      }
    }

    function formatAge(seconds) {
      if (seconds == null) return 'never';
      if (seconds < 60) return `${Math.round(seconds)}s ago`;
      if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
      return `${Math.floor(seconds / 3600)}h ago`;
    }

    function renderDisplay(display) {
      const section = document.getElementById('display-section');
      // Nothing to say when the panel was never switched on.
      if (!display || !display.enabled) {
        section.style.display = 'none';
        return;
      }
      section.style.display = '';

      const el = document.getElementById('display-status');
      el.innerHTML = '';

      const head = document.createElement('div');
      head.className = 'status-head';
      const name = document.createElement('div');
      name.className = 'status-name';
      // The panel can lag the tracker, so say what it shows, not what is tracked.
      name.textContent = display.target_name || display.note || 'Nothing drawn yet';
      head.appendChild(name);
      const badge = document.createElement('span');
      badge.className = `badge ${display.attached ? 'up' : 'down'}`;
      badge.textContent = display.attached ? 'Attached' : 'Offline';
      head.appendChild(badge);
      el.appendChild(head);

      if (display.attached) {
        const grid = document.createElement('div');
        grid.className = 'status-grid';
        const stats = [['Last refresh', formatAge(display.seconds_since_refresh)]];
        if (display.distance_text) stats.push(['Showing', display.distance_text]);
        if (display.min_refresh_seconds != null) {
          stats.push(['Refresh limit', `${Math.round(display.min_refresh_seconds)}s`]);
        }
        for (const [label, value] of stats) {
          const stat = document.createElement('div');
          stat.className = 'stat';
          stat.innerHTML = `<div class="label">${label}</div><div class="value">${value}</div>`;
          grid.appendChild(stat);
        }
        el.appendChild(grid);
      }

      if (display.update_pending) {
        const note = document.createElement('div');
        note.className = 'muted';
        note.style.marginTop = '10px';
        note.textContent = 'An update is waiting out the refresh limit — retargeting redraws immediately.';
        el.appendChild(note);
      }

      if (display.error) {
        const err = document.createElement('div');
        err.className = 'error-banner';
        err.textContent = display.error;
        el.appendChild(err);
      }
    }

    async function refreshStatus() {
      try {
        const payload = await request('/api/status');
        activeSpec = payload.active_target;
        horizonModeList = payload.horizon_mode_list;
        updateHorizonModeButtons();
        renderStatus(payload);
        renderDisplay(payload.display);
      } catch (error) {
        const el = document.getElementById('status');
        el.className = 'status-empty';
        el.textContent = error.message;
      }
    }

    async function reorderItem(listId, names, from, to) {
      const reordered = names.slice();
      [reordered[from], reordered[to]] = [reordered[to], reordered[from]];
      try {
        await request(`/api/lists/${encodeURIComponent(listId)}/reorder`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ names: reordered })
        });
        clearActionError();
        await refreshList(listId);
      } catch (error) {
        showActionError(`Couldn't reorder: ${error.message}`);
      }
    }

    const COLLAPSE_STORAGE_KEY = 'pointer-collapsed-lists';
    const collapsedLists = {};
    const listCounts = {};

    function readStoredCollapse() {
      try {
        Object.assign(collapsedLists, JSON.parse(localStorage.getItem(COLLAPSE_STORAGE_KEY) || '{}'));
      } catch (error) {
        // Storage can be unavailable or hold junk; every list just starts open.
      }
    }

    function renderCollapse(listId) {
      const collapsed = Boolean(collapsedLists[listId]);
      document.getElementById(`${listId}-body`).hidden = collapsed;
      const btn = document.getElementById(`${listId}-collapse`);
      const count = listCounts[listId];
      btn.textContent = collapsed
        ? (count == null ? 'Show' : `Show (${count})`)
        : 'Hide';
    }

    function toggleCollapse(listId) {
      collapsedLists[listId] = !collapsedLists[listId];
      try {
        localStorage.setItem(COLLAPSE_STORAGE_KEY, JSON.stringify(collapsedLists));
      } catch (error) {
        // As above: the collapse still works, it just won't be remembered.
      }
      renderCollapse(listId);
      // Collapsed lists are not polled, so what is on screen went stale.
      if (!collapsedLists[listId]) refreshList(listId);
    }

    function refreshVisibleLists() {
      return Promise.all(MANAGED_LISTS.filter((listId) => !collapsedLists[listId]).map(refreshList));
    }

    async function refreshList(listId) {
      try {
        const payload = await request(`/api/lists/${encodeURIComponent(listId)}/status`);
        const list = document.getElementById(`${listId}-list`);
        list.innerHTML = '';
        // Shown on the collapsed header, so it survives the list being hidden.
        listCounts[listId] = payload.items.length;
        renderCollapse(listId);
        if (!payload.items.length) {
          list.innerHTML = '<li class="muted">No items.</li>';
          return;
        }
        const names = payload.items.map((item) => item.name);
        payload.items.forEach((item, index) => {
          const li = document.createElement('li');
          if (specKey(item.spec) === specKey(activeSpec)) li.classList.add('active');
          li.innerHTML = `<strong>${item.name}</strong><div class="muted">${item.spec.kind}: ${item.spec.query}</div>`;

          if (item.state) {
            const badge = document.createElement('span');
            badge.className = `badge ${item.state.is_visible ? 'up' : 'down'}`;
            badge.textContent = item.state.is_visible
              ? `Above horizon — ${formatAzDeg(item.state.az_deg)}, ${formatAltDeg(item.state.alt_deg)}`
              : `Below horizon — ${formatAltDeg(item.state.alt_deg)}`;
            li.appendChild(badge);
          } else if (item.error) {
            const err = document.createElement('div');
            err.className = 'muted';
            err.textContent = item.error;
            li.appendChild(err);
          }

          const row = document.createElement('div');
          row.className = 'row';

          const up = document.createElement('button');
          up.className = 'secondary';
          up.textContent = '▲';
          up.disabled = index === 0;
          up.onclick = () => reorderItem(listId, names, index, index - 1);
          row.appendChild(up);

          const down = document.createElement('button');
          down.className = 'secondary';
          down.textContent = '▼';
          down.disabled = index === names.length - 1;
          down.onclick = () => reorderItem(listId, names, index, index + 1);
          row.appendChild(down);

          const activate = document.createElement('button');
          activate.textContent = 'Activate';
          activate.onclick = async () => {
            try {
              await request(`/api/lists/${encodeURIComponent(listId)}/${encodeURIComponent(item.name)}/activate`, { method: 'POST' });
              clearActionError();
              await refreshStatus();
              await refreshList(listId);
            } catch (error) {
              showActionError(`Couldn't activate '${item.name}': ${error.message}`);
            }
          };
          row.appendChild(activate);

          const remove = document.createElement('button');
          remove.className = 'danger';
          remove.textContent = 'Delete';
          remove.onclick = async () => {
            try {
              await request(`/api/lists/${encodeURIComponent(listId)}/${encodeURIComponent(item.name)}`, { method: 'DELETE' });
              clearActionError();
              await refreshList(listId);
            } catch (error) {
              showActionError(`Couldn't delete '${item.name}': ${error.message}`);
            }
          };
          row.appendChild(remove);
          li.appendChild(row);
          list.appendChild(li);
        });
      } catch (error) {
        document.getElementById(`${listId}-list`).innerHTML = `<li class="muted">${error.message}</li>`;
      }
    }

    async function resetList(listId) {
      if (!confirm(`Reset "${listId}" back to its default list? This replaces everything currently in it.`)) return;
      try {
        await request(`/api/lists/${encodeURIComponent(listId)}/reset`, { method: 'POST' });
        clearActionError();
        await refreshList(listId);
      } catch (error) {
        showActionError(`Couldn't reset list: ${error.message}`);
      }
    }

    function updateHorizonModeButtons() {
      for (const listId of MANAGED_LISTS) {
        const btn = document.getElementById(`${listId}-horizon-btn`);
        if (!btn) continue;
        const active = horizonModeList === listId;
        btn.textContent = active ? 'Horizon mode: ON (tap to disable)' : 'Horizon mode: OFF (tap to enable)';
        btn.className = active ? 'danger' : 'secondary';
        const note = document.getElementById(`${listId}-horizon-note`);
        note.style.display = active ? '' : 'none';
        note.textContent = 'Points at the highest-priority item (top of the list) that is currently above the horizon.';
      }
    }

    async function toggleHorizonMode(listId) {
      const newList = horizonModeList === listId ? null : listId;
      try {
        await request('/api/horizon-mode', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ list: newList })
        });
        horizonModeList = newList;
        updateHorizonModeButtons();
        clearActionError();
        await refreshStatus();
        await refreshVisibleLists();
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
            await refreshVisibleLists();
          } catch (error) {
            showActionError(`Couldn't track ${result.display_name}: ${error.message}`);
          }
        }, specKey(resultSpec) === specKey(activeSpec)));
      }
    }

    async function saveCurrentItem(listId) {
      const input = document.getElementById(`${listId}-name`);
      const name = input.value.trim();
      if (!name) return;
      try {
        await request(`/api/lists/${encodeURIComponent(listId)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name })
        });
        clearActionError();
        input.value = '';
        await refreshList(listId);
      } catch (error) {
        showActionError(`Couldn't save: ${error.message}`);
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
    let torqueEnabled = false;
    let sliderActive = false;
    let sliderDirty = false;
    let lastSliderSend = 0;

    function setTorqueButtonLabel(enabled) {
      torqueEnabled = enabled;
      torqueBtn.textContent = enabled ? 'Torque: ON (tap to disable)' : 'Torque: OFF (tap to enable)';
      torqueBtn.className = enabled ? 'danger' : 'secondary';
    }

    async function toggleTorque() {
      const enabling = !torqueEnabled;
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
      refreshVisibleLists();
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
        if (payload.disabled) {
          grid.innerHTML = '<div class="muted">Servo output is disabled on the server (--disable-servo).</div>';
          err.style.display = 'none';
        } else {
          grid.innerHTML = '<div class="muted">Waiting for the servo bus — retrying in the background.</div>';
          err.style.display = '';
          err.textContent = payload.error
            ? `Servo is not connected: ${payload.error}`
            : 'Servo is not connected.';
        }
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

    let lastServoStatus = null;

    async function refreshServoStatus() {
      try {
        lastServoStatus = await request('/api/servo/status');
        renderServoStatus(lastServoStatus);
        renderCalibrationPose(lastServoStatus);
      } catch (error) {
        lastServoStatus = null;
        const err = document.getElementById('servo-error');
        err.style.display = '';
        err.textContent = error.message;
        renderCalibrationPose(null);
      }
    }

    let calibration = null;

    function showCalibrationError(message) {
      const el = document.getElementById('calibration-error');
      el.style.display = message ? '' : 'none';
      if (message) el.textContent = message;
    }

    function showCalibrationNote(message) {
      const el = document.getElementById('calibration-note');
      el.style.display = message ? '' : 'none';
      if (message) el.textContent = message;
    }

    function formatReference(ticks, angleText) {
      return ticks == null ? 'not set' : `${angleText} at ${ticks} ticks`;
    }

    function renderCalibrationPose(servo) {
      const grid = document.getElementById('calibration-pose');
      grid.innerHTML = '';
      const stats = [];
      if (servo && servo.available) {
        // Where the pointer is right now, which is what a reference pins down.
        stats.push(['Aimed at', formatAzDeg(servo.base.position_deg)]);
        stats.push(['Altitude', formatAltDeg(servo.alt.position_deg)]);
        stats.push(['Az encoder', `${servo.base.position_ticks} ticks`]);
        stats.push(['Alt encoder', `${servo.alt.position_ticks} ticks`]);
      }
      if (calibration) {
        stats.push(['Az reference', formatReference(calibration.base_reference_ticks, formatAzDeg(calibration.base_reference_az_deg))]);
        stats.push(['Alt reference', formatReference(calibration.alt_reference_ticks, formatAltDeg(calibration.alt_reference_alt_deg))]);
      }
      for (const [label, value] of stats) {
        const stat = document.createElement('div');
        stat.className = 'stat';
        stat.innerHTML = `<div class="label">${label}</div><div class="value" style="font-size: 1rem;">${value}</div>`;
        grid.appendChild(stat);
      }
      if (servo && !servo.available) {
        const note = document.createElement('div');
        note.className = 'muted';
        note.textContent = servo.disabled
          ? 'Servo output is disabled on the server (--disable-servo); the reference pose cannot be read.'
          : `Servo is not connected${servo.error ? `: ${servo.error}` : '.'}`;
        grid.appendChild(note);
      }
    }

    function renderCalibration() {
      if (!calibration) return;
      // An untouched pointer assumes its encoder zero is north/horizon, which
      // is drivable but almost certainly wrong — say so until it is set.
      const assumed = document.getElementById('calibration-assumed');
      assumed.style.display = calibration.reference_is_assumed ? '' : 'none';
      assumed.textContent = 'Not calibrated yet: the pointer is assuming its encoder zero is north on the horizon. Aim it and save the pose below.';
      for (const [key, id, label] of [['base_dir', 'cal-base-dir-btn', 'Azimuth'], ['alt_dir', 'cal-alt-dir-btn', 'Altitude']]) {
        const btn = document.getElementById(id);
        const reversed = calibration[key] === -1;
        btn.textContent = `${label}: ${reversed ? 'reversed' : 'normal'}`;
        btn.className = reversed ? 'danger' : 'secondary';
      }
      for (const [key, id] of [['az_offset_deg', 'cal-az-offset'], ['alt_offset_deg', 'cal-alt-offset']]) {
        const input = document.getElementById(id);
        // Leave a value alone while it is being typed into.
        if (document.activeElement !== input) input.value = calibration[key];
      }
    }

    async function refreshCalibration() {
      try {
        calibration = await request('/api/calibration');
        renderCalibration();
        // The pose panel shows the saved reference alongside the live one.
        renderCalibrationPose(lastServoStatus);
      } catch (error) {
        showCalibrationError(error.message);
      }
    }

    async function setReferencePose(az, alt) {
      const azInput = document.getElementById('cal-ref-az');
      const altInput = document.getElementById('cal-ref-alt');
      const azDeg = az === undefined ? parseFloat(azInput.value) : az;
      const altDeg = alt === undefined ? parseFloat(altInput.value) : alt;
      if (!Number.isFinite(azDeg) || !Number.isFinite(altDeg)) {
        showCalibrationError('Enter the azimuth and altitude the pointer is aimed at right now.');
        return;
      }
      try {
        calibration = await request('/api/calibration/reference', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ az_deg: azDeg, alt_deg: altDeg })
        });
        showCalibrationError(null);
        azInput.value = '';
        altInput.value = '';
        renderCalibration();
        showCalibrationNote(`Saved: this pose is ${formatAzDeg(azDeg)}, ${formatAltDeg(altDeg)}.`);
        await refreshServoStatus();
      } catch (error) {
        showCalibrationError(`Couldn't save the reference pose: ${error.message}`);
      }
    }

    async function homePointer() {
      try {
        await request('/api/servo/point', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ az_deg: 0, alt_deg: 0 })
        });
        showCalibrationError(null);
        showCalibrationNote('Pointing at north / horizon — that stops tracking, so check it and pick a target again.');
      } catch (error) {
        showCalibrationError(`Couldn't point at north / horizon: ${error.message}`);
      }
    }

    async function toggleDirection(key) {
      if (!calibration) return;
      const next = { base_dir: calibration.base_dir, alt_dir: calibration.alt_dir };
      next[key] = next[key] === -1 ? 1 : -1;
      try {
        calibration = await request('/api/calibration/directions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(next)
        });
        showCalibrationError(null);
        showCalibrationNote('Direction saved. Point at north / horizon to check it.');
        renderCalibration();
      } catch (error) {
        showCalibrationError(`Couldn't change direction: ${error.message}`);
      }
    }

    document.getElementById('cal-offsets-form').addEventListener('submit', async (event) => {
      event.preventDefault();
      const azOffset = parseFloat(document.getElementById('cal-az-offset').value);
      const altOffset = parseFloat(document.getElementById('cal-alt-offset').value);
      if (!Number.isFinite(azOffset) || !Number.isFinite(altOffset)) {
        showCalibrationError('Trim needs a number for both axes (0 for none).');
        return;
      }
      try {
        calibration = await request('/api/calibration/offsets', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ az_offset_deg: azOffset, alt_offset_deg: altOffset })
        });
        showCalibrationError(null);
        showCalibrationNote(`Trim saved: azimuth ${azOffset.toFixed(1)}°, altitude ${altOffset.toFixed(1)}°.`);
        renderCalibration();
      } catch (error) {
        showCalibrationError(`Couldn't save trim: ${error.message}`);
      }
    });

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

    const TABS = ['track', 'control', 'settings'];
    // Phones that used the app before Manual and Calibration were merged still
    // have the old tab stored.
    const RENAMED_TABS = { manual: 'control', calibrate: 'control' };
    const TAB_STORAGE_KEY = 'pointer-active-tab';
    let activeTab = 'track';

    function refreshActiveTab() {
      // Only the visible tab is polled: resolving a list of a hundred-odd
      // satellites is not work to do for a panel nobody is looking at.
      if (activeTab === 'track') {
        refreshStatus();
        refreshVisibleLists();
        return;
      }
      if (activeTab === 'control') {
        refreshServoStatus();
        refreshCalibration();
        return;
      }
      // Settings carries the e-Paper panel's status, which rides on /api/status.
      refreshStatus();
      refreshSpacetrackStatus();
    }

    function selectTab(tab) {
      const requested = RENAMED_TABS[tab] || tab;
      activeTab = TABS.includes(requested) ? requested : 'track';
      for (const button of document.querySelectorAll('#tabs button')) {
        button.classList.toggle('active', button.dataset.tab === activeTab);
      }
      for (const name of TABS) {
        document.getElementById(`tab-${name}`).hidden = name !== activeTab;
      }
      try {
        localStorage.setItem(TAB_STORAGE_KEY, activeTab);
      } catch (error) {
        // Storage can be unavailable (private browsing); the tab still works.
      }
      refreshActiveTab();
    }

    for (const button of document.querySelectorAll('#tabs button')) {
      button.onclick = () => selectTab(button.dataset.tab);
    }

    let storedTab = null;
    try {
      storedTab = localStorage.getItem(TAB_STORAGE_KEY);
    } catch (error) {
      // As above.
    }
    readStoredCollapse();
    MANAGED_LISTS.forEach(renderCollapse);
    selectTab(storedTab || 'track');

    function listIsPolled(listId) {
      return activeTab === 'track' && !collapsedLists[listId];
    }

    setInterval(() => { if (activeTab === 'track') refreshStatus(); }, 1500);
    setInterval(() => { if (activeTab === 'settings') refreshStatus(); }, 5000);
    setInterval(() => { if (activeTab === 'control') refreshServoStatus(); }, 3000);
    setInterval(() => { if (listIsPolled('presets')) refreshList('presets'); }, 5000);
    setInterval(() => { if (listIsPolled('electron')) refreshList('electron'); }, 20000);
  </script>
</body>
</html>
"""


DEFAULT_LISTS: dict[str, list[dict]] = {
    # All currently-orbiting Rocket Lab Electron payloads (rocket bodies
    # excluded), verified against Celestrak SATCAT (LAUNCH_SITE=RLLB for
    # Mahia, NZ, plus the three confirmed orbital Electron batches from
    # Wallops/LC-2: 2023-01-24 HawkEye 360 Cluster 6, 2024-03-21 NROL-123,
    # 2025-12-18 STP-S30. Snapshot as of 2026-07-25.
    #
    # The classified NRO payloads (USA 294/301/302/303/334/335/352) are kept
    # even though no public elements exist for them, so the list stays a true
    # record of what Electron has put up; they show a "no TLE" note in the UI.
    "electron": [
        {"name": 'GLOBAL-4', "spec": {"kind": "satellite", "query": 'GLOBAL-4', "identifier": '44499', "source": "celestrak"}},
        {"name": 'PALISADE', "spec": {"kind": "satellite", "query": 'PALISADE', "identifier": '44634', "source": "celestrak"}},
        {"name": 'USA 294', "spec": {"kind": "satellite", "query": 'USA 294', "identifier": '45110', "source": "celestrak"}},
        {"name": 'USA 301', "spec": {"kind": "satellite", "query": 'USA 301', "identifier": '45723', "source": "celestrak"}},
        {"name": 'USA 302', "spec": {"kind": "satellite", "query": 'USA 302', "identifier": '45724', "source": "celestrak"}},
        {"name": 'USA 303', "spec": {"kind": "satellite", "query": 'USA 303', "identifier": '45725', "source": "celestrak"}},
        {"name": 'ANDESITE', "spec": {"kind": "satellite", "query": 'ANDESITE', "identifier": '45726', "source": "celestrak"}},
        {"name": 'M2 PATHFINDER', "spec": {"kind": "satellite", "query": 'M2 PATHFINDER', "identifier": '45727', "source": "celestrak"}},
        {"name": 'DRAGRACER 2 (AUGURY)', "spec": {"kind": "satellite", "query": 'DRAGRACER 2 (AUGURY)', "identifier": '46955', "source": "celestrak"}},
        {"name": 'GMS-T', "spec": {"kind": "satellite", "query": 'GMS-T', "identifier": '47346', "source": "celestrak"}},
        {"name": 'GLOBAL-9', "spec": {"kind": "satellite", "query": 'GLOBAL-9', "identifier": '47971', "source": "celestrak"}},
        {"name": 'MONOLITH', "spec": {"kind": "satellite", "query": 'MONOLITH', "identifier": '49052', "source": "celestrak"}},
        {"name": 'GLOBAL-14', "spec": {"kind": "satellite", "query": 'GLOBAL-14', "identifier": '49469', "source": "celestrak"}},
        {"name": 'GLOBAL-17', "spec": {"kind": "satellite", "query": 'GLOBAL-17', "identifier": '49949', "source": "celestrak"}},
        {"name": 'GLOBAL-16', "spec": {"kind": "satellite", "query": 'GLOBAL-16', "identifier": '49950', "source": "celestrak"}},
        {"name": 'GLOBAL-18', "spec": {"kind": "satellite", "query": 'GLOBAL-18', "identifier": '52196', "source": "celestrak"}},
        {"name": 'BRO-6', "spec": {"kind": "satellite", "query": 'BRO-6', "identifier": '52422', "source": "celestrak"}},
        {"name": 'CAPSTONE', "spec": {"kind": "satellite", "query": 'CAPSTONE', "identifier": '52914', "source": "celestrak"}},
        {"name": 'USA 334', "spec": {"kind": "satellite", "query": 'USA 334', "identifier": '53102', "source": "celestrak"}},
        {"name": 'USA 335', "spec": {"kind": "satellite", "query": 'USA 335', "identifier": '53352', "source": "celestrak"}},
        {"name": 'STRIX-1', "spec": {"kind": "satellite", "query": 'STRIX-1', "identifier": '53815', "source": "celestrak"}},
        {"name": 'OTB-3-GAZELLE', "spec": {"kind": "satellite", "query": 'OTB-3-GAZELLE', "identifier": '54023', "source": "celestrak"}},
        {"name": 'MATS', "spec": {"kind": "satellite", "query": 'MATS', "identifier": '54227', "source": "celestrak"}},
        {"name": 'HAWK-6B', "spec": {"kind": "satellite", "query": 'HAWK-6B', "identifier": '55324', "source": "celestrak"}},
        {"name": 'HAWK-6C', "spec": {"kind": "satellite", "query": 'HAWK-6C', "identifier": '55326', "source": "celestrak"}},
        {"name": 'HAWK-6A', "spec": {"kind": "satellite", "query": 'HAWK-6A', "identifier": '55327', "source": "celestrak"}},
        {"name": 'GLOBAL-19', "spec": {"kind": "satellite", "query": 'GLOBAL-19', "identifier": '55982', "source": "celestrak"}},
        {"name": 'GLOBAL-5', "spec": {"kind": "satellite", "query": 'GLOBAL-5', "identifier": '55983', "source": "celestrak"}},
        {"name": 'STARLING 4', "spec": {"kind": "satellite", "query": 'STARLING 4', "identifier": '57386', "source": "celestrak"}},
        {"name": 'STARLING 2', "spec": {"kind": "satellite", "query": 'STARLING 2', "identifier": '57387', "source": "celestrak"}},
        {"name": 'STARLING 1', "spec": {"kind": "satellite", "query": 'STARLING 1', "identifier": '57388', "source": "celestrak"}},
        {"name": 'STARLING 3', "spec": {"kind": "satellite", "query": 'STARLING 3', "identifier": '57389', "source": "celestrak"}},
        {"name": 'LEMUR-2-DEVERILL-M-T', "spec": {"kind": "satellite", "query": 'LEMUR-2-DEVERILL-M-T', "identifier": '57391', "source": "celestrak"}},
        {"name": 'LEO 3', "spec": {"kind": "satellite", "query": 'LEO 3', "identifier": '57392', "source": "celestrak"}},
        {"name": 'CAPELLA-11 (ACADIA-1)', "spec": {"kind": "satellite", "query": 'CAPELLA-11 (ACADIA-1)', "identifier": '57693', "source": "celestrak"}},
        {"name": 'QPS-SAR-5 (TSUKUYOMI-I)', "spec": {"kind": "satellite", "query": 'QPS-SAR-5 (TSUKUYOMI-I)', "identifier": '58578', "source": "celestrak"}},
        {"name": 'LEMUR-2-NIMBUS2000', "spec": {"kind": "satellite", "query": 'LEMUR-2-NIMBUS2000', "identifier": '58899', "source": "celestrak"}},
        {"name": 'LEMUR-2-VALHALLA', "spec": {"kind": "satellite", "query": 'LEMUR-2-VALHALLA', "identifier": '58900', "source": "celestrak"}},
        {"name": 'LEMUR-2-CAEL', "spec": {"kind": "satellite", "query": 'LEMUR-2-CAEL', "identifier": '58903', "source": "celestrak"}},
        {"name": 'ADRAS-J', "spec": {"kind": "satellite", "query": 'ADRAS-J', "identifier": '58992', "source": "celestrak"}},
        {"name": 'STRIX-3', "spec": {"kind": "satellite", "query": 'STRIX-3', "identifier": '59224', "source": "celestrak"}},
        {"name": 'USA 352', "spec": {"kind": "satellite", "query": 'USA 352', "identifier": '59288', "source": "celestrak"}},
        {"name": 'MOLA', "spec": {"kind": "satellite", "query": 'MOLA', "identifier": '59289', "source": "celestrak"}},
        {"name": 'AEROCUBE 16A', "spec": {"kind": "satellite", "query": 'AEROCUBE 16A', "identifier": '59290', "source": "celestrak"}},
        {"name": 'AEROCUBE 16B', "spec": {"kind": "satellite", "query": 'AEROCUBE 16B', "identifier": '59291', "source": "celestrak"}},
        {"name": 'NEONSAT-1', "spec": {"kind": "satellite", "query": 'NEONSAT-1', "identifier": '59587', "source": "celestrak"}},
        {"name": 'ACS3', "spec": {"kind": "satellite", "query": 'ACS3', "identifier": '59588', "source": "celestrak"}},
        {"name": 'PREFIRE-2', "spec": {"kind": "satellite", "query": 'PREFIRE-2', "identifier": '59881', "source": "celestrak"}},
        {"name": 'PREFIRE-1', "spec": {"kind": "satellite", "query": 'PREFIRE-1', "identifier": '59965', "source": "celestrak"}},
        {"name": 'KINEIS-1B', "spec": {"kind": "satellite", "query": 'KINEIS-1B', "identifier": '60079', "source": "celestrak"}},
        {"name": 'KINEIS-1C', "spec": {"kind": "satellite", "query": 'KINEIS-1C', "identifier": '60081', "source": "celestrak"}},
        {"name": 'KINEIS-1D', "spec": {"kind": "satellite", "query": 'KINEIS-1D', "identifier": '60082', "source": "celestrak"}},
        {"name": 'KINEIS-1E', "spec": {"kind": "satellite", "query": 'KINEIS-1E', "identifier": '60083', "source": "celestrak"}},
        {"name": 'KINEIS-1A', "spec": {"kind": "satellite", "query": 'KINEIS-1A', "identifier": '60084', "source": "celestrak"}},
        {"name": 'STRIX-4', "spec": {"kind": "satellite", "query": 'STRIX-4', "identifier": '60352', "source": "celestrak"}},
        {"name": 'CAPELLA-13 (ACADIA-3)', "spec": {"kind": "satellite", "query": 'CAPELLA-13 (ACADIA-3)', "identifier": '60419', "source": "celestrak"}},
        {"name": 'KINEIS-3C', "spec": {"kind": "satellite", "query": 'KINEIS-3C', "identifier": '61220', "source": "celestrak"}},
        {"name": 'KINEIS-3D', "spec": {"kind": "satellite", "query": 'KINEIS-3D', "identifier": '61221', "source": "celestrak"}},
        {"name": 'KINEIS-3E', "spec": {"kind": "satellite", "query": 'KINEIS-3E', "identifier": '61222', "source": "celestrak"}},
        {"name": 'KINEIS-3A', "spec": {"kind": "satellite", "query": 'KINEIS-3A', "identifier": '61223', "source": "celestrak"}},
        {"name": 'KINEIS-3B', "spec": {"kind": "satellite", "query": 'KINEIS-3B', "identifier": '61224', "source": "celestrak"}},
        {"name": 'KINEIS-5C', "spec": {"kind": "satellite", "query": 'KINEIS-5C', "identifier": '62081', "source": "celestrak"}},
        {"name": 'KINEIS-5D', "spec": {"kind": "satellite", "query": 'KINEIS-5D', "identifier": '62082', "source": "celestrak"}},
        {"name": 'KINEIS-5E', "spec": {"kind": "satellite", "query": 'KINEIS-5E', "identifier": '62083', "source": "celestrak"}},
        {"name": 'KINEIS-5A', "spec": {"kind": "satellite", "query": 'KINEIS-5A', "identifier": '62084', "source": "celestrak"}},
        {"name": 'KINEIS-5B', "spec": {"kind": "satellite", "query": 'KINEIS-5B', "identifier": '62085', "source": "celestrak"}},
        {"name": 'STRIX-2', "spec": {"kind": "satellite", "query": 'STRIX-2', "identifier": '62406', "source": "celestrak"}},
        {"name": 'KINEIS-2C', "spec": {"kind": "satellite", "query": 'KINEIS-2C', "identifier": '62929', "source": "celestrak"}},
        {"name": 'KINEIS-2D', "spec": {"kind": "satellite", "query": 'KINEIS-2D', "identifier": '62930', "source": "celestrak"}},
        {"name": 'KINEIS-2E', "spec": {"kind": "satellite", "query": 'KINEIS-2E', "identifier": '62931', "source": "celestrak"}},
        {"name": 'KINEIS-2A', "spec": {"kind": "satellite", "query": 'KINEIS-2A', "identifier": '62932', "source": "celestrak"}},
        {"name": 'KINEIS-2B', "spec": {"kind": "satellite", "query": 'KINEIS-2B', "identifier": '62934', "source": "celestrak"}},
        {"name": 'GLOBAL-31', "spec": {"kind": "satellite", "query": 'GLOBAL-31', "identifier": '63027', "source": "celestrak"}},
        {"name": 'QPS-SAR-9 (SUSANOO-I)', "spec": {"kind": "satellite", "query": 'QPS-SAR-9 (SUSANOO-I)', "identifier": '63205', "source": "celestrak"}},
        {"name": 'KINEIS-4E', "spec": {"kind": "satellite", "query": 'KINEIS-4E', "identifier": '63300', "source": "celestrak"}},
        {"name": 'KINEIS-4C', "spec": {"kind": "satellite", "query": 'KINEIS-4C', "identifier": '63301', "source": "celestrak"}},
        {"name": 'KINEIS-4D', "spec": {"kind": "satellite", "query": 'KINEIS-4D', "identifier": '63302', "source": "celestrak"}},
        {"name": 'KINEIS-4A', "spec": {"kind": "satellite", "query": 'KINEIS-4A', "identifier": '63303', "source": "celestrak"}},
        {"name": 'KINEIS-4B', "spec": {"kind": "satellite", "query": 'KINEIS-4B', "identifier": '63304', "source": "celestrak"}},
        {"name": 'LEMUR-2-UNTITLED-SC', "spec": {"kind": "satellite", "query": 'LEMUR-2-UNTITLED-SC', "identifier": '63351', "source": "celestrak"}},
        {"name": 'LEMUR-2-ESPERANZA', "spec": {"kind": "satellite", "query": 'LEMUR-2-ESPERANZA', "identifier": '63352', "source": "celestrak"}},
        {"name": 'LEMUR-2-KREMPEL-BRO2', "spec": {"kind": "satellite", "query": 'LEMUR-2-KREMPEL-BRO2', "identifier": '63353', "source": "celestrak"}},
        {"name": 'LEMUR-2-THERMORAPTOR', "spec": {"kind": "satellite", "query": 'LEMUR-2-THERMORAPTOR', "identifier": '63354', "source": "celestrak"}},
        {"name": 'LEMUR-2-NEUROSPICY', "spec": {"kind": "satellite", "query": 'LEMUR-2-NEUROSPICY', "identifier": '63355', "source": "celestrak"}},
        {"name": 'LEMUR-2-TILLINFINITY', "spec": {"kind": "satellite", "query": 'LEMUR-2-TILLINFINITY', "identifier": '63356', "source": "celestrak"}},
        {"name": 'LEMUR-2-KREMPEL-BRO1', "spec": {"kind": "satellite", "query": 'LEMUR-2-KREMPEL-BRO1', "identifier": '63357', "source": "celestrak"}},
        {"name": 'LEMUR-2-LANGER2SPACE', "spec": {"kind": "satellite", "query": 'LEMUR-2-LANGER2SPACE', "identifier": '63358', "source": "celestrak"}},
        {"name": 'QPS-SAR-10 (WADATSUMI-I)', "spec": {"kind": "satellite", "query": 'QPS-SAR-10 (WADATSUMI-I)', "identifier": '64055', "source": "celestrak"}},
        {"name": 'GLOBAL-32', "spec": {"kind": "satellite", "query": 'GLOBAL-32', "identifier": '64231', "source": "celestrak"}},
        {"name": 'QPS-SAR-11 (YAMATSUMI-I)', "spec": {"kind": "satellite", "query": 'QPS-SAR-11 (YAMATSUMI-I)', "identifier": '64340', "source": "celestrak"}},
        {"name": 'HAWK-12C', "spec": {"kind": "satellite", "query": 'HAWK-12C', "identifier": '64621', "source": "celestrak"}},
        {"name": 'HAWK-12B', "spec": {"kind": "satellite", "query": 'HAWK-12B', "identifier": '64622', "source": "celestrak"}},
        {"name": 'HAWK-12A', "spec": {"kind": "satellite", "query": 'HAWK-12A', "identifier": '64623', "source": "celestrak"}},
        {"name": 'KESTREL-0A', "spec": {"kind": "satellite", "query": 'KESTREL-0A', "identifier": '64624', "source": "celestrak"}},
        {"name": 'LYRA-4', "spec": {"kind": "satellite", "query": 'LYRA-4', "identifier": '64691', "source": "celestrak"}},
        {"name": 'QPS-SAR-12 (KUSHINADA-I)', "spec": {"kind": "satellite", "query": 'QPS-SAR-12 (KUSHINADA-I)', "identifier": '65116', "source": "celestrak"}},
        {"name": 'DRESDEN', "spec": {"kind": "satellite", "query": 'DRESDEN', "identifier": '65297', "source": "celestrak"}},
        {"name": 'FOURIER', "spec": {"kind": "satellite", "query": 'FOURIER', "identifier": '65298', "source": "celestrak"}},
        {"name": 'STARK', "spec": {"kind": "satellite", "query": 'STARK', "identifier": '65299', "source": "celestrak"}},
        {"name": 'BASIL', "spec": {"kind": "satellite", "query": 'BASIL', "identifier": '65301', "source": "celestrak"}},
        {"name": 'DOJO', "spec": {"kind": "satellite", "query": 'DOJO', "identifier": '65302', "source": "celestrak"}},
        {"name": 'STRIX-5', "spec": {"kind": "satellite", "query": 'STRIX-5', "identifier": '65971', "source": "celestrak"}},
        {"name": 'QPS-SAR-14 (YACHIHOKO-I)', "spec": {"kind": "satellite", "query": 'QPS-SAR-14 (YACHIHOKO-I)', "identifier": '66316', "source": "celestrak"}},
        {"name": 'GLOBAL-33', "spec": {"kind": "satellite", "query": 'GLOBAL-33', "identifier": '66554', "source": "celestrak"}},
        {"name": 'RAISE-4', "spec": {"kind": "satellite", "query": 'RAISE-4', "identifier": '67073', "source": "celestrak"}},
        {"name": 'DISKSAT C', "spec": {"kind": "satellite", "query": 'DISKSAT C', "identifier": '67219', "source": "celestrak"}},
        {"name": 'DISKSAT B', "spec": {"kind": "satellite", "query": 'DISKSAT B', "identifier": '67220', "source": "celestrak"}},
        {"name": 'DISKSAT D', "spec": {"kind": "satellite", "query": 'DISKSAT D', "identifier": '67221', "source": "celestrak"}},
        {"name": 'DISKSAT A', "spec": {"kind": "satellite", "query": 'DISKSAT A', "identifier": '67222', "source": "celestrak"}},
        {"name": 'QPS-SAR-15 (SUKUNAMI-I)', "spec": {"kind": "satellite", "query": 'QPS-SAR-15 (SUKUNAMI-I)', "identifier": '67228', "source": "celestrak"}},
        {"name": 'MR-2', "spec": {"kind": "satellite", "query": 'MR-2', "identifier": '67556', "source": "celestrak"}},
        {"name": 'MR-1', "spec": {"kind": "satellite", "query": 'MR-1', "identifier": '67557', "source": "celestrak"}},
        {"name": 'NEONSAT-1A', "spec": {"kind": "satellite", "query": 'NEONSAT-1A', "identifier": '67614', "source": "celestrak"}},
        {"name": 'GLOBAL-34', "spec": {"kind": "satellite", "query": 'GLOBAL-34', "identifier": '68098', "source": "celestrak"}},
        {"name": 'STRIX-6', "spec": {"kind": "satellite", "query": 'STRIX-6', "identifier": '68291', "source": "celestrak"}},
        {"name": 'LPNTSAT-001 (IOD-1)', "spec": {"kind": "satellite", "query": 'LPNTSAT-001 (IOD-1)', "identifier": '68408', "source": "celestrak"}},
        {"name": 'LPNTSAT-002 (IOD-2)', "spec": {"kind": "satellite", "query": 'LPNTSAT-002 (IOD-2)', "identifier": '68409', "source": "celestrak"}},
        {"name": 'FSI-SAT2', "spec": {"kind": "satellite", "query": 'FSI-SAT2', "identifier": '68792', "source": "celestrak"}},
        {"name": 'KAKUSHIN RISING OBJECT B', "spec": {"kind": "satellite", "query": 'KAKUSHIN RISING OBJECT B', "identifier": '68793', "source": "celestrak"}},
        {"name": 'KAKUSHIN RISING OBJECT C', "spec": {"kind": "satellite", "query": 'KAKUSHIN RISING OBJECT C', "identifier": '68794', "source": "celestrak"}},
        {"name": 'ORIGAMISAT-2', "spec": {"kind": "satellite", "query": 'ORIGAMISAT-2', "identifier": '68795', "source": "celestrak"}},
        {"name": 'ARICA-2', "spec": {"kind": "satellite", "query": 'ARICA-2', "identifier": '68796', "source": "celestrak"}},
        {"name": 'WASEDA-SAT-ZERO-II', "spec": {"kind": "satellite", "query": 'WASEDA-SAT-ZERO-II', "identifier": '68797', "source": "celestrak"}},
        {"name": 'MAGNARO-II', "spec": {"kind": "satellite", "query": 'MAGNARO-II', "identifier": '68798', "source": "celestrak"}},
        {"name": 'KAKUSHIN RISING OBJECT H', "spec": {"kind": "satellite", "query": 'KAKUSHIN RISING OBJECT H', "identifier": '68799', "source": "celestrak"}},
        {"name": 'STRIX-7', "spec": {"kind": "satellite", "query": 'STRIX-7', "identifier": '69177', "source": "celestrak"}},
        {"name": 'VICTUS HAZE PUMA', "spec": {"kind": "satellite", "query": 'VICTUS HAZE PUMA', "identifier": '69646', "source": "celestrak"}},
        {"name": 'STRIX-8', "spec": {"kind": "satellite", "query": 'STRIX-8', "identifier": '69701', "source": "celestrak"}},
    ],
}


# The servo bus often is not ready when the board boots (the pointer powers up
# on a separate supply), so the web app comes up without it and keeps retrying
# this often rather than dying and leaving nothing to look at.
SERVO_RETRY_SECONDS = 10.0

# What a pointer nobody has calibrated yet assumes: that its encoder zero is
# north on the horizon. Wrong, but complete, so the servos can be driven — and
# so calibrated from the web UI's Control tab — on a brand new install. Shared with
# main.default_pointer_config(), which builds its servo defaults from it.
UNCALIBRATED_SERVO_REFERENCE = {
    "base_reference_ticks": 0,
    "alt_reference_ticks": 0,
    "base_reference_az_deg": 0.0,
    "alt_reference_alt_deg": 0.0,
}


def reference_is_assumed(servo_cfg: dict) -> bool:
    """True while the reference pose is still the untouched default."""
    return all(servo_cfg.get(key) == value for key, value in UNCALIBRATED_SERVO_REFERENCE.items())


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
        save_config=None,
    ):
        self.resolver = resolver
        self.observer_cfg = observer_cfg
        self.pointer_factory = pointer_factory
        self.pointer_config = pointer_config
        self.save_config = save_config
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
        self._horizon_mode_list: str | None = None
        self._horizon_selected_item: str | None = None
        self._target_cache: dict[tuple[str, str], object] = {}
        self._lock = threading.Lock()
        self._pointer_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._servo_error: str | None = None
        self._servo_retry_after = 0.0

        if not self.disable_servo:
            self._try_open_pointer()

    def _try_open_pointer(self) -> bool:
        """Attach to the servo bus, recording rather than raising on failure.

        Returns True once a pointer is connected. Safe to call as often as you
        like: a pointer that is already open is left alone, and attempts after
        a failure are held off so a dead bus cannot become a hot loop on the
        serial port.
        """
        if self._pointer is not None:
            return True
        if time.monotonic() < self._servo_retry_after:
            return False

        self._servo_retry_after = time.monotonic() + SERVO_RETRY_SECONDS
        pointer = None
        try:
            if (
                self.pointer_config["servo"].get("base_reference_ticks") is None
                or self.pointer_config["servo"].get("alt_reference_ticks") is None
            ):
                raise RuntimeError(
                    "Missing servo reference ticks; the config has no encoder mapping "
                    "to command against."
                )
            pointer = self.pointer_factory(self.pointer_config)
            pointer.open()
        except Exception as exc:
            # A half-built pointer still holds the serial port, which would stop
            # the next retry from ever succeeding.
            if pointer is not None:
                try:
                    pointer.close()
                except Exception:
                    pass
            with self._lock:
                self._servo_error = str(exc)
            print(f"Servo unavailable, continuing without it: {exc}", file=sys.stderr)
            return False

        with self._lock:
            self._pointer = pointer
            self._servo_error = None
        return True

    def _drop_pointer(self, exc: Exception):
        """Let go of the bus after a command fails, so the retry path can reattach."""
        with self._lock:
            pointer, self._pointer = self._pointer, None
            self._servo_error = str(exc)
        self._servo_retry_after = time.monotonic() + SERVO_RETRY_SECONDS
        if pointer is not None:
            try:
                pointer.close()
            except Exception:
                pass
        print(f"Lost the servo bus, will keep retrying: {exc}", file=sys.stderr)

    def _point_at(self, state):
        """Command the servos, returning None when there are none attached."""
        if self._pointer is None:
            return None
        try:
            with self._pointer_lock:
                return self._pointer.point(state.az_deg, state.alt_deg)
        except Exception as exc:
            self._drop_pointer(exc)
            return None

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
                "servo_disabled": self.disable_servo,
                "servo_error": self._servo_error,
                "horizon_mode_list": self._horizon_mode_list,
                "horizon_selected_item": self._horizon_selected_item,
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
            self._horizon_mode_list = None
            self._horizon_selected_item = None
            self._active_spec = spec
            self._active_target = target
            self._last_error = None

    def _load_all_lists(self) -> dict[str, list[dict]]:
        if not self.preset_store.exists():
            payload = {}
        else:
            payload = json.loads(self.preset_store.read_text())
        if "lists" in payload:
            lists = payload["lists"]
        else:
            # Legacy single-list shape: {"presets": [...]}
            lists = {"presets": payload.get("presets", [])}
        seeded = False
        for list_id, default_items in DEFAULT_LISTS.items():
            if list_id not in lists:
                lists[list_id] = [dict(item) for item in default_items]
                seeded = True
        if seeded:
            self._save_all_lists(lists)
        return lists

    def _save_all_lists(self, lists: dict[str, list[dict]]) -> None:
        self.preset_store.write_text(json.dumps({"lists": lists}, indent=2, sort_keys=True) + "\n")

    def list_items(self, list_id: str) -> list[dict]:
        return self._load_all_lists().get(list_id, [])

    def save_current_item(self, list_id: str, name: str):
        with self._lock:
            if self._active_spec is None:
                raise RuntimeError("No active target to save.")
            lists = self._load_all_lists()
            items = [item for item in lists.get(list_id, []) if item["name"] != name]
            items.append({"name": name, "spec": asdict(self._active_spec)})
            lists[list_id] = items
            self._save_all_lists(lists)

    def delete_item(self, list_id: str, name: str):
        lists = self._load_all_lists()
        lists[list_id] = [item for item in lists.get(list_id, []) if item["name"] != name]
        self._save_all_lists(lists)
        self._target_cache.pop((list_id, name), None)

    def activate_item(self, list_id: str, name: str):
        for item in self.list_items(list_id):
            if item["name"] == name:
                self.set_active_target(item["spec"])
                return
        raise RuntimeError(f"'{name}' was not found.")

    def reorder_items(self, list_id: str, names: list[str]):
        lists = self._load_all_lists()
        items = lists.get(list_id, [])
        by_name = {item["name"]: item for item in items}
        if set(names) != set(by_name):
            raise RuntimeError("Reorder list must contain exactly the current item names.")
        lists[list_id] = [by_name[name] for name in names]
        self._save_all_lists(lists)

    def reset_list(self, list_id: str):
        if list_id not in DEFAULT_LISTS:
            raise RuntimeError(f"'{list_id}' has no default configuration to reset to.")
        lists = self._load_all_lists()
        lists[list_id] = [dict(item) for item in DEFAULT_LISTS[list_id]]
        self._save_all_lists(lists)
        for key in [key for key in self._target_cache if key[0] == list_id]:
            del self._target_cache[key]

    def set_horizon_mode(self, list_id: str | None):
        with self._lock:
            self._horizon_mode_list = list_id
            if list_id is not None:
                self._active_spec = None
                self._active_target = None
            else:
                self._horizon_selected_item = None

    def _resolve_item_state(self, list_id: str, name: str, spec_payload: dict, target_time):
        spec = TargetSpec(
            kind=spec_payload.get("kind", "auto"),
            query=spec_payload.get("query", ""),
            source=spec_payload.get("source"),
            identifier=spec_payload.get("identifier"),
        )
        cache_key = (list_id, name)
        target = self._target_cache.get(cache_key)
        if target is None:
            target = self.resolver.resolve(spec, self.observer_cfg)
            self._target_cache[cache_key] = target
        try:
            state = target.state_at(target_time, self._observer_context)
        except TargetResolutionError:
            target = self.resolver.resolve(spec, self.observer_cfg)
            self._target_cache[cache_key] = target
            state = target.state_at(target_time, self._observer_context)
        return spec, target, state

    def list_items_with_state(self, list_id: str) -> list[dict]:
        target_time = self.resolver.ts.now()
        items = self.list_items(list_id)

        def resolve_one(item: dict) -> dict:
            name = item["name"]
            entry = {"name": name, "spec": item["spec"], "state": None, "error": None}
            try:
                _, _, state = self._resolve_item_state(list_id, name, item["spec"], target_time)
                entry["state"] = state.as_dict()
            except Exception as exc:
                entry["error"] = str(exc)
            return entry

        if len(items) <= 1:
            return [resolve_one(item) for item in items]
        # Large lists (e.g. dozens of satellites) resolve/propagate independently
        # of each other, so fan them out rather than doing it one at a time.
        with ThreadPoolExecutor(max_workers=10) as pool:
            return list(pool.map(resolve_one, items))

    def _select_horizon_target(self, list_id: str, target_time):
        for item in self.list_items(list_id):
            name = item["name"]
            try:
                spec, target, state = self._resolve_item_state(list_id, name, item["spec"], target_time)
            except Exception:
                continue
            if state.is_visible:
                return name, spec, target, state
        return None

    def _no_servo_error(self) -> RuntimeError:
        """Explain which of the two reasons there is no pointer to command."""
        if self.disable_servo:
            return RuntimeError("Servo output is disabled (--disable-servo).")
        with self._lock:
            detail = self._servo_error
        if detail:
            return RuntimeError(f"Servo is not connected: {detail}")
        return RuntimeError("Servo is not connected.")

    def set_torque_enabled(self, enabled: bool):
        if self._pointer is None:
            raise self._no_servo_error()
        try:
            with self._pointer_lock:
                self._pointer.set_torque_enabled(bool(enabled))
        except Exception as exc:
            self._drop_pointer(exc)
            raise

    def _persist_config(self):
        """Write calibration changes back to the pointer config, if we can.

        Left to the caller that started the server, so this module never has to
        know where the config lives.
        """
        if self.save_config is None:
            return
        self.save_config(self.pointer_config)

    def calibration(self) -> dict:
        servo = self.pointer_config["servo"]
        return {
            "base_dir": int(servo.get("base_dir", 1)),
            "alt_dir": int(servo.get("alt_dir", 1)),
            "az_offset_deg": float(servo.get("az_offset_deg", 0.0)),
            "alt_offset_deg": float(servo.get("alt_offset_deg", 0.0)),
            "base_reference_ticks": servo.get("base_reference_ticks"),
            "alt_reference_ticks": servo.get("alt_reference_ticks"),
            "base_reference_az_deg": float(servo.get("base_reference_az_deg", 0.0)),
            "alt_reference_alt_deg": float(servo.get("alt_reference_alt_deg", 0.0)),
            "reference_is_assumed": reference_is_assumed(servo),
            "persisted": self.save_config is not None,
        }

    def set_reference_pose(self, az_deg: float, alt_deg: float) -> dict:
        """Map wherever the pointer is aimed right now onto a known az/alt.

        The same operation as `--set-reference`, so the servos have to be
        attached: it is their present encoder ticks that get pinned.
        """
        if self._pointer is None:
            raise self._no_servo_error()
        az_deg = float(az_deg)
        alt_deg = float(alt_deg)
        try:
            with self._pointer_lock:
                base_ticks, alt_ticks = self._pointer.read_present_positions()
                self._pointer.set_reference(
                    base_ticks=base_ticks,
                    alt_ticks=alt_ticks,
                    base_az_deg=az_deg,
                    alt_deg=alt_deg,
                )
        except Exception as exc:
            self._drop_pointer(exc)
            raise

        servo = self.pointer_config["servo"]
        servo["base_reference_ticks"] = int(base_ticks)
        servo["alt_reference_ticks"] = int(alt_ticks)
        servo["base_reference_az_deg"] = az_deg
        servo["alt_reference_alt_deg"] = alt_deg
        self._persist_config()
        return self.calibration()

    def set_rotation_directions(self, base_dir: int, alt_dir: int) -> dict:
        """Flip either axis that drives away from the target instead of towards it."""
        directions = {"base_dir": int(base_dir), "alt_dir": int(alt_dir)}
        for key, value in directions.items():
            if value not in (-1, 1):
                raise RuntimeError(f"{key} must be 1 or -1, not {value}.")
        return self._apply_calibration(directions, lambda pointer: pointer.set_rotation_directions(**directions))

    def set_offsets(self, az_offset_deg: float, alt_offset_deg: float) -> dict:
        offsets = {"az_offset_deg": float(az_offset_deg), "alt_offset_deg": float(alt_offset_deg)}
        return self._apply_calibration(offsets, lambda pointer: pointer.set_offsets(**offsets))

    def _apply_calibration(self, servo_updates: dict, apply_to_pointer) -> dict:
        """Update calibration that is pure config, with or without a servo bus.

        A detached pointer is fine: the config is what the next connection
        attempt builds from, so the change simply takes effect when it attaches.
        """
        self.pointer_config["servo"].update(servo_updates)
        if self._pointer is not None:
            try:
                with self._pointer_lock:
                    apply_to_pointer(self._pointer)
            except Exception as exc:
                self._drop_pointer(exc)
                raise
        self._persist_config()
        return self.calibration()

    def manual_point(self, az_deg: float, alt_deg: float) -> dict:
        if self._pointer is None:
            raise self._no_servo_error()
        with self._lock:
            self._horizon_mode_list = None
            self._horizon_selected_item = None
            self._active_spec = None
            self._active_target = None
        try:
            with self._pointer_lock:
                command = self._pointer.point(float(az_deg), float(alt_deg))
        except Exception as exc:
            self._drop_pointer(exc)
            raise
        with self._lock:
            self._last_command = command
            self._last_state = None
            self._last_error = None
        return command

    def read_servo_status(self) -> dict:
        if self._pointer is None:
            with self._lock:
                return {"available": False, "disabled": self.disable_servo, "error": self._servo_error}
        try:
            with self._pointer_lock:
                status = self._pointer.read_status()
        except Exception as exc:
            self._drop_pointer(exc)
            return {"available": False, "error": str(exc)}
        status["available"] = True
        return status

    def get_spacetrack_status(self) -> dict:
        return self.resolver.get_spacetrack_status()

    def set_spacetrack_credentials(self, identity: str, password: str) -> None:
        self.resolver.set_spacetrack_credentials(identity, password)

    def _run_loop(self):
        while not self._stop_event.wait(self.update_seconds):
            if not self.disable_servo:
                self._try_open_pointer()

            with self._lock:
                horizon_list = self._horizon_mode_list
                active_spec = self._active_spec
                active_target = self._active_target

            target_time = self.resolver.ts.now()

            if horizon_list is not None:
                try:
                    selected = self._select_horizon_target(horizon_list, target_time)
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    continue
                if selected is None:
                    with self._lock:
                        self._horizon_selected_item = None
                        self._active_spec = None
                        self._active_target = None
                        self._last_state = None
                        self._last_error = f"No items in '{horizon_list}' are currently above the horizon."
                    continue
                name, spec, target, state = selected
                command = self._point_at(state)
                with self._lock:
                    self._horizon_selected_item = name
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
                command = self._point_at(state)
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


def web_url(host: str, port: int) -> str:
    """The address to type into a phone to reach this server.

    Resolved on every call rather than cached, so the panel follows the board
    onto a new address if DHCP moves it.
    """
    if host in ("", "0.0.0.0", "::"):
        address = _detect_lan_ip() or "localhost"
    else:
        address = host
    return f"http://{address}:{port}"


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
    display_config: dict | None = None,
    save_config=None,
):
    service = PointerTrackingService(
        resolver=resolver,
        observer_cfg=observer_cfg,
        pointer_factory=pointer_factory,
        pointer_config=pointer_config,
        disable_servo=disable_servo,
        update_seconds=update_seconds,
        preset_store=preset_store,
        save_config=save_config,
    )
    service.start()

    display = None
    display_error = None
    if display_config and display_config.get("enabled"):
        # A missing or miswired panel must not stop the pointer serving.
        try:
            display = DisplayService(
                service.status,
                config=display_config,
                footer_provider=lambda: web_url(host, port),
            )
            display.start()
            print("e-Paper display attached.")
        except Exception as exc:
            display = None
            display_error = str(exc)
            print(f"Could not start the e-Paper display: {exc}", file=sys.stderr)

    def display_status() -> dict:
        """Reported alongside the tracking status, deliberately not inside it.

        DisplayService renders whatever service.status() returns, so folding
        this in there would feed the panel's own state back onto the panel.
        """
        if display is not None:
            return display.status()
        return {
            "enabled": bool(display_config and display_config.get("enabled")),
            "attached": False,
            "failed": display_error is not None,
            "error": display_error,
            "target_name": None,
            "distance_text": None,
            "note": None,
            "seconds_since_refresh": None,
            "update_pending": False,
            "min_refresh_seconds": None,
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, payload: dict, *, status: int = HTTPStatus.OK):
            data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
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
                # The UI ships inside the server process, so a phone holding a
                # cached copy is looking at whatever build was running when it
                # last loaded — with nothing in the page to tell it apart.
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                payload = service.status()
                payload["display"] = display_status()
                self._send_json(payload)
                return

            if parsed.path == "/api/search":
                params = parse_qs(parsed.query)
                query = params.get("q", [""])[0]
                kind = params.get("kind", ["auto"])[0]
                self._send_json({"matches": service.search(query, kind)})
                return

            if parsed.path.startswith("/api/lists/"):
                segments = parsed.path[len("/api/lists/"):].strip("/").split("/")
                if len(segments) == 1 and segments[0]:
                    self._send_json({"items": service.list_items(unquote(segments[0]))})
                    return
                if len(segments) == 2 and segments[1] == "status":
                    self._send_json({"items": service.list_items_with_state(unquote(segments[0]))})
                    return

            if parsed.path == "/api/servo/status":
                try:
                    self._send_json(service.read_servo_status())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/calibration":
                self._send_json(service.calibration())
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

                if parsed.path.startswith("/api/lists/"):
                    segments = parsed.path[len("/api/lists/"):].strip("/").split("/")
                    if len(segments) == 1 and segments[0]:
                        payload = self._read_json()
                        service.save_current_item(unquote(segments[0]), payload["name"])
                        self._send_json({"ok": True})
                        return
                    if len(segments) == 2 and segments[1] == "reorder":
                        payload = self._read_json()
                        service.reorder_items(unquote(segments[0]), payload["names"])
                        self._send_json({"ok": True})
                        return
                    if len(segments) == 2 and segments[1] == "reset":
                        service.reset_list(unquote(segments[0]))
                        self._send_json({"ok": True})
                        return
                    if len(segments) == 3 and segments[2] == "activate":
                        service.activate_item(unquote(segments[0]), unquote(segments[1]))
                        self._send_json({"ok": True})
                        return

                if parsed.path == "/api/horizon-mode":
                    payload = self._read_json()
                    service.set_horizon_mode(payload.get("list"))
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

                if parsed.path == "/api/calibration/reference":
                    payload = self._read_json()
                    self._send_json(service.set_reference_pose(payload["az_deg"], payload["alt_deg"]))
                    return

                if parsed.path == "/api/calibration/directions":
                    payload = self._read_json()
                    self._send_json(service.set_rotation_directions(payload["base_dir"], payload["alt_dir"]))
                    return

                if parsed.path == "/api/calibration/offsets":
                    payload = self._read_json()
                    self._send_json(service.set_offsets(payload["az_offset_deg"], payload["alt_offset_deg"]))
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
            if parsed.path.startswith("/api/lists/"):
                segments = parsed.path[len("/api/lists/"):].strip("/").split("/")
                if len(segments) == 2:
                    try:
                        service.delete_item(unquote(segments[0]), unquote(segments[1]))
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
        if display is not None:
            display.close()
        service.close()

"use strict";

const $ = id => document.getElementById(id);
const stages = ["separate", "prepare", "align", "evidence", "events", "curves", "keys", "vmd"];
const initialToken = /^#[\w-]{43}$/.test(location.hash) ? location.hash.slice(1) : "";
const token = initialToken || sessionStorage.getItem("LyricVMD") || "";
if (initialToken) {
  sessionStorage.setItem("LyricVMD", token);
  history.replaceState(null, "", "/");
}

let words = {};
let config;
let audioFile;
let lyricFile;
let pmxCheck;
let modelRows = [];
let page = "generate";
let activeJob;
let lastJob;
let exportJob;
let preview;
let importing;
let online = false;
let uploadCount = 0;
let alignedPreset;
let searching = false;
let searchResults = [];
let searchStatus = "";
let searchError = false;
let searchRetryAt = 0;
const edits = new Map();
const modelJobs = new Map();
const t = key => words[key] || key;

function element(tag, text, classes) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (classes) node.className = classes;
  return node;
}

async function api(path, data, options = {}) {
  const headers = { "X-LyricVMD-Token": token };
  if (data !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: data !== undefined || options.body ? "POST" : "GET",
    headers,
    body: data !== undefined ? JSON.stringify(data) : options.body
  });
  const value = await response.json();
  if (!response.ok) {
    throw Object.assign(new Error(value.error || response.statusText), {
      code: value.code, retryAfter: value.retry_after
    });
  }
  return value;
}

function note(text, error = false) {
  const node = $("notification");
  node.textContent = text;
  node.hidden = !text;
  node.classList.toggle("error", error);
}

function report(error) {
  note(t("pickError") + " · " + error.message, true);
}

function sessionStatus(isReady) {
  online = isReady;
  $("connection").textContent = t(online ? "online" : "offline");
  $("connection").parentElement.classList.toggle("ready", online);
}

async function language(locale, store = false) {
  words = await api("/api/i18n/" + locale);
  document.documentElement.lang = locale;
  $("locale").value = locale;
  document.querySelectorAll("[data-t]").forEach(node => {
    if (!node.dataset.custom) node.textContent = t(node.dataset.t);
  });
  document.querySelectorAll("[data-placeholder]").forEach(node => { node.placeholder = t(node.dataset.placeholder); });
  document.querySelectorAll("[data-aria]").forEach(node => { node.setAttribute("aria-label", t(node.dataset.aria)); });
  sessionStatus(online);
  renderProgress(lastJob);
  renderSearch();
  renderModels();
  renderPmx();
  if (preview) { renderEvents(); renderMetrics(); plot(); }
  if (store) config = await api("/api/config", { language: locale });
}

function show(target) {
  page = target;
  document.querySelectorAll(".page").forEach(section => { section.hidden = section.id !== target; });
  document.querySelectorAll("[data-page]").forEach(button => {
    if (button.dataset.page === target) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  if (target === "models") refreshModels().catch(report);
  if (target === "preview") requestAnimationFrame(plot);
  window.scrollTo({ top: 0 });
}

function caption(id, value) {
  const node = $(id);
  node.dataset.custom = value ? "1" : "";
  node.textContent = value || t(node.dataset.t);
  node.title = value || "";
}

function button(label, action, kind = "") {
  const node = element("button", t(label), kind);
  node.type = "button";
  node.addEventListener("click", () => Promise.resolve().then(action).catch(report));
  return node;
}

function handleDrop(target, handler) {
  target.addEventListener("dragover", event => {
    event.preventDefault();
    target.classList.add("active");
  });
  target.addEventListener("dragleave", () => target.classList.remove("active"));
  target.addEventListener("drop", event => {
    if (!event.dataTransfer.files.length) return;
    event.preventDefault();
    target.classList.remove("active");
    handler(event.dataTransfer.files[0]).catch(report);
  });
}

function fileControl(id, drop, handler) {
  const control = $(id);
  $(drop).addEventListener("keydown", event => {
    if (["Enter", " "].includes(event.key) && event.target !== control) {
      event.preventDefault();
      control.click();
    }
  });
  control.addEventListener("change", () => {
    const file = control.files[0];
    if (file) handler(file).catch(report);
    control.value = "";
  });
  handleDrop($(drop), handler);
}

async function upload(file) {
  uploadCount += 1;
  updateActions();
  note(t("uploading") + " · " + file.name);
  try {
    const data = await api("/api/upload?name=" + encodeURIComponent(file.name), undefined, { body: file });
    note("");
    return data;
  } finally {
    uploadCount -= 1;
    updateActions();
  }
}

async function receiveAudio(file) {
  if (!/\.(wav|mp3|flac|m4a|mp4)$/i.test(file.name)) throw new Error(t("fileType"));
  audioFile = await upload(file);
  caption("audio-name", audioFile.name);
}

async function receiveLyrics(file) {
  if (!/\.(txt|lrc|yrc|json)$/i.test(file.name)) throw new Error(t("fileType"));
  const fileInfo = await upload(file);
  setLyrics(await file.text(), fileInfo);
}

function setLyrics(text, file = null, draft = false) {
  $("lyrics-text").value = text;
  lyricFile = file;
  caption("lyrics-name", file?.name || "");
  $("draft-review").hidden = !draft;
  $("draft-confirm").checked = false;
  $("energy-only").checked = false;
  updateLyricsMode();
}

function searchDuration(seconds) {
  if (seconds === null) return "";
  const value = Math.round(seconds);
  return Math.floor(value / 60) + ":" + String(value % 60).padStart(2, "0");
}

function renderSearch() {
  $("search-submit").disabled = searching || Date.now() < searchRetryAt;
  const status = $("search-status");
  status.textContent = searchStatus ? t(searchStatus) : "";
  status.hidden = !searchStatus;
  status.classList.toggle("error", searchError);
  const list = $("search-results");
  list.hidden = !searchResults.length;
  list.replaceChildren(...searchResults.map(result => {
    const choice = element("button", undefined, "lyric-result");
    choice.type = "button";
    const metadata = [result.artist || t("unknownArtist"), searchDuration(result.duration)].filter(Boolean).join(" · ");
    choice.append(element("strong", result.title),
      element("small", t(result.synced ? "syncedLyrics" : "plainLyrics"), result.synced ? "synced" : ""),
      element("small", metadata));
    choice.addEventListener("click", () => {
      setLyrics(result.lyrics);
      searchResults = [];
      searchStatus = "lyricsInserted";
      renderSearch();
      $("lyrics-text").focus();
    });
    return choice;
  }));
}

async function searchLyrics(event) {
  event.preventDefault();
  if (searching || Date.now() < searchRetryAt) return;
  const query = new URLSearchParams({ title: $("search-title").value.trim(), artist: $("search-artist").value.trim() });
  if (!query.get("title")) {
    searchStatus = "lyricsQuery";
    searchError = true;
    renderSearch();
    return;
  }
  searching = true;
  searchError = false;
  searchStatus = "searchingLyrics";
  searchResults = [];
  renderSearch();
  try {
    const value = await api("/api/lyrics/search?" + query);
    searchResults = value.results;
    searchStatus = searchResults.length ? "" : "lyricsNotFound";
  } catch (error) {
    searchStatus = error.code || "lyricsOffline";
    searchError = true;
    if (error.retryAfter > 0) {
      searchRetryAt = Date.now() + error.retryAfter * 1000;
      setTimeout(renderSearch, Math.min(error.retryAfter * 1000 + 50, 2147483647));
    }
  } finally {
    searching = false;
    renderSearch();
  }
}

function draftText(lines) {
  return lines.map(row => {
    const ms = Math.max(0, Math.round(row.start_sec * 1000));
    const minutes = String(Math.floor(ms / 60000)).padStart(2, "0");
    const seconds = String(Math.floor(ms / 1000) % 60).padStart(2, "0");
    return "[" + minutes + ":" + seconds + "." + String(ms % 1000).padStart(3, "0") + "] " + row.text.trim();
  }).join("\n");
}

function updateLyricsMode() {
  const energy = $("energy-only").checked;
  const preset = $("preset");
  if (energy && alignedPreset === undefined) {
    alignedPreset = preset.value;
    preset.value = "simplified";
  } else if (!energy && alignedPreset !== undefined) {
    preset.value = alignedPreset;
    alignedPreset = undefined;
  }
  for (const key of ["backend", "preset", "diphthongs"]) $(key).disabled = energy;
  $("color").disabled = energy || preset.value === "detailed";
  $("deadband").disabled = preset.value === "detailed";
}

function renderPmx() {
  if (!pmxCheck) return;
  const display = $("pmx-result");
  display.hidden = false;
  const glyphs = element("div", undefined, "mouths");
  for (const [name, ready] of Object.entries(pmxCheck.mouths)) {
    const span = element("span", name + (ready ? " ✓" : " ×"), ready ? "available" : "");
    span.title = t(ready ? "ready" : "missing");
    glyphs.append(span);
  }
  const found = [..."あいうえお"].every(name => pmxCheck.mouths[name]);
  display.replaceChildren(element("p", pmxCheck.name), glyphs,
    element("p", t(found ? "pmxOK" : "pmxMissing") + " " + t("pmxN")));
}

async function receivePmx(file) {
  if (!/\.pmx$/i.test(file.name)) throw new Error(t("fileType"));
  const incoming = await upload(file);
  pmxCheck = await api("/api/pmx", { upload: incoming.id });
  caption("pmx-name", incoming.name);
  renderPmx();
}

function updateActions() {
  const busy = Boolean(activeJob);
  $("run").disabled = busy || uploadCount > 0;
  $("draft").disabled = busy || uploadCount > 0;
  $("cancel").disabled = !busy;
  $("apply").disabled = busy || edits.size === 0;
}

function renderProgress(job) {
  const current = job ? stages.indexOf(job.stage) : -1;
  $("stages").replaceChildren(...stages.map((stage, index) => {
    if (job?.kind === "energy" && ["prepare", "align", "evidence"].includes(stage)) {
      const label = element("li", t(stage), "skipped");
      label.title = t("skipped");
      return label;
    }
    const completed = (job?.state === "done" && job.kind !== "draft") || index < current;
    return element("li", t(stage), completed ? "complete" : index === current ? "current" : "");
  }));
  $("job-status").textContent = t(job?.state === "done" && job.kind === "draft" ? "draftReady" : job?.state || "idle");
  const log = $("log");
  const content = job?.log.join("\n") || "";
  if (log.textContent !== content) {
    log.textContent = content;
    log.scrollTop = log.scrollHeight;
  }
  updateActions();
}

async function generate(draft = false) {
  if (!audioFile) throw new Error(t("chooseAudio"));
  if ($("stem").checked && !/\.wav$/i.test(audioFile.name)) throw new Error(t("chooseWav"));
  const lyrics = $("lyrics-text").value;
  const energy = !draft && $("energy-only").checked;
  if (draft) {
    const installed = (await api("/api/models")).find(model => model.id === "whisper");
    if (!installed?.ready) {
      show("models");
      note(t("draftMissing"));
      return;
    }
  }
  if (!draft && !energy && !$("draft-review").hidden) {
    if (!$("draft-confirm").checked) throw new Error(t("checkDraft"));
  }
  if (!draft && !energy && !lyricFile && !lyrics.trim()) throw new Error(t("needLyrics"));
  const data = {
    audio: audioFile.id, lyric_file: lyricFile?.id, lyrics, draft, no_lyrics: energy, stem: $("stem").checked,
    language: $("song-language").value, backend: $("backend").value, preset: $("preset").value,
    device: $("device").value, strength: $("strength").value,
    color_strength: Number($("color").value), opening_deadband: Number($("deadband").value),
    diphthongs: $("diphthongs").checked
  };
  if (!draft && $("custom-range").checked) {
    if (!$("last-frame").reportValidity() || !$("first-frame").reportValidity() || !$("last-frame").value) {
      $("last-frame").focus();
      return;
    }
    data.range = [Number($("first-frame").value), Number($("last-frame").value)];
  }
  await follow(await api("/api/jobs", data));
}

async function follow(job) {
  activeJob = job.id;
  note("");
  try {
    for (;;) {
      lastJob = job;
      renderProgress(job);
      if (job.state !== "running") break;
      await new Promise(resolve => setTimeout(resolve, 380));
      job = await api("/api/jobs/" + job.id);
    }
    if (job.state === "failed") throw new Error(job.error);
    if (job.state === "done" && job.kind === "draft") {
      const text = draftText(job.result.draft.lines);
      if (text) {
        setLyrics(text, null, true);
        $("lyrics-text").focus();
      } else {
        note(t("draftEmpty"));
      }
    }
    if (job.state === "done" && job.kind !== "draft") await openPreview(job);
  } finally {
    activeJob = null;
    renderProgress(lastJob);
  }
}

async function openPreview(job) {
  preview = await api("/api/jobs/" + job.id + "/preview");
  exportJob = job;
  edits.clear();
  $("preview-empty").hidden = true;
  $("preview-content").hidden = false;
  $("open-output").disabled = false;
  $("save-vmd").disabled = false;
  caption("preview-name", job.result.output.split(/[\\/]/).at(-1));
  const player = $("player");
  const cursor = job.kind === "edit" ? player.currentTime : 0;
  player.src = "/api/jobs/" + job.id + "/audio";
  player.addEventListener("loadedmetadata", () => { player.currentTime = cursor; }, { once: true });
  if (job.kind !== "edit") { $("zoom").value = 1; $("pan").value = 0; }
  updatePan();
  renderEvents();
  renderMetrics();
  show("preview");
}

function renderMetrics() {
  const qa = preview.qa;
  const pct = new Intl.NumberFormat(document.documentElement.lang, { style: "percent", maximumFractionDigits: 1 });
  const energy = qa.energy ? qa.energy.correlation.toFixed(2) + " / " + qa.energy.lag_frames + " " + t("frames") : "—";
  $("metrics").replaceChildren(...[
    ["metricKeys", qa.keys], ["metricHold", pct.format(qa.hold)], ["metricEnergy", energy],
    ["metricFalse", qa.false_open], ["metricReview", qa.review]
  ].map(([label, value]) => {
    const card = element("div", undefined, "card metric");
    card.append(element("span", t(label)), element("strong", value));
    return card;
  }));
}

function renderEvents() {
  const body = $("events");
  const fragment = document.createDocumentFragment();
  let shown = 0;
  for (const event of preview.events) {
    if ($("review-only").checked && !event.review) continue;
    shown += 1;
    const values = { ...event, ...edits.get(event.id) };
    const row = element("tr", undefined, event.review ? "review" : "");
    const word = element("button", event.text || event.id, "text-button");
    word.type = "button";
    word.addEventListener("click", () => seek(values.start_sec));
    const start = timeInput(values.start_sec, "from");
    const end = timeInput(values.end_sec, "to");
    const vowel = element("select");
    vowel.setAttribute("aria-label", t("vowel"));
    for (const [i, char] of [..."aiueo"].entries()) {
      const option = element("option", "あいうえお"[i]);
      option.value = char;
      vowel.append(option);
    }
    vowel.value = values.color_family;
    const disabled = element("input");
    disabled.type = "checkbox";
    disabled.checked = values.disabled;
    disabled.setAttribute("aria-label", t("disabled"));
    const update = (key, value) => {
      const patch = { ...edits.get(event.id), id: event.id, [key]: value };
      if (value === event[key]) delete patch[key];
      if (Object.keys(patch).length > 1) edits.set(event.id, patch);
      else edits.delete(event.id);
      updateActions();
    };
    start.addEventListener("change", () => {
      if (start.value !== "") { values.start_sec = Number(start.value); update("start_sec", values.start_sec); }
    });
    end.addEventListener("change", () => { if (end.value !== "") update("end_sec", Number(end.value)); });
    vowel.addEventListener("change", () => update("color_family", vowel.value));
    disabled.addEventListener("change", () => update("disabled", disabled.checked));
    const score = element("span", Number.isFinite(event.confidence) ? Math.round(event.confidence * 100) + "%" : "—");
    if (event.review) score.title = t("review");
    for (const item of [word, start, end, vowel, score, disabled]) {
      const cell = element("td");
      cell.append(item);
      row.append(cell);
    }
    fragment.append(row);
  }
  if (!shown) {
    const row = element("tr");
    const cell = element("td", t(exportJob.kind === "energy" ? "energyNoEvents" : "noEvents"));
    cell.colSpan = 6;
    row.append(cell);
    fragment.append(row);
  }
  body.replaceChildren(fragment);
  $("unresolved").hidden = !preview.unresolved.length;
  $("unresolved-text").textContent = preview.unresolved.map(row => row.text).join(" · ");
}

function timeInput(value, label) {
  const input = element("input");
  input.type = "number";
  input.min = "0";
  input.step = ".001";
  input.value = value.toFixed(3);
  input.setAttribute("aria-label", t(label));
  return input;
}

function windowLength() { return preview.duration / Number($("zoom").value); }

function updatePan() {
  $("pan").max = Math.max(0, preview.duration - windowLength());
  $("pan").disabled = Number($("zoom").value) === 1;
}

function seek(time) {
  const player = $("player");
  player.currentTime = time;
  const start = Number($("pan").value);
  if (time < start || time > start + windowLength()) $("pan").value = Math.max(0, time - windowLength() / 2);
  plot();
}

function plot() {
  if (!preview || page !== "preview") return;
  const canvas = $("plot");
  const bounds = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  const w = bounds.width;
  const h = bounds.height;
  if (!w || !h) return;
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const from = Number($("pan").value);
  const span = windowLength();
  const x = time => (time - from) / span * w;
  const draw = (color, lineWidth, action) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    action();
    ctx.stroke();
  };
  ctx.font = "11px Consolas";
  ctx.fillStyle = "#b6bac7";
  for (let i = 0; i <= 8; i += 1) {
    const position = w * i / 8;
    draw("#343844", 1, () => { ctx.moveTo(position, 20); ctx.lineTo(position, h); });
    if (i < 8) ctx.fillText((from + span * i / 8).toFixed(2) + "s", position + 3, 14);
  }
  const wave = preview.peaks;
  const stride = preview.duration / wave.length;
  draw("#7b8295", 1, () => {
    for (let i = Math.floor(from / stride); i < wave.length && i * stride <= from + span; i += 1) {
      const center = 49;
      const half = Math.min(23, wave[i] * 38);
      ctx.moveTo(x(i * stride), center - half);
      ctx.lineTo(x(i * stride), center + half);
    }
  });
  const first = Math.max(0, Math.floor(from * preview.fps));
  const last = Math.min(preview.opening.length - 1, Math.ceil((from + span) * preview.fps));
  const drawTrack = (color, width, value) => {
    draw(color, width, () => {
      for (let frame = first; frame <= last; frame += 1) {
        const px = x(frame / preview.fps);
        const py = h - 6 - value(frame) * (h - 90);
        if (frame === first) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    });
  };
  ["#ffac84", "#91d5ff", "#92dcc2", "#cbadfa", "#ffe18c"].forEach((color, index) => {
    drawTrack(color, 1, frame => preview.weights[frame][index]);
  });
  drawTrack("#f5eee0", 2, frame => preview.opening[frame]);
  const cursor = x($("player").currentTime);
  draw("#8de4ca", 1, () => { ctx.moveTo(cursor, 18); ctx.lineTo(cursor, h); });
}

async function refreshModels() {
  modelRows = await api("/api/models");
  renderModels();
}

function renderModels() {
  const list = $("model-list");
  const cards = modelRows.map(model => {
    const card = element("section", undefined, "card");
    const title = element("div", undefined, "between");
    const job = modelJobs.get(model.id);
    const status = job ? t("downloading") : t(model.ready ? "ready" : "missing");
    title.append(element("h2", model.name), element("span", status, "model-state" + (model.ready && !job ? " installed" : "")));
    const credit = element("small");
    const link = element("a", model.license);
    link.href = model.reference;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    credit.append(link);
    card.append(title, credit);
    if (model.id === "whisper") card.append(element("p", t("whisperOptional"), "muted"));
    if (model.path) card.append(element("code", model.path));
    const actions = element("div", undefined, "toolbar");
    if (job) {
      const gauge = element("progress");
      if (job.progress?.size) {
        gauge.max = job.progress.files;
        gauge.value = job.progress.file - 1 + job.progress.done / job.progress.size;
      }
      gauge.setAttribute("aria-label", status);
      card.append(gauge);
      if (job.progress) {
        const mib = (job.progress.done / 1048576).toFixed(1);
        card.append(element("small", job.progress.file + "/" + job.progress.files + " · " + mib + " MiB"));
      }
      actions.append(button("cancel", () => api("/api/jobs/" + job.id + "/cancel", {})));
    } else {
      actions.append(button("download", () => download(model), model.ready ? "" : "primary"),
        button("import", () => modelImport(model)));
    }
    card.append(actions);
    return card;
  });
  list.replaceChildren(...cards);
}

async function download(model) {
  let job = await api("/api/models/" + model.id + "/download", { mirror: $("mirror").value });
  try {
    while (job.state === "running") {
      modelJobs.set(model.id, job);
      renderModels();
      await new Promise(resolve => setTimeout(resolve, 700));
      job = await api("/api/jobs/" + job.id);
    }
    if (job.state === "failed") throw new Error(job.error);
  } finally {
    modelJobs.delete(model.id);
    await refreshModels();
  }
}

function modelImport(model) {
  importing = model;
  $("import-title").textContent = t("import") + " · " + model.name;
  $("import-path").value = model.path || "";
  $("import-file").hidden = model.directory;
  $("import-dialog").showModal();
}

async function choose(kind, field) {
  const node = $(field);
  const data = await api("/api/dialog", { kind, initial: node.value });
  if (data.path) node.value = data.path;
}

$("locale").addEventListener("change", event => language(event.target.value, true).catch(report));
document.querySelectorAll("[data-page]").forEach(node => { node.addEventListener("click", () => show(node.dataset.page)); });
document.querySelector(".brand").addEventListener("click", event => { event.preventDefault(); show("generate"); });
fileControl("audio-input", "audio-drop", receiveAudio);
fileControl("lyrics-input", "lyrics-drop", receiveLyrics);
fileControl("pmx-input", "pmx-drop", receivePmx);
handleDrop($("lyrics-text"), receiveLyrics);
$("lyric-search").addEventListener("submit", searchLyrics);
$("lyrics-text").addEventListener("input", () => { lyricFile = null; caption("lyrics-name", ""); });
for (const key of ["color", "deadband"]) {
  $(key).addEventListener("input", () => { $(key + "-value").value = Number($(key).value).toFixed(2); });
}
$("preset").addEventListener("change", updateLyricsMode);
$("energy-only").addEventListener("change", updateLyricsMode);
$("custom-range").addEventListener("change", () => { $("range-fields").hidden = !$("custom-range").checked; });
$("run").addEventListener("click", () => generate().catch(report));
$("draft").addEventListener("click", () => generate(true).catch(report));
$("cancel").addEventListener("click", () => api("/api/jobs/" + activeJob + "/cancel", {}).catch(report));
$("apply").addEventListener("click", async () => {
  try {
    await follow(await api("/api/jobs/" + exportJob.id + "/edit", { events: [...edits.values()] }));
  } catch (error) { report(error); }
});
$("review-only").addEventListener("change", renderEvents);
$("open-output").addEventListener("click", () => api("/api/jobs/" + exportJob.id + "/open", {}).catch(report));
$("save-vmd").addEventListener("click", async () => {
  try {
    const data = await api("/api/jobs/" + exportJob.id + "/save", {});
    if (data.path) note(t("saved") + " · " + data.path);
  } catch (error) { report(error); }
});
$("zoom").addEventListener("input", () => { updatePan(); seek($("player").currentTime); });
$("pan").addEventListener("input", plot);
$("plot").addEventListener("click", event => {
  const rect = $("plot").getBoundingClientRect();
  seek(Number($("pan").value) + (event.clientX - rect.left) / rect.width * windowLength());
});
$("plot").addEventListener("keydown", event => {
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    seek(Math.max(0, Math.min(preview.duration, $("player").currentTime + (event.key === "ArrowLeft" ? -1 : 1))));
  }
});
$("player").addEventListener("timeupdate", () => {
  const cursor = $("player").currentTime;
  if (!$("player").paused && cursor > Number($("pan").value) + windowLength()) $("pan").value = cursor;
  plot();
});
new ResizeObserver(plot).observe($("plot"));

$("settings-open").addEventListener("click", () => {
  if (!config) return;
  $("output-dir").value = config.output_dir;
  $("work-dir").value = config.work_dir;
  $("cuda-python").value = config.cuda_python;
  $("settings").showModal();
});
$("settings-close").addEventListener("click", () => $("settings").close());
document.querySelectorAll("[data-browse]").forEach(node => {
  node.addEventListener("click", () => choose(node.dataset.browse === "cuda-python" ? "file" : "folder", node.dataset.browse).catch(report));
});
$("settings-form").addEventListener("submit", async event => {
  event.preventDefault();
  try {
    config = await api("/api/config", { output_dir: $("output-dir").value, work_dir: $("work-dir").value,
      cuda_python: $("cuda-python").value });
    $("settings").close();
    note(t("saved"));
  } catch (error) { $("settings").close(); report(error); }
});
$("import-close").addEventListener("click", () => $("import-dialog").close());
$("import-folder").addEventListener("click", () => choose("folder", "import-path").catch(report));
$("import-file").addEventListener("click", () => choose("file", "import-path").catch(report));
$("import-form").addEventListener("submit", async event => {
  event.preventDefault();
  try {
    await api("/api/models/" + importing.id + "/import", { path: $("import-path").value });
    $("import-dialog").close();
    await refreshModels();
  } catch (error) { $("import-dialog").close(); report(error); }
});

async function start() {
  await api("/api/session", {});
  await api("/api/health");
  config = await api("/api/config");
  online = true;
  await language(config.language || "zh");
  const ping = () => api("/api/heartbeat", {}).then(() => sessionStatus(true)).catch(() => sessionStatus(false));
  ping();
  setInterval(ping, 2200);
}
start().catch(error => {
  $("connection").textContent = "Disconnected";
  note(error.message, true);
});

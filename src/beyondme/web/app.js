// BeyondMe web app. No framework, no build step, nothing loaded from the internet.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { conversation: null, busy: false };

// ---- talking to the local server -------------------------------------------------

async function api(path, options = {}) {
  const response = await fetch(path, { credentials: "same-origin", ...options });
  if (response.status === 401) { showPairing(); throw new Error("not paired"); }
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (_) { /* not JSON */ }
    throw new Error(detail);
  }
  return response.headers.get("content-type")?.includes("json") ? response.json() : response;
}

const jsonBody = (data) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

// 245000 stays 245000, 11.4 becomes 11.40.
const money = (value) => (Number.isInteger(value) ? String(value) : Number(value).toFixed(2));

// Grow the message box with its text; the border is added so no scrollbar appears.
function fitInput() {
  const box = $("input");
  box.style.height = "auto";
  box.style.height = box.scrollHeight + box.offsetHeight - box.clientHeight + "px";
}

// ---- safe rendering ----------------------------------------------------------------

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Small Markdown subset on already-escaped text: bold, code, bullet lists, citations.
function render(text) {
  const lines = escapeHtml(text).split("\n");
  let html = "", inList = false;
  for (const raw of lines) {
    const item = raw.match(/^\s*[-*•]\s+(.*)$/);
    if (item && !inList) { html += "<ul>"; inList = true; }
    if (!item && inList) { html += "</ul>"; inList = false; }
    const line = (item ? item[1] : raw)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[#\s*(\d+(?:\s*,\s*#?\s*\d+)*)\s*\]/g, (_, ids) =>
        ids.split(",").map((id) => id.replace(/\D/g, ""))
          .map((id) => `<button class="cite" data-doc="${id}">#${id}</button>`).join(" "))
      .replace(/\[chat\s+(\d+)\]/gi, '<button class="cite" data-chat="$1">chat $1</button>');
    html += item ? `<li>${line}</li>` : (line.trim() ? `<p>${line}</p>` : "");
  }
  return html + (inList ? "</ul>" : "");
}

// ---- messages -------------------------------------------------------------------------

function addMessage(role, text = "") {
  $("messages").querySelector(".empty")?.remove();
  const box = document.createElement("div");
  box.className = `msg ${role}`;
  box.dir = "auto";
  const tools = document.createElement("div"); tools.className = "tools";
  const body = document.createElement("div"); body.className = "body";
  box.append(tools, body);
  body.innerHTML = role === "user" ? `<p>${escapeHtml(text)}</p>` : render(text);
  $("messages").append(box);
  box.scrollIntoView({ block: "end" });
  return { box, tools, body };
}

function addFooter(box, className, html) {
  const el = document.createElement("div");
  el.className = className;
  el.innerHTML = html;
  box.append(el);
}

async function send(text) {
  if (state.busy || !text.trim()) return;
  state.busy = true; $("send").disabled = true;
  addMessage("user", text);
  const answer = addMessage("assistant");
  answer.body.classList.add("cursor");
  let content = "";
  try {
    const response = await api("/api/chat", jsonBody({
      message: text, conversation_id: state.conversation,
      documents: $("opt-docs").checked, super: $("opt-super").checked, think: $("opt-think").checked,
    }));
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const line = buffer.slice(0, cut); buffer = buffer.slice(cut + 2);
        if (!line.startsWith("data: ")) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === "start") state.conversation = event.conversation_id;
        else if (event.type === "tool") {
          const chip = document.createElement("span"); chip.className = "chip"; chip.textContent = event.summary;
          answer.tools.append(chip);
        } else if (event.type === "thinking" && !content) answer.body.innerHTML = '<p class="muted">thinking...</p>';
        else if (event.type === "token") { content += event.text; answer.body.innerHTML = render(content); }
        else if (event.type === "error") addFooter(answer.box, "note", escapeHtml(event.message));
        else if (event.type === "done") {
          const sources = [...event.documents.map((d) => `<button class="cite" data-doc="${d.id}">#${d.id}</button> ${escapeHtml(d.title)}`),
            ...event.chats.map((c) => `<button class="cite" data-chat="${c.id}">chat ${c.id}</button>${c.exists ? "" : " (deleted)"}`)];
          if (sources.length) addFooter(answer.box, "sources", "Sources: " + sources.join(" &middot; "));
          if (event.unsaved_claim) addFooter(answer.box, "note", "Nothing was saved to memory in this answer.");
          if (event.retrieval_error) addFooter(answer.box, "note", "Document search unavailable: " + escapeHtml(event.retrieval_error));
        }
        answer.box.scrollIntoView({ block: "end" });
      }
    }
  } catch (error) {
    if (error.message !== "not paired") addFooter(answer.box, "note", escapeHtml(error.message));
  } finally {
    answer.body.classList.remove("cursor");
    state.busy = false; $("send").disabled = false;
    loadChats(); loadMemories();
  }
}

// ---- side panels ------------------------------------------------------------------------

function listItem(text, onOpen, actions = []) {
  const li = document.createElement("li");
  const label = document.createElement("span");
  label.className = "grow"; label.dir = "auto"; label.textContent = text;
  if (onOpen) label.addEventListener("click", onOpen);
  li.append(label);
  for (const [name, handler] of actions) {
    const button = document.createElement("button");
    button.textContent = name; button.addEventListener("click", handler);
    li.append(button);
  }
  return li;
}

async function loadChats() {
  const list = $("chat-list"); list.replaceChildren();
  for (const chat of await api("/api/conversations")) {
    const li = listItem(chat.title || "(empty)", () => openChat(chat.id), [
      [chat.hidden_from_super ? "show" : "hide", async () => {
        await api(`/api/conversations/${chat.id}/super?include=${chat.hidden_from_super}`, { method: "POST" });
        loadChats();
      }],
      ["delete", async () => {
        const keep = confirm("Delete this chat.\n\nOK = the super session may keep what was said\nCancel = forget it everywhere");
        await api(`/api/conversations/${chat.id}?keep_knowledge=${keep}`, { method: "DELETE" });
        if (state.conversation === chat.id) newChat();
        loadChats();
      }],
    ]);
    li.title = chat.hidden_from_super ? "hidden from the super session" : "";
    if (chat.id === state.conversation) li.classList.add("active");
    list.append(li);
  }
}

async function openChat(id) {
  state.conversation = id;
  $("messages").replaceChildren();
  for (const message of await api(`/api/conversations/${id}`)) {
    const shown = addMessage(message.role, message.content);
    if (message.role === "assistant" && message.sources.length) {
      addFooter(shown.box, "sources", "Sources: " + message.sources
        .map((doc) => `<button class="cite" data-doc="${Number(doc)}">#${Number(doc)}</button>`).join(" "));
    }
  }
  closeDrawer(); loadChats();
}

function newChat() {
  state.conversation = null;
  $("messages").replaceChildren();
  closeDrawer(); loadChats(); $("input").focus();
}

async function loadDocuments() {
  const list = $("doc-list"); list.replaceChildren();
  for (const doc of await api("/api/documents")) {
    const extra = [doc.date, doc.total != null ? `${money(doc.total)} ${doc.currency || ""}` : "", doc.expiry ? `until ${doc.expiry}` : ""]
      .filter(Boolean).join(" · ");
    list.append(listItem(`[${doc.type}] ${doc.title}${extra ? " · " + extra : ""}`, () => showDocument(doc.id), [
      ["delete", async () => { if (confirm(`Delete "${doc.title}" and its stored copy?`)) { await api(`/api/documents/${doc.id}`, { method: "DELETE" }); loadDocuments(); } }],
    ]));
  }
}

async function showDocument(id) {
  const doc = await api(`/api/documents/${id}`);
  $("doc-title").textContent = `#${doc.id} ${doc.title}`;
  $("doc-meta").textContent = [doc.type, doc.date, doc.issuer, doc.holder, doc.total != null ? `${money(doc.total)} ${doc.currency || ""}` : "",
    doc.expiry ? `until ${doc.expiry}` : ""].filter(Boolean).join(" · ");
  $("doc-open").href = `/api/documents/${id}/file`;
  $("doc-text").textContent = doc.text;
  $("doc-dialog").showModal();
}

async function upload(files) {
  if (!files.length) return;
  const form = new FormData();
  for (const file of files) form.append("files", file);
  $("upload-status").textContent = `Reading ${files.length} file(s)... this takes about 15 seconds each.`;
  try {
    const results = await api("/api/documents", { method: "POST", body: form });
    $("upload-status").textContent = results.map((r) =>
      r.status === "added" ? `added: ${r.document.title}${r.message ? " (" + r.message + ")" : ""}` : `${r.status}: ${r.name} ${r.message}`).join(" · ");
  } catch (error) { $("upload-status").textContent = error.message; }
  loadDocuments(); loadStatus();
}

async function loadMemories() {
  const list = $("memory-list"); list.replaceChildren();
  for (const memory of await api("/api/memories")) {
    list.append(listItem(memory.text, null, [["forget", async () => { await api(`/api/memories/${memory.id}`, { method: "DELETE" }); loadMemories(); }]]));
  }
}

async function loadStatus() {
  const s = await api("/api/status");
  $("status").textContent = `${s.documents} documents · ${s.memories} memories`;
  // The microphone needs a secure page (localhost or HTTPS) and a speech model on the server.
  $("mic").hidden = !(s.voice && window.isSecureContext && navigator.mediaDevices?.getUserMedia);
}

// ---- voice input: record here, recognise on the local server -------------------------------

const voice = { recording: false, chunks: [], stream: null, context: null, timer: null };
const MAX_RECORDING_MS = 120_000;

async function startRecording() {
  voice.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true,
                                                                      noiseSuppression: true } });
  voice.context = new AudioContext();
  await voice.context.audioWorklet.addModule("/static/recorder-worklet.js");
  const source = voice.context.createMediaStreamSource(voice.stream);
  const node = new AudioWorkletNode(voice.context, "beyondme-recorder");
  const silent = voice.context.createGain();
  silent.gain.value = 0;  // keeps the graph running without playing the microphone back
  voice.chunks = [];
  node.port.onmessage = (event) => voice.chunks.push(event.data);
  source.connect(node).connect(silent).connect(voice.context.destination);
  voice.recording = true;
  $("mic").classList.add("recording");
  $("mic").title = "Stop and turn into text";
  voice.timer = setTimeout(stopRecording, MAX_RECORDING_MS);
}

async function stopRecording() {
  clearTimeout(voice.timer);
  voice.recording = false;
  $("mic").classList.remove("recording");
  $("mic").classList.add("working");
  $("mic").title = "Recognising...";
  voice.stream.getTracks().forEach((track) => track.stop());
  const rate = voice.context.sampleRate;
  await voice.context.close();
  try {
    const wav = encodeWav(downsample(voice.chunks, rate, 16000), 16000);
    const form = new FormData();
    form.append("audio", wav, "recording.wav");
    const result = await api("/api/transcribe", { method: "POST", body: form });
    if (result.text) {
      const box = $("input");
      box.value = (box.value ? box.value + " " : "") + result.text;
      fitInput();
      box.focus();
    }
  } catch (error) {
    alert(`Voice input: ${error.message}`);
  } finally {
    $("mic").classList.remove("working");
    $("mic").title = "Speak your question (recognised on this computer)";
  }
}

function downsample(chunks, from, to) {
  const length = chunks.reduce((sum, c) => sum + c.length, 0);
  const input = new Float32Array(length);
  let offset = 0;
  for (const chunk of chunks) { input.set(chunk, offset); offset += chunk.length; }
  if (from === to) return input;
  const ratio = from / to;
  const output = new Float32Array(Math.floor(length / ratio));
  for (let i = 0; i < output.length; i++) {  // average the samples that fall into each output sample
    const start = Math.floor(i * ratio), end = Math.min(length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += input[j];
    output[i] = end > start ? sum / (end - start) : 0;
  }
  return output;
}

function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (at, value) => { for (let i = 0; i < value.length; i++) view.setUint8(at + i, value.charCodeAt(i)); };
  text(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVE");
  text(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); text(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

// ---- model manager ---------------------------------------------------------------------------

const ROLE_NAMES = { chat: "Main model", think: "Thinking model", vision: "Reading photos and scans" };
let modelsPoll = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function loadModels() {
  const data = await api("/api/models");
  $("models-machine").textContent = `This computer: ${data.machine}. Catalogue from ${data.catalog.updated}.`;
  const upgrades = $("models-upgrades"); upgrades.replaceChildren();
  for (const u of data.upgrades) {
    upgrades.append(el("div", "upgrade", `${ROLE_NAMES[u.role] || u.role}: ${u.name} may be better than ${u.current} (+${u.gain} expected quality).`));
  }
  const roles = $("models-roles"); roles.replaceChildren();
  const seen = new Set();
  for (const [role, fits] of Object.entries(data.suggestions)) {
    roles.append(el("div", "role-title", `${ROLE_NAMES[role] || role} - now ${data.current[role]}`));
    for (const fit of fits) {
      const card = el("div", "model" + (fit.name === data.current[role] ? " current" : ""));
      card.append(el("div", "name", `${fit.label} · quality ${fit.measured ? "" : "~"}${fit.quality}`));
      card.append(el("div", "why", fit.explain));
      if (fit.note) card.append(el("div", "why", fit.note));
      const actions = el("div", "actions");
      if (fit.installed && fit.name !== data.current[role]) {
        const use = el("button", "", "Use");
        use.addEventListener("click", () => useModel(fit.name, role));
        actions.append(use);
      }
      if (!seen.has(fit.name) && fit.name !== data.current.chat && (fit.installed || fit.disk_ok)) {
        const label = el("label");
        const box = el("input"); box.type = "checkbox"; box.className = "try-box"; box.value = fit.name;
        box.addEventListener("change", updateTryButton);
        label.append(box, ` test${fit.installed ? "" : ` (${fit.download_gb} GB download)`}`);
        actions.append(label);
        seen.add(fit.name);
      }
      card.append(actions);
      roles.append(card);
    }
  }
  updateTryButton();
  showAudition(data.audition);
}

function updateTryButton() {
  const chosen = [...document.querySelectorAll(".try-box:checked")];
  $("models-try").disabled = chosen.length === 0 || chosen.length > 3 || Boolean(modelsPoll);
  $("models-try").textContent = chosen.length > 3 ? "Choose at most 3" : "Test selected models";
}

async function useModel(name, role) {
  try {
    const result = await api("/api/models/use", jsonBody({ name, role }));
    alert(result.message);
    loadModels(); loadStatus();
  } catch (error) { alert(error.message); }
}

async function startAudition() {
  const names = [...document.querySelectorAll(".try-box:checked")].map((b) => b.value);
  try {
    showAudition(await api("/api/models/audition", jsonBody({ names })));
  } catch (error) { alert(error.message); }
}

function showAudition(state) {
  const log = $("models-log");
  log.hidden = !(state.running || state.log.length);
  log.textContent = state.log.join("\n");
  log.scrollTop = log.scrollHeight;
  const report = $("models-report"); report.replaceChildren();
  if (state.error) report.append(el("p", "muted", `The test stopped: ${state.error}`));
  if (state.report) {
    const table = el("table", "report-table");
    const head = el("tr");
    for (const title of ["Model", "Benchmark", "Documents", "Speed", "Score"]) head.append(el("th", "", title));
    table.append(head);
    for (const r of [...state.report.results].sort((a, b) => b.score - a.score)) {
      const row = el("tr");
      const mark = r.model === state.report.recommended ? " ★" : r.model === state.report.current ? " (now)" : "";
      const cells = r.error ? [r.model + mark, `error: ${r.error}`, "", "", ""] :
        [r.model + mark, r.benchmark, r.documents, r.tokens_per_second ? `${Math.round(r.tokens_per_second)} tok/s` : "?", String(Math.round(r.score))];
      for (const cell of cells) row.append(el("td", "", cell));
      table.append(row);
    }
    report.append(table);
    for (const [name, reason] of Object.entries(state.report.skipped)) report.append(el("p", "muted small", `Skipped ${name}: ${reason}`));
    const best = state.report.recommended;
    if (best && best !== state.report.current) {
      const use = el("button", "primary", `Use ${best} as the main model`);
      use.addEventListener("click", () => useModel(best, "chat"));
      report.append(use);
    } else if (best) {
      report.append(el("p", "", `Recommendation: keep ${best}.`));
    }
  }
  clearTimeout(modelsPoll); modelsPoll = null;
  if (state.running) {
    modelsPoll = setTimeout(async () => { modelsPoll = null; try { showAudition(await api("/api/models/audition")); } catch (_) { /* retry on next open */ } }, 3000);
  }
  updateTryButton();
}

// ---- drawer, tabs, pairing ----------------------------------------------------------------

const closeDrawer = () => $("drawer").classList.remove("open");

function showPairing(message) {
  $("app").hidden = true; $("pair").hidden = false;
  if (message) { $("pair-error").textContent = message; $("pair-error").hidden = false; }
}

async function pair(token) {
  await fetch("/api/pair", { ...jsonBody({ token }), credentials: "same-origin" }).then((r) => {
    if (!r.ok) throw new Error("This pairing code is not valid.");
  });
}

async function start() {
  const params = new URLSearchParams(location.hash.slice(1));
  const fromLink = params.get("token");
  const openTab = params.get("tab");
  if (fromLink) {
    history.replaceState(null, "", location.pathname);  // keep the code out of the address bar
    try { await pair(fromLink); } catch (error) { showPairing(error.message); return; }
  }
  try { await loadStatus(); } catch (_) { return; }
  $("pair").hidden = true; $("app").hidden = false;
  loadChats(); loadDocuments(); loadMemories();
  if (openTab) {  // e.g. the menu-bar app's "Models..." opens this tab
    document.querySelector(`.tab[data-tab="${CSS.escape(openTab)}"]`)?.click();
    $("drawer").classList.add("open");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("pair-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try { await pair($("pair-token").value.trim()); start(); } catch (error) { showPairing(error.message); }
  });
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); const t = $("input").value; $("input").value = ""; fitInput(); send(t); });
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); }
  });
  $("input").addEventListener("input", fitInput);
  $("new-chat").addEventListener("click", newChat);
  $("menu").addEventListener("click", () => $("drawer").classList.toggle("open"));
  $("upload").addEventListener("change", (e) => upload([...e.target.files]));
  $("attach").addEventListener("change", (e) => upload([...e.target.files]));
  $("mic").addEventListener("click", () => {
    if ($("mic").classList.contains("working")) return;
    (voice.recording ? stopRecording() : startRecording()).catch((error) => {
      voice.recording = false;
      $("mic").classList.remove("recording", "working");
      alert(`Microphone: ${error.message}`);
    });
  });
  $("memory-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/memories", jsonBody({ text: $("memory-text").value }));
    $("memory-text").value = ""; loadMemories(); loadStatus();
  });
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    for (const name of ["chats", "docs", "memories", "models"]) $(`tab-${name}`).hidden = name !== tab.dataset.tab;
    if (tab.dataset.tab === "models") loadModels().catch((error) => { $("models-machine").textContent = error.message; });
  }));
  $("models-try").addEventListener("click", startAudition);
  $("messages").addEventListener("click", (e) => {
    const target = e.target.closest(".cite");
    if (target?.dataset.doc) showDocument(target.dataset.doc);
    if (target?.dataset.chat) openChat(Number(target.dataset.chat)).catch(() => alert("That conversation was deleted."));
  });
  start();
});

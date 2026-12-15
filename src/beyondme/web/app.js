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
  const fromLink = new URLSearchParams(location.hash.slice(1)).get("token");
  if (fromLink) {
    history.replaceState(null, "", location.pathname);  // keep the code out of the address bar
    try { await pair(fromLink); } catch (error) { showPairing(error.message); return; }
  }
  try { await loadStatus(); } catch (_) { return; }
  $("pair").hidden = true; $("app").hidden = false;
  loadChats(); loadDocuments(); loadMemories();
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
  $("memory-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/memories", jsonBody({ text: $("memory-text").value }));
    $("memory-text").value = ""; loadMemories(); loadStatus();
  });
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    for (const name of ["chats", "docs", "memories"]) $(`tab-${name}`).hidden = name !== tab.dataset.tab;
  }));
  $("messages").addEventListener("click", (e) => {
    const target = e.target.closest(".cite");
    if (target?.dataset.doc) showDocument(target.dataset.doc);
    if (target?.dataset.chat) openChat(Number(target.dataset.chat)).catch(() => alert("That conversation was deleted."));
  });
  start();
});

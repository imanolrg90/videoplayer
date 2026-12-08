import {
  channelPage as channelPageModule,
  channelsPage as channelsPageModule,
  subsPage as subsPageModule,
} from "./pages/channels.js";
import { createStatsPage } from "./pages/statistics.js";
import { iconsPage as iconsPageModule } from "./pages/icons.js";
import { duplicatesPage as duplicatesPageModule } from "./pages/duplicates.js";
import { createSavedPlaylists } from "./pages/playlists.js";
import { filteredPage as filteredPageModule } from "./pages/filtered.js";
import { createMultiWatch } from "./player/multisplit.js";
import { watchPage as watchPageModule } from "./player/watch.js";
import { splitsPage as splitsPageModule } from "./pages/splits.js";

(() => {
"use strict";
const secondaryFrame = window.frameElement?.matches("iframe[data-secondary-watch]") ? window.frameElement : null;
// Cada reproductor conserva su posición en la lista sin modificar la del otro.
const secondarySession = secondaryFrame ? {
  lt_pl: secondaryFrame.dataset.playlist,
  lt_side: secondaryFrame.dataset.side,
  lt_origin: secondaryFrame.dataset.origin,
} : null;
const sessionStorage = secondarySession || window.sessionStorage;
function renameStoredVideo(store, key, oldId, newId) {
  const list = JSON.parse(store[key] || "null");
  if (!list) return;
  list.items.forEach(item => { if (item.id === oldId) item.id = newId; });
  store[key] = JSON.stringify(list);
}
if (secondaryFrame) {
  document.body.classList.add("secondary-watch");
  window.addEventListener("primary-renamed", e => {
    const { oldId, newId } = e.detail;
    renameStoredVideo(sessionStorage, "lt_pl", oldId, newId);
    renameStoredVideo(sessionStorage, "lt_side", oldId, newId);
  });
  document.addEventListener("keydown", e => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.isContentEditable || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) && e.target.type !== "range" ||
        e.target.closest(".cmodal,.cropov")) return;
    const comboKey = [...window.parent.document.querySelectorAll("#cheerQuick [data-combo-key]")]
      .some(button => button.dataset.comboKey && button.dataset.comboKey === e.key.toLowerCase());
    if (!comboKey && !/^[0-9hHcCsSrRyYqQwWbBnNjJkKlLmMfFtTiIñÑ,.<> ]$/.test(e.key) &&
        !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(e.key) &&
        !(e.key === "Escape" && (localStorage.lt_cauto === "1" ||
          window.parent.document.querySelector("#momentCountdown:not([hidden])")))) return;
    const primary = window.parent.document.querySelector("#vid");
    if (!primary) return;
    e.preventDefault(); e.stopImmediatePropagation();
    primary.dispatchEvent(new KeyboardEvent("keydown", { key: e.key, shiftKey: e.shiftKey, repeat: e.repeat, bubbles: true, cancelable: true }));
  }, true);
  window.addEventListener("secondary-stop", () => cleanups.splice(0).forEach(f => f()));
}
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const enc = encodeURIComponent;
const isTop = v => /^top\s/i.test(v.title);
async function topVideo(v) {
  const r = await post("/api/top", { id: v.id });
  if (!r.ok) { toast("⚠ " + (r.error || "Error")); return null; }
  toast(r.top ? "★ Archivo renombrado con TOP" : "TOP quitado del nombre");
  return r;
}
async function deleteVideo(v, { askConfirmation = true } = {}) {
  if (askConfirmation && !confirm(`¿Borrar este vídeo del disco?\n\n${v.title}`)) return false;
  const r = await post("/api/delete", { id: v.id });
  if (!r.ok) { toast("⚠ " + (r.error || "Error")); return false; }
  toast("🗑 Vídeo borrado (enviado a la papelera)");
  return true;
}
const RSORTS = [["", "Recomendados"], ["recent", "Más recientes"], ["views", "Más vistos"], ["hype", "Más hype"], ["bits", "Más bits"], ["longest", "Más largos"], ["shortest", "Más cortos"], ["leastviews", "Menos vistos"], ["mostwatched", "Más segundos vistos"], ["leastwatched", "Menos segundos vistos"], ["oldest", "Más antiguos"], ["random", "Aleatorio"]];
const topOn = () => localStorage.lt_top === "1";
const unrevOn = () => localStorage.lt_unrev === "1";
const hdLevel = () => ["1", "4k"].includes(localStorage.lt_hd) ? localStorage.lt_hd : "0";
const hdOn = () => hdLevel() !== "0";
const compatibleOn = () => localStorage.lt_compatible === "1";
const hdName = () => hdLevel() === "4k" ? "4K" : "1080p";
const hdLabel = () => hdName() + "+";
const ctSel = () => (localStorage.lt_ct || "").split(",").filter(Boolean).map(Number);
const api = (u, o) => {
  if (topOn() && /^\/api\/(videos|moments|video\/|cheerpick|ctstats)/.test(u)) u += (u.includes("?") ? "&" : "?") + "top=1";
  if (unrevOn() && /^\/api\/(videos|moments|video\/|cheerpick|ctstats)/.test(u)) u += (u.includes("?") ? "&" : "?") + "unrev=1";
  if (hdOn() && /^\/api\/(videos|moments|video\/|cheerpick|ctstats|playlist(?:\?|$))/.test(u)) u += (u.includes("?") ? "&" : "?") + "hd=" + hdLevel();
  if (compatibleOn() && /^\/api\/(?:videos|moments|video\/[^?]+|cheerpick|ctstats|playlist|random-video|channel-best-moments|splitmedia)(?:\?|$)/.test(u)) u += (u.includes("?") ? "&" : "?") + "compatible=1";
  if (ctSel().length && /^\/api\/(videos|video\/|cheerpick)/.test(u) && !/[?&]list=no-cheers(?:&|$)/.test(u)) u += (u.includes("?") ? "&" : "?") + "ct=" + ctSel().join(",");
  return fetch(u, o).then(r => r.json());
};
const post = async (u, b) => {
  if (u === "/api/cheerpick" && compatibleOn()) b = { ...b, compatible: "1" };
  const result = await api(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
  if (result.ok && result.new_id && result.new_id !== b.id) {
    if (secondaryFrame) secondaryFrame.dispatchEvent(new CustomEvent("secondary-renamed", { detail: { oldId: b.id, newId: result.new_id } }));
    else multiWatch.controller?.rename(b.id, result.new_id);
  }
  if (secondaryFrame && result.ok && result.deleted) {
    secondaryFrame.dispatchEvent(new CustomEvent("secondary-deleted", { detail: { id: b.id } }));
  }
  return result;
};

const playerClient = crypto.randomUUID ? crypto.randomUUID() : Date.now() + "-" + Math.random();
const playingPlayers = new Set();
const monitoredPlayers = new WeakSet();
let playerSync = Promise.resolve();
function syncPlayerState() {
  const playing = playingPlayers.size > 0;
  playerSync = playerSync.then(() => post("/api/player-state", { client: playerClient, playing })).then(r => {
    if (!r.ok) console.error("No se pudo actualizar el estado de reproducción:", r.error);
  }, error => console.error("No se pudo actualizar el estado de reproducción:", error));
}
function monitorPlayer(el) {
  if (!(el instanceof HTMLVideoElement) || monitoredPlayers.has(el)) return;
  monitoredPlayers.add(el);
  el.addEventListener("play", () => { playingPlayers.add(el); syncPlayerState(); });
  ["pause", "ended", "emptied"].forEach(event => el.addEventListener(event, () => {
    playingPlayers.delete(el);
    syncPlayerState();
  }));
  if (!el.paused && !el.ended) playingPlayers.add(el);
}
function monitorPlayers(node) {
  if (node instanceof HTMLVideoElement) monitorPlayer(node);
  if (node.querySelectorAll) node.querySelectorAll("video").forEach(monitorPlayer);
}
new MutationObserver(records => records.forEach(record => record.addedNodes.forEach(monitorPlayers)))
  .observe(document.documentElement, { childList: true, subtree: true });
monitorPlayers(document);
syncPlayerState();
setInterval(syncPlayerState, 5000);
window.addEventListener("pagehide", () => {
  if (!playingPlayers.size) {
    navigator.sendBeacon("/api/player-state", new Blob(
      [JSON.stringify({ client: playerClient, playing: false })], { type: "application/json" }));
  }
});

const IC = {
  play: "M8 5v14l11-7z", pause: "M6 19h4V5H6v14zm8-14v14h4V5h-4z", next: "M6 18l8.5-6L6 6v12zM16 6v12h2V6h-2z",
  vol: "M3 9v6h4l5 5V4L7 9H3zm13.5 3A4.5 4.5 0 0 0 14 7.97v8.05c1.48-.73 2.5-2.25 2.5-4.02z",
  mute: "M16.5 12A4.5 4.5 0 0 0 14 7.97v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51A8.8 8.8 0 0 0 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06a8.99 8.99 0 0 0 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z",
  full: "M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z",
  pip: "M19 7h-8v6h8V7zm2-4H3c-1.1 0-2 .9-2 2v14c0 1.1.9 1.98 2 1.98h18c1.1 0 2-.88 2-1.98V5c0-1.1-.9-2-2-2zm0 16.01H3V4.98h18v14.03z",
  theater: "M19 7H5c-1.1 0-2 .9-2 2v6c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V9c0-1.1-.9-2-2-2zm0 8H5V9h14v6z",
  like: "M1 21h4V9H1v12zm22-11c0-1.1-.9-2-2-2h-6.31l.95-4.57.03-.32c0-.41-.17-.79-.44-1.06L14.17 1 7.59 7.59C7.22 7.95 7 8.45 7 9v10c0 1.1.9 2 2 2h9c.83 0 1.54-.5 1.84-1.22l3.02-7.05c.09-.23.14-.47.14-.73v-2z",
  bits: "M12 2 3 8l9 14 9-14-9-6zm0 3.2 4.16 2.77L12 17.45 7.84 7.97 12 5.2z",
  later: "M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10 10-4.5 10-10S17.5 2 12 2zm4.2 14.2L11 13V7h1.5v5.2l4.5 2.7-.8 1.3z",
  save: "M14 10H2v2h12v-2zm0-4H2v2h12V6zm4 8v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zM2 16h8v-2H2v2z",
  home: "M10 20v-6h4v6h5v-8h3L12 3 2 12h3v8z",
  history: "M13 3a9 9 0 0 0-9 9H1l3.89 3.89.07.14L9 12H6c0-3.87 3.13-7 7-7s7 3.13 7 7-3.13 7-7 7c-1.93 0-3.68-.79-4.94-2.06l-1.42 1.42A8.954 8.954 0 0 0 13 21a9 9 0 0 0 0-18zm-1 5v5l4.28 2.54.72-1.21-3.5-2.08V8H12z",
  subs: "M20 8H4V6h16v2zm-2-6H6v2h12V2zm4 10v8c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2v-8c0-1.1.9-2 2-2h16c1.1 0 2 .9 2 2zm-6 4l-6-3.27v6.53L16 16z",
  chan: "M16 11c1.66 0 2.99-1.34 2.99-3S17.66 5 16 5s-3 1.34-3 3 1.34 3 3 3zm-8 0c1.66 0 2.99-1.34 2.99-3S9.66 5 8 5 5 6.34 5 8s1.34 3 3 3zm0 2c-2.33 0-7 1.17-7 3.5V19h14v-2.5C15 14.17 10.33 13 8 13zm8 0c-.29 0-.62.02-.97.05 1.16.84 1.97 1.97 1.97 3.45V19h6v-2.5c0-2.33-4.67-3.5-7-3.5z",
  kebab: "M12 8c1.1 0 2-.9 2-2s-.9-2-2-2-2 .9-2 2 .9 2 2 2zm0 2c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm0 6c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2z",
  search: "M15.5 14h-.79l-.28-.27A6.47 6.47 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z",
  filter: "M3 4h18l-7 8v6l-4 2v-8L3 4z",
  share: "M15 5.63L20.66 12 15 18.37V14h-1c-3.96 0-7.14 1-9.75 3.09 1.84-4.07 5.11-6.4 9.89-7.1l.86-.13V5.63M14 3v6C6.22 10.13 3.11 15.33 2 21c2.78-3.97 6.44-6.05 12-6.05V21l8-9-8-9z",
  check: "M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z",
  hide: "M12 7c2.76 0 5 2.24 5 5 0 .65-.13 1.26-.36 1.83l2.92 2.92c1.51-1.26 2.7-2.89 3.43-4.75-1.73-4.39-6-7.5-11-7.5-1.4 0-2.74.25-3.98.7l2.16 2.16C10.74 7.13 11.35 7 12 7zM2 4.27l2.28 2.28.46.46A11.8 11.8 0 0 0 1 12c1.73 4.39 6 7.5 11 7.5 1.55 0 3.03-.3 4.38-.84l.42.42L19.73 22 21 20.73 3.27 3 2 4.27zM7.53 9.8l1.55 1.55c-.05.21-.08.43-.08.65 0 1.66 1.34 3 3 3 .22 0 .44-.03.65-.08l1.55 1.55c-.67.33-1.41.53-2.2.53-2.76 0-5-2.24-5-5 0-.79.2-1.53.53-2.2z",
  hype: "M13.5.67s.74 2.65.74 4.8c0 2.06-1.35 3.73-3.41 3.73-2.07 0-3.63-1.67-3.63-3.73l.03-.36C5.21 7.51 4 10.62 4 14c0 4.42 3.58 8 8 8s8-3.58 8-8C20 8.61 17.41 3.8 13.5.67zM11.71 19c-1.78 0-3.22-1.4-3.22-3.14 0-1.62 1.05-2.76 2.81-3.12 1.77-.36 3.6-1.21 4.62-2.58.39 1.29.59 2.65.59 4.04 0 2.65-2.15 4.8-4.8 4.8z",
  cheer: "M6 2h12v2h-1v3.1l2.4 2.4A2 2 0 0 1 20 11v9a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-9a2 2 0 0 1 .6-1.4L7 7.1V4H6V2zm3 2v3.9L6 11v9h12v-9l-3-3.1V4H9zm1 4h4v2h-4V8z",
  duplicate: "M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z",
  camera: "M12 15.2a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4zM9 2 7.17 4H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V6c0-1.1-.9-2-2-2h-3.17L15 2H9zm3 15c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5z",
  folder: "M10 4H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V8c0-1.1-.9-2-2-2h-8l-2-2z",
  edit: "M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04a1 1 0 0 0 0-1.41l-2.34-2.34a1 1 0 0 0-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z",
  trash: "M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z",
  star: "m12 17.27 6.18 3.73-1.64-7.03L22 9.24l-7.19-.61L12 2 9.19 8.63 2 9.24l5.46 4.73L5.82 21z",
  stats: "M5 9.2h3V19H5V9.2zM10.6 5h2.8v14h-2.8V5zm5.6 8H19v6h-2.8v-6z",
  prev: "M6 6h2v12H6zm3.5 6 8.5 6V6z",
  expand: "M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z",
  shrink: "M5 16h3v3h2v-5H5v2zm3-8H5v2h5V5H8v3zm6 11h2v-3h3v-2h-5v5zm2-11V5h-2v5h5V8h-3z",
  gear: "M19.14 12.94c.04-.3.06-.61.06-.94 0-.32-.02-.64-.07-.94l2.03-1.58a.49.49 0 0 0 .12-.61l-1.92-3.32a.49.49 0 0 0-.59-.22l-2.39.96c-.5-.38-1.03-.7-1.62-.94l-.36-2.54a.48.48 0 0 0-.48-.41h-3.84c-.24 0-.43.17-.47.41l-.36 2.54c-.59.24-1.13.57-1.62.94l-2.39-.96a.48.48 0 0 0-.59.22L2.74 8.87c-.12.21-.08.47.12.61l2.03 1.58c-.05.3-.09.63-.09.94s.02.64.07.94l-2.03 1.58a.49.49 0 0 0-.12.61l1.92 3.32c.12.22.37.29.59.22l2.39-.96c.5.38 1.03.7 1.62.94l.36 2.54c.05.24.24.41.48.41h3.84c.24 0 .44-.17.47-.41l.36-2.54c.59-.24 1.13-.56 1.62-.94l2.39.96c.22.08.47 0 .59-.22l1.92-3.32c.12-.22.07-.47-.12-.61l-2.01-1.58zM12 15.6A3.6 3.6 0 1 1 12 8.4a3.6 3.6 0 0 1 0 7.2z",
  keyboard: "M20 5H4c-1.1 0-1.99.9-1.99 2L2 17c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm-9 3h2v2h-2V8zm0 3h2v2h-2v-2zM8 8h2v2H8V8zm0 3h2v2H8v-2zm-1 2H5v-2h2v2zm0-3H5V8h2v2zm9 7H8v-2h8v2zm0-4h-2v-2h2v2zm0-3h-2V8h2v2zm3 3h-2v-2h2v2zm0-3h-2V8h2v2z",
  photo: "M21 19V5c0-1.1-.9-2-2-2H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2zM8.5 13.5l2.5 3.01L14.5 12l4.5 6H5l3.5-4.5z",
  video: "M17 10.5V7c0-.55-.45-1-1-1H4c-.55 0-1 .45-1 1v10c0 .55.45 1 1 1h12c.55 0 1-.45 1-1v-3.5l4 4v-11l-4 4z",
  grid: "M4 11h5V5H4v6zm0 7h5v-6H4v6zm6 0h5v-6h-5v6zm6 0h5v-6h-5v6zm-6-7h5V5h-5v6zm6-6v6h5V5h-5z",
};
const ico = k => `<svg viewBox="0 0 24 24"><path d="${IC[k]}"/></svg>`;

let SEED = Math.floor(Math.random() * 1e6);
let playlistSerial = 0;
const VC = {};
const cleanups = [];
const S = { channels: [], subs: new Set() };

const hue = s => { let h = 0; for (const c of String(s)) h = (h * 31 + c.charCodeAt(0)) % 360; return h; };
const ini = s => (String(s).replace(/[^\p{L}\p{N}]/gu, "").slice(0, 1) || "?").toUpperCase();
const PAGE_SEED = Math.random().toString(36).slice(2);
const avImg = s => `<img class="aimg" src="/avatar/${encodeURIComponent(s)}.jpg?s=${PAGE_SEED}" loading="lazy" onerror="this.remove()">`;
const avStyle = s => `background:hsl(${hue(s)} 55% 36%)`;
const fmtDur = s => { s = Math.floor(s || 0); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60; return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(x).padStart(2, "0"); };
const plural = (n, a, b) => n + " " + (n === 1 ? a : b);
const fmtViews = n => plural(n, "visualización", "visualizaciones");
const fmtWatch = s => { s = Math.round(s || 0); return " · " + (s <= 0 ? "0 s" : s < 60 ? s + " s" : s < 3600 ? Math.floor(s / 60) + " min " + (s % 60) + " s" : Math.floor(s / 3600) + " h " + Math.floor(s % 3600 / 60) + " min") + " vistos"; };
function ago(ts) {
  const s = Date.now() / 1000 - ts;
  const u = [[31536000, "año", "años"], [2592000, "mes", "meses"], [604800, "semana", "semanas"], [86400, "día", "días"], [3600, "hora", "horas"], [60, "minuto", "minutos"]];
  for (const [d, a, b] of u) if (s >= d) { const n = Math.floor(s / d); return "hace " + plural(n, a, b); }
  return "hace un momento";
}
const fmtSize = b => b > 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(0) + " MB";
let toastT;
function toast(t) { const el = $("#toast"); el.textContent = t; el.classList.add("show"); clearTimeout(toastT); toastT = setTimeout(() => el.classList.remove("show"), 2800); }

function scoreTip(v) {
  const p = v.score_parts || {}, n = x => (x > 0 ? "+" : "") + (x || 0).toFixed(2);
  return esc(["Puntuación " + v.score,
    "👍 Me gusta: " + n(p.likes), "💎 Bits: " + n(p.bits), "TOP en el título: " + n(p.top), "🥂 Cheers: " + n(p.cheers),
    "🔥 Hype: " + n(p.hype), "⏱ Segundos vistos: " + n(p.seconds), "📁 Carpeta con buenos vídeos: " + n(p.folder)].join("\n"));
}

function card(v, o = {}) {
  VC[v.id] = v;
  const pct = v.duration > 0 && v.progress > 0 ? Math.min(100, v.progress / v.duration * 100) : 0;
  const ch = `#/channel/${enc(v.channel)}`;
  const title = `<a class="title" href="#/watch/${v.id}" title="${esc(v.title)}">${esc(v.title)}</a>`;
  return `<div class="card" data-id="${v.id}">
    <a class="thumb" href="#/watch/${v.id}" data-prev="${v.id}">
      <img loading="lazy" src="/thumb/${v.id}.jpg" alt="" onerror="this.style.opacity=0">
      ${v.duration > 0 ? `<span class="dur">${fmtDur(v.duration)}</span>` : ""}
      ${v.completed ? '<span class="seen">VISTO</span>' : ""}
      ${pct ? `<div class="pbar"><i style="width:${pct}%"></i></div>` : ""}
    </a>
    <div class="meta">
      ${o.noAvatar ? "" : `<a class="av" href="${ch}" style="${avStyle(v.channel)}">${esc(ini(v.channel))}${avImg(v.channel)}</a>`}
      <div class="txt">${o.deleteButton ? `<div class="filtered-title-row">${title}<button class="filtered-delete" type="button" data-filtered-delete="${esc(v.id)}" title="Borrar sin confirmación; se enviará a la papelera" aria-label="Borrar vídeo: ${esc(v.title)}">${ico("trash")}</button></div>` : title}
        <a class="ch" href="${ch}">${esc(v.channel)}</a>
        <span class="sub">${fmtViews(v.views)}${fmtWatch(v.wsec)} · ${ago(v.mtime)}</span>
        ${v.delete_reason ? `<span class="sub">${esc(v.delete_reason)}</span>` : ""}${stats(v)}</div>
      <button class="kebab" data-menu="${v.id}">${ico("kebab")}</button>
    </div></div>`;
}

function stats(v) {
  const st = (cls, k, n, extra = "") => `<span class="st st-${cls}"${extra}>${ico(k)}${n}</span>`;
  const out = [];
  if (v.hype) out.push(st("hype", "hype", v.hype, ' title="Hype"'));
  if (v.bits) out.push(st("bits", "bits", v.bits, ' title="Bits"'));
  if (v.score != null) {
    out.push(st("like", "like", v.liked || 0, ' title="Me gusta"'), st("cheer", "cheer", v.cheers || 0, ' title="Cheers"'));
    out.push(st("score", "star", v.score, ` title="${scoreTip(v)}"`));
  }
  return out.length ? `<span class="stats">${out.join("")}</span>` : "";
}

function relCard(v) {
  VC[v.id] = v;
  const pct = v.duration > 0 && v.progress > 0 ? Math.min(100, v.progress / v.duration * 100) : 0;
  return `<div class="rel" data-id="${v.id}">
    <a class="thumb" href="#/watch/${v.id}" data-prev="${v.id}"><img loading="lazy" src="/thumb/${v.id}.jpg" alt="" onerror="this.style.opacity=0">
      ${v.duration > 0 ? `<span class="dur">${fmtDur(v.duration)}</span>` : ""}${pct ? `<div class="pbar"><i style="width:${pct}%"></i></div>` : ""}</a>
    <div class="txt"><a class="title" href="#/watch/${v.id}">${esc(v.title)}</a>
      <a class="ch" href="#/channel/${enc(v.channel)}">${esc(v.channel)}</a>
      <span class="sub">${fmtViews(v.views)}${fmtWatch(v.wsec)} · ${ago(v.mtime)}</span>${stats(v)}</div>
    <button class="kebab" data-menu="${v.id}">${ico("kebab")}</button></div>`;
}

function momentCard(v) {
  VC[v.id] = v;
  const ch = `#/channel/${enc(v.channel)}`, href = `#/watch/${v.id}?t=${Math.floor(v.t)}`;
  return `<div class="card" data-id="${v.id}">
    <a class="thumb" href="${href}" data-prev="${v.id}"><img loading="lazy" src="/thumb/${v.id}.jpg" alt="" onerror="this.style.opacity=0">
      <span class="dur">🔥 ×${v.n} · ${fmtDur(v.t)}</span></a>
    <div class="meta"><a class="av" href="${ch}" style="${avStyle(v.channel)}">${esc(ini(v.channel))}${avImg(v.channel)}</a>
      <div class="txt"><a class="title" href="${href}" title="${esc(v.title)}">${esc(v.title)}</a>
        <a class="ch" href="${ch}">${esc(v.channel)}</a>
        <span class="sub"><span class="hy">🔥 ${v.n} ${v.n === 1 ? "hype" : "hypes"}</span> en el minuto ${fmtDur(v.t)}</span></div></div></div>`;
}

async function momentsView(body) {
  const r = await api("/api/moments?limit=120");
  if (!r.items.length) { body.innerHTML = `<div class="empty"><b>Aún no hay momentos hype</b>Pulsa 🔥 Hype (tecla H) mientras ves un vídeo para marcar ese segundo.</div>`; return; }
  body.innerHTML = `<div class="h2">Momentos más hypeados <button class="btn primary" id="playMoments">${ico("play")}Reproducir todos</button></div><div class="grid"></div>`;
  body.querySelector(".grid").innerHTML = r.items.map(momentCard).join("");
  $("#playMoments").onclick = () => {
    sessionStorage.lt_pl = JSON.stringify({ items: r.items.map(m => ({ id: m.id, t: Math.floor(m.t) })), i: 0 });
    location.hash = `#/watch/${r.items[0].id}?t=${Math.floor(r.items[0].t)}&pl=1`;
  };
}

function listsPage() {
  view.innerHTML = "";
  const body = document.createElement("div");
  body.className = "page";
  const draw = k => {
    body.innerHTML = "";
    if (k === "moments") return momentsView(body);
    const holder = document.createElement("div");
    body.append(holder);
    mountList(holder, k === "liked" ? { list: "liked" } : { list: "hyped" },
      { emptyTitle: "Aún no hay hype", emptyText: "Pulsa 🔥 Hype (tecla H) en un vídeo y aparecerá aquí." });
  };
  view.append(chipsBar([["videos", "🔥 Vídeos con más hype"], ["moments", "⚡ Momentos más hypeados"], ["liked", "Me gusta"]], "videos", draw), body);
  draw("videos");
}

const ORIGIN_SORTS = { foryou: "Recomendados", recent: "Recientes", best: "Mejores videos", views: "Más vistos", unseen: "Sin ver", longest: "Más largos", shortest: "Más cortos", leastviews: "Menos vistos", mostwatched: "Más segundos vistos", leastwatched: "Menos segundos vistos", oldest: "Más antiguos", random: "Aleatorios", hype: "Más hype", bits: "Más bits" };
const ORIGIN_LISTS = { continue: "Continuar viendo", history: "Historial", later: "Ver más tarde", liked: "Me gusta", hyped: "Vídeos con más hype", subs: "Suscripciones", unrev: "Sin revisar", "no-cheers": "Vídeos sin Cheers" };
const PLAYLIST_PREVIEW_SIZE = 40;
function originLabel(params, o = {}) {
  if (o.title) return o.title;
  if (params.channel) return "Canal " + params.channel;
  if (params.q) return `Búsqueda «${params.q}»`;
  return ORIGIN_LISTS[params.list] || ORIGIN_SORTS[params.sort] || "Inicio";
}

function startPlaylist(ids, origin, options = {}) {
  const index = Number.isInteger(options.i) && options.i >= 0 && options.i < ids.length ? options.i : 0;
  sessionStorage.lt_pl = JSON.stringify({ items: ids.map(id => ({ id, t: 0 })), lim: 0, ...options, i: index });
  sessionStorage.lt_origin = origin;
  try {
    sessionStorage.lt_side = JSON.stringify({
      key: "pl", items: ids.slice(index, index + 10).map(id => VC[id]).filter(Boolean)
    });
  } catch (error) {
    console.error("No se pudo guardar la vista de la lista:", error);
  }
  location.hash = `#/watch/${ids[index]}?pl=1${options.bestMoments ? "&t=" + options.items[index].t : ""}`;
}

const { openAddPlaylist, playlistsPage, playlistPage } = createSavedPlaylists({
  $, api, card, cleanups, compatibleOn, esc, hdLabel, hdOn, ico, nextPlaylistSerial: () => ++playlistSerial,
  plural, post, startPlaylist, toast, view: $("#view"),
});

function mountList(host, params, o = {}) {
  let offset = 0, loading = false, done = false, total = 0;
  const grid = document.createElement("div");
  grid.className = o.cls || "grid";
  const sent = document.createElement("div");
  sent.className = "sentinel";
  host.append(grid, sent);
  grid.addEventListener("localtube:video-deleted", () => {
    offset = Math.max(0, offset - 1);
    total = Math.max(0, total - 1);
    done = offset >= total;
    if (typeof o.onDeleted === "function") o.onDeleted();
    if (!done && sent.getBoundingClientRect().top < innerHeight + 800) more();
  });
  const fn = o.fn || card;
  grid.addEventListener("click", async e => {
    const a = e.target.closest(".card a[href^='#/watch/']");
    if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.button || a.getAttribute("href").includes("?")) return;
    e.preventDefault();
    const id = a.getAttribute("href").slice(8);
    const r = await api("/api/videos?" + new URLSearchParams({
      ...params, seed: SEED, offset: 0, limit: 10000, ids: 1
    }));
    const ix = r.items.findIndex(videoId => videoId === id);
    if (ix < 0) { location.hash = "#/watch/" + id; return; }
    const items = [...r.items.slice(ix), ...r.items.slice(0, ix)];
    startPlaylist(items, originLabel(params, o));
  });
  async function more() {
    if (loading || done) return;
    loading = true;
    const sk = [];
    if (offset === 0) for (let i = 0; i < 8; i++) { const d = document.createElement("div"); d.className = "skel"; grid.append(d); sk.push(d); }
    let r;
    try { r = await api("/api/videos?" + new URLSearchParams({ ...params, seed: SEED, offset, limit: o.limit || 36 })); }
    catch (e) {
      loading = false;
      if (typeof o.onError === "function") o.onError(e);
      return;
    }
    sk.forEach(d => d.remove());
    if (r.error) {
      grid.className = "";
      grid.innerHTML = `<div class="empty"><b>No se pudo cargar la lista</b>${esc(r.error)}</div>`;
      loading = false;
      done = true;
      if (typeof o.onError === "function") o.onError(new Error(r.error));
      return;
    }
    total = r.total;
    if (typeof o.onTotal === "function") o.onTotal(r.total);
    grid.insertAdjacentHTML("beforeend", r.items.map(v => fn(v, o)).join(""));
    offset += r.items.length;
    if (offset >= r.total || !r.items.length) done = true;
    if (offset === 0) { grid.className = ""; grid.innerHTML = `<div class="empty"><b>${esc(o.emptyTitle || "Nada por aquí")}</b>${esc(o.emptyText || "No hay vídeos que mostrar.")}</div>`; }
    loading = false;
    if (!done && sent.getBoundingClientRect().top < innerHeight + 800) more();
  }
  const io = new IntersectionObserver(es => { if (es[0].isIntersecting) more(); }, { rootMargin: "800px" });
  io.observe(sent);
  cleanups.push(() => io.disconnect());
  more();
}

/* ---------- Barra lateral ---------- */
function curRoute() { const h = location.hash.slice(1) || "/"; const [p, qs] = h.split("?"); return { parts: p.split("/").filter(Boolean).map(decodeURIComponent), qs: new URLSearchParams(qs || "") }; }
function renderSide() {
  const r = curRoute().parts, key = r[0] || "";
  const it = (href, ic, label, on) => `<a class="item ${on ? "on" : ""}" href="#${href}">${ico(ic)}<span>${label}</span></a>`;
  const subs = S.channels.filter(c => c.subscribed).sort((a, b) => a.name.localeCompare(b.name)).slice(0, 40);
  $("#side").innerHTML =
    it("/", "home", "Inicio", key === "") + it("/subs", "subs", "Suscripciones", key === "subs") + it("/channels", "chan", "Canales", key === "channels") + it("/lists", "hype", "Listas hype", key === "lists") + it("/splits", "chan", "Splits", key === "splits") +
    it("/random", "play", "Aleatorio", key === "random" || (key === "watch" && curRoute().qs.has("random"))) +
    it("/delete-recommendations", "trash", "Recomendados para borrar", key === "delete-recommendations") +
    it("/filtered", "filter", "Filtrado", key === "filtered") +
    "<hr><h4>Tú</h4>" +
    it("/history", "history", "Historial", key === "history") + it("/continue", "play", "Continuar viendo", key === "continue") +
    it("/later", "later", "Ver más tarde", key === "later") + it("/liked", "like", "Me gusta", key === "liked") +
    it("/playlists", "save", "Mis listas", key === "playlists") +
    it("/duplicates", "duplicate", "Repetidos", key === "duplicates") +
    it("/icons", "chan", "Iconos", key === "icons") + it("/stats", "stats", "Estadísticas", key === "stats") +
    (subs.length ? "<hr><h4>Suscripciones</h4>" + subs.map(c => `<a class="item subitem ${r[0] === "channel" && r[1] === c.name ? "on" : ""}" href="#/channel/${enc(c.name)}"><div class="sav" style="${avStyle(c.name)}">${esc(ini(c.name))}${avImg(c.name)}</div><span>${esc(c.name)}</span>${c.unrev ? `<i class="newdot" title="${c.unrev} sin revisar"></i>` : ""}</a>`).join("") : "");
}
async function loadChannels() {
  const r = await api("/api/channels");
  S.channels = r.channels;
  S.subs = new Set(r.channels.filter(c => c.subscribed).map(c => c.name));
  S.hidden = new Set(r.channels.filter(c => c.hidden).map(c => c.name));
  renderSide();
}

/* ---------- Router ---------- */
const view = $("#view");
async function route() {
  cleanups.splice(0).forEach(f => { try { f(); } catch (e) { } });
  stopPreview();
  const { parts, qs } = curRoute();
  const page = parts[0] || "";
  document.body.classList.toggle("watch", page === "watch");
  document.body.classList.remove("sideopen");
  if (page !== "watch") { document.body.classList.remove("theater"); sessionStorage.lt_origin = ""; }
  document.title = "LocalTube";
  window.scrollTo(0, 0);
  renderSide();
  if (page === "watch") return watchPage(parts[1], qs);
  if (page === "channel") return channelPage(parts[1], qs);
  if (page === "channels") return channelsPage();
  if (page === "subs") return subsPage();
  if (page === "lists") return listsPage();
  if (page === "playlists") return parts[1] ? playlistPage(parts[1]) : playlistsPage();
  if (page === "splits") return splitsPage();
  if (page === "random") return randomPage(qs);
  if (page === "filtered") return filteredPageModule(qs, { $, api, card, cleanups, esc, mountList, view });
  if (page === "duplicates") return duplicatesPage();
  if (page === "icons") return iconsPage();
  if (page === "stats") return statsPage();
  if (page === "search") return listPage("search", { q: parts[1] || "", sort: "recent" }, { title: `Resultados para "${parts[1] || ""}"`, chips: SORTS });
  const lists = {
    history: ["Historial", { list: "history" }, "Aún no has visto nada", "Los vídeos que reproduzcas aparecerán aquí."],
    continue: ["Continuar viendo", { list: "continue" }, "Nada a medias", "Los vídeos que dejes sin terminar aparecerán aquí."],
    later: ["Ver más tarde", { list: "later" }, "Lista vacía", "Usa el menú ⋮ de un vídeo para guardarlo aquí."],
    unrev: ["Sin revisar", { list: "unrev", sort: "recent" }, "Todo revisado", "No quedan vídeos sin «rwd» en el nombre."],
    "no-cheers": ["Vídeos sin Cheers", { list: "no-cheers", sort: "random" }, "No hay vídeos sin Cheers", "Todos los vídeos visibles ya tienen al menos un Cheer."],
    liked: ["Vídeos que me gustan", { list: "liked" }, "Sin favoritos", "Dale a «Me gusta» a un vídeo para verlo aquí."],
    "delete-recommendations": [
      "Recomendados para borrar", { list: "delete-recommended" }, "Aún no hay recomendaciones",
      "Aparecerán vídeos marcados con «No me gusta» o vistos menos del 10 % (hasta 60 s). No se borra nada automáticamente.",
      "Incluye los marcados con «No me gusta» y, si no hay otros indicios de interés, los vistos menos del 10 % (hasta 60 s). No se borra nada automáticamente.",
    ],
  };
  if (lists[page]) { const [t, p, et, ex, description] = lists[page]; return listPage(page, p, { title: t, emptyTitle: et, emptyText: ex, description }); }
  return homePage();
}
const SORTS = [["recent", "Más recientes"], ["views", "Más vistos"], ["oldest", "Más antiguos"], ["longest", "Más largos"], ["shortest", "Más cortos"], ["leastviews", "Menos vistos"], ["mostwatched", "Más segundos vistos"], ["leastwatched", "Menos segundos vistos"], ["random", "Aleatorio"]];

/* ---------- Estadísticas ---------- */
const statsPage = createStatsPage({ $, api, curRoute, enc, esc, ico, plural, view });

async function randomPage(qs) {
  const mode = qs.get("mode") || localStorage.lt_random_mode || "pure";
  let active = true;
  cleanups.push(() => { active = false; });
  cleanups.push(() => {
    if (!["watch", "random"].includes(curRoute().parts[0])) {
      multiWatch.controller?.stop();
      multiWatch.controller = null;
    }
  });
  if (!multiWatch.controller) view.innerHTML = '<div class="empty"><b>Eligiendo vídeo aleatorio…</b></div>';
  try {
    const params = new URLSearchParams({ mode });
    if (qs.get("exclude")) params.set("exclude", qs.get("exclude"));
    if (topOn()) params.set("top", "1");
    if (unrevOn()) params.set("unrev", "1");
    if (hdOn()) params.set("hd", hdLevel());
    if (ctSel().length) params.set("ct", ctSel().join(","));
    const result = await api("/api/random-video?" + params);
    if (!active) return;
    if (!result.ok) throw new Error(result.error || "No se pudo elegir un vídeo");
    if (!result.id) {
      multiWatch.controller?.stop();
      multiWatch.controller = null;
      view.innerHTML = '<div class="empty"><b>No hay otros vídeos disponibles con estos filtros</b><a class="btn" href="#/random">Volver a intentar</a></div>';
      return;
    }
    location.replace(`#/watch/${result.id}?random=${mode}&selection=${result.guided ? "guided" : "pure"}`);
  } catch (error) {
    if (active) {
      multiWatch.controller?.stop();
      multiWatch.controller = null;
      view.innerHTML = `<div class="empty"><b>${esc(error.message)}</b><a class="btn" href="#/random">Reintentar</a></div>`;
    }
  }
}

function chipsBar(items, active, onPick) {
  const bar = document.createElement("div");
  bar.className = "chips";
  bar.innerHTML = items.map(([k, l]) => `<button class="chip ${k === active ? "on" : ""}" data-k="${k}">${esc(l)}</button>`).join("");
  bar.addEventListener("click", e => { const b = e.target.closest(".chip"); if (!b) return; bar.querySelectorAll(".chip").forEach(c => c.classList.toggle("on", c === b)); onPick(b.dataset.k); });
  return bar;
}

const HOME_CHIPS = [["foryou", "Todos"], ["recent", "Recientes"], ["best", "Mejores videos"], ["no-cheers", "Sin cheers"], ["views", "Más vistos"], ["bits", "Más bits"], ["unseen", "Sin ver"], ["continue", "Continuar viendo"], ["longest", "Más largos"], ["shortest", "Más cortos"], ["leastviews", "Menos vistos"], ["mostwatched", "Más segundos"], ["leastwatched", "Menos segundos"], ["random", "Aleatorio"], ["subs", "Suscripciones"], ["liked", "Me gusta"]];
const HOME_SECS = [["random", "Aleatorios"],["foryou", "Recomendados"], ["recent", "Más recientes"], ["views", "Más vistos"]];
async function updateNoCheersCount(bar, channel) {
  const params = new URLSearchParams({ list: "no-cheers", limit: 1 });
  if (channel) params.set("channel", channel);
  if (compatibleOn()) params.set("compatible", "1");
  try {
    const r = await fetch("/api/videos?" + params).then(x => x.json());
    const chip = bar.querySelector('[data-k="no-cheers"]');
    if (chip && bar.isConnected) chip.textContent = `Sin cheers (${r.total})`;
  } catch (e) {
    console.error("No se pudo actualizar el contador de vídeos sin Cheers:", e);
  }
}
function homeFilterParams(k) {
  if (k === "no-cheers") return { list: "no-cheers", sort: "random" };
  if (k === "continue") return { list: "continue" };
  if (k === "subs") return { list: "subs", sort: "recent" };
  if (k === "liked") return { list: "liked" };
  return { sort: k };
}
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
async function homeSections(body) {
  body.addEventListener("click", e => {
    const a = e.target.closest(".card a[href^='#/watch/']");
    if (!a) return;
    const sec = a.closest(".sec");
    sessionStorage.lt_origin = sec ? "Inicio · " + (ORIGIN_SORTS[sec.dataset.sort] || "") : "Continúa viendo";
  });
  body.insertAdjacentHTML("beforeend", HOME_SECS.map(([k]) => `<div class="sec" data-sort="${k}"></div>`).join(""));
  const cont = await api("/api/videos?list=continue&limit=12");
  if (cont.items.length) body.insertAdjacentHTML("afterbegin", `<div class="sechead"><span class="secbar"></span><h2>Continúa viendo</h2><a class="secall" href="#/continue">Ver todo</a></div><div class="shelf">${cont.items.map(v => card(v)).join("")}</div>`);
  await Promise.all(HOME_SECS.map(async ([k, title]) => {
    const r = await api("/api/videos?" + new URLSearchParams({ sort: k, seed: SEED, limit: 12 }));
    const sec = body.querySelector(`.sec[data-sort="${k}"]`);
    if (!sec) return;
    sec.innerHTML = r.items.length ? `<div class="sechead"><span class="secbar"></span><h2>${title}</h2></div><div class="grid">${r.items.map(v => card(v)).join("")}</div>` : "";
  }));
  if (hdOn() && body.isConnected && !body.querySelector(".card")) {
    body.insertAdjacentHTML("beforeend", `<div class="empty"><b>No hay vídeos de ${hdName()} o superior con los filtros actuales</b>Los vídeos sin resolución conocida se ocultan.</div>`);
  }
}

function homePage() {
  view.innerHTML = "";
  const body = document.createElement("div");
  body.className = "page";
  const draw = async k => {
    body.innerHTML = "";
    if (k === "random" || k === "no-cheers" || k === "best") SEED = Math.floor(Math.random() * 1e6);
    if (k === "foryou") return homeSections(body);
    const params = homeFilterParams(k);
    const holder = document.createElement("div");
    body.append(holder);
    mountList(holder, params, { emptyTitle: "Nada por aquí", emptyText: k === "subs" ? "Suscríbete a algún canal para ver sus novedades." : "No hay vídeos que mostrar." });
  };
  const chips = chipsBar(HOME_CHIPS, "foryou", draw);
  view.append(chips, body);
  updateNoCheersCount(chips);
  draw("foryou");
  status();
}

function listPage(key, params, o) {
  view.innerHTML = "";
  const body = document.createElement("div");
  body.className = "page";
  const head = `<div class="h2">${esc(o.title)}</div>${o.description ? `<div class="sub">${esc(o.description)}</div>` : ""}`;
  const draw = k => {
    body.innerHTML = head;
    const holder = document.createElement("div");
    body.append(holder);
    mountList(holder, k ? { ...params, sort: k } : params, o);
  };
  if (o.chips) view.append(chipsBar(o.chips, params.sort, draw));
  view.append(body);
  draw(o.chips ? params.sort : null);
}

const iconsPage = () => iconsPageModule({ $, api, cleanups, enc, esc, post, toast, view });

const duplicatesPage = () => duplicatesPageModule({ $, ago, api, cleanups, esc, fmtSize, post, toast, view });

function subBtn(name, big) {
  const on = S.subs.has(name);
  return `<button class="btn ${on ? "" : "primary"}" data-sub="${esc(name)}">${on ? "Suscrito ✓" : "Suscribirse"}</button>`;
}
const hideLabel = name => S.hidden && S.hidden.has(name) ? "Mostrar canal" : "Ocultar canal";
function hideBtn(name) { return `<button class="btn" data-hide="${esc(name)}" title="Ocultar canal: no saldrá nunca en recomendados">${ico("hide")}<span>${hideLabel(name)}</span></button>`; }
async function toggleHide(name) {
  const r = await post("/api/hide", { channel: name });
  await loadChannels();
  document.querySelectorAll(`[data-hide="${CSS.escape(name)}"] span`).forEach(s => s.textContent = hideLabel(name));
  toast(r.hidden ? `Canal «${name}» oculto: no aparecerá en recomendados` : `Canal «${name}» visible de nuevo`);
  if (curRoute().parts[0] === "" ) route();
}
const channelPage = (name, qs) => channelPageModule(name, qs, {
  $, HOME_CHIPS, S, api, avImg, avStyle, chipsBar, cleanups, compatibleOn, ctSel, esc, fmtViews, getSeed: () => SEED, hdLevel, hideBtn, homeFilterParams, hue, ico, ini, loadChannels, mountList, nextPlaylistSerial: () => ++playlistSerial, originLabel, plural, startPlaylist, subBtn, toast, topOn, unrevOn, updateNoCheersCount, view
});
const channelsPage = () => channelsPageModule({ $, S, avImg, avStyle, chipsBar, enc, esc, fmtDur, ico, ini, loadChannels, plural, subBtn, view });
const subsPage = () => subsPageModule({ S, avImg, avStyle, enc, esc, ini, mountList, view });

/* ---------- Acciones globales ---------- */
const pm = $("#popmenu");
let menuTrigger;
function hideMenu() { pm.style.display = "none"; }
function removeVideoCards(id) {
  document.querySelectorAll(`[data-id="${CSS.escape(id)}"]`).forEach(videoCard => {
    const grid = videoCard.closest(".grid");
    videoCard.remove();
    if (grid) grid.dispatchEvent(new Event("localtube:video-deleted"));
  });
}
document.addEventListener("click", async e => {
  const filteredDelete = e.target.closest("[data-filtered-delete]");
  if (filteredDelete) {
    e.preventDefault(); e.stopPropagation();
    const v = VC[filteredDelete.dataset.filteredDelete];
    if (!v) { toast("⚠ Vídeo no encontrado"); return; }
    filteredDelete.disabled = true;
    try {
      if (await deleteVideo(v, { askConfirmation: false })) removeVideoCards(v.id);
      else filteredDelete.disabled = false;
    } catch (error) {
      console.error("No se pudo borrar el vídeo:", error);
      toast("⚠ No se pudo borrar el vídeo: " + error.message);
      filteredDelete.disabled = false;
    }
    return;
  }
  const saveVideo = e.target.closest("[data-playlist-video]");
  const saveChannel = e.target.closest("[data-playlist-channel]");
  if (saveVideo || saveChannel) {
    e.preventDefault(); e.stopPropagation();
    if (saveVideo) {
      const videoId = saveVideo.dataset.playlistVideo;
      openAddPlaylist({ videoId, title: VC[videoId]?.title }, saveVideo);
    } else openAddPlaylist({ channel: saveChannel.dataset.playlistChannel }, saveChannel);
    return;
  }
  const sub = e.target.closest("[data-sub]");
  const hb = e.target.closest("[data-hide]");
  if (hb) { e.preventDefault(); e.stopPropagation(); toggleHide(hb.dataset.hide); return; }
  if (sub) {
    e.preventDefault(); e.stopPropagation();
    await post("/api/sub", { channel: sub.dataset.sub });
    await loadChannels();
    document.querySelectorAll(`[data-sub="${CSS.escape(sub.dataset.sub)}"]`).forEach(b => { const on = S.subs.has(sub.dataset.sub); b.textContent = on ? "Suscrito ✓" : "Suscribirse"; b.classList.toggle("primary", !on); });
    return;
  }
  const km = e.target.closest("[data-menu]");
  if (km) {
    e.preventDefault(); e.stopPropagation();
    menuTrigger = km;
    const v = VC[km.dataset.menu];
    const rect = km.getBoundingClientRect();
    pm.innerHTML = `<div data-act="playlist">${ico("save")}Añadir a una lista</div>
      <div data-act="later">${ico("later")}${v.later ? "Quitar de Ver más tarde" : "Guardar en Ver más tarde"}</div>
      <div data-act="seen">${ico("check")}${v.completed ? "Marcar como no visto" : "Marcar como visto"}</div>
      <div data-act="chan">${ico("chan")}Ir al canal</div><div data-act="hide">${ico("hide")}${hideLabel(v.channel)} «${esc(v.channel)}»</div><div data-act="copy">${ico("share")}Copiar enlace</div>
      <div data-act="top">★ ${isTop(v) ? "Quitar TOP del nombre" : "Poner TOP al nombre"}</div><div data-act="del">🗑 Borrar archivo</div>`;
    pm.dataset.id = v.id;
    pm.style.display = "block";
    pm.style.left = Math.max(0, Math.min(rect.left, innerWidth - pm.offsetWidth - 8)) + "px";
    pm.style.top = Math.max(0, Math.min(rect.bottom, innerHeight - pm.offsetHeight - 8)) + "px";
    return;
  }
  const act = e.target.closest("[data-act]");
  if (act && pm.contains(act)) {
    const v = VC[pm.dataset.id];
    hideMenu();
    if (act.dataset.act === "playlist") openAddPlaylist({ videoId: v.id, title: v.title }, menuTrigger);
    if (act.dataset.act === "later") { const r = await post("/api/later", { id: v.id }); Object.assign(v, r.video); toast(r.video.later ? "Guardado en Ver más tarde" : "Quitado de Ver más tarde"); if (curRoute().parts[0] === "later") route(); }
    if (act.dataset.act === "seen") { const r = await post("/api/seen", { id: v.id, v: v.completed ? 0 : 1 }); Object.assign(v, r.video); toast(r.video.completed ? "Marcado como visto" : "Marcado como no visto"); }
    if (act.dataset.act === "chan") location.hash = "#/channel/" + enc(v.channel);
    if (act.dataset.act === "hide") toggleHide(v.channel);
    if (act.dataset.act === "top") { if (await topVideo(v)) route(); }
    if (act.dataset.act === "del") { if (await deleteVideo(v)) removeVideoCards(v.id); }
    if (act.dataset.act === "copy") { navigator.clipboard?.writeText(location.origin + "/#/watch/" + v.id); toast("Enlace copiado"); }
    return;
  }
  hideMenu();
});
document.addEventListener("scroll", hideMenu, true);

$("#menuBtn").onclick = () => { if (document.body.classList.contains("watch") || innerWidth <= 800) document.body.classList.toggle("sideopen"); else document.body.classList.toggle("mini"); };
$("#backdrop").onclick = () => document.body.classList.remove("sideopen");
$("#statusBtn").onclick = async () => {
  try {
    const r = await api("/api/status");
    toast(`LocalTube · ${r.count || 0} vídeos · ${r.scanning ? "escaneando carpetas" : "biblioteca al día"}`);
  } catch (error) {
    toast("No se pudo consultar el estado: " + error.message);
  }
};

/* ---------- Vista previa al pasar el ratón ---------- */
let prevT, prevEl;
function stopPreview() { clearTimeout(prevT); if (prevEl) { prevEl.pause(); prevEl.removeAttribute("src"); prevEl.load(); prevEl.remove(); prevEl = null; } }
if (matchMedia("(hover: hover) and (pointer: fine)").matches) document.addEventListener("mouseover", e => {
  const card0 = e.target.closest(".card");
  const th = card0 ? card0.querySelector("[data-prev]") : null;
  if (!th || (e.relatedTarget && card0.contains(e.relatedTarget)) || th.closest(".rel")) return;
  const v = VC[th.dataset.prev];
  if (!v || prevEl?.parentNode === th) return;
  stopPreview();
  prevT = setTimeout(() => {
    const el = document.createElement("video");
    el.muted = true; el.loop = true; el.playsInline = true; el.preload = "auto"; el.style.opacity = 0;
    const at = Math.max(0, Math.floor((v.duration || 0) * 0.3));
    const viaTranscode = () => { el.onerror = null; el.src = `/transcode/${v.id}?t=${at}&pv=1`; el.play().catch(() => { }); };
    if (v.transcode) viaTranscode();
    else {
      el.src = "/stream/" + v.id;
      el.onerror = viaTranscode;
      el.addEventListener("loadedmetadata", () => { if (isFinite(el.duration)) el.currentTime = el.duration * 0.3; }, { once: true });
    }
    el.addEventListener("playing", () => el.style.opacity = 1);
    th.appendChild(el);
    el.play().catch(() => { });
    prevEl = el;
  }, 500);
});
document.addEventListener("mouseout", e => { const c = e.target.closest(".card"); if (c && !c.contains(e.relatedTarget)) stopPreview(); });

/* ---------- Búsqueda ---------- */
const si = $("#searchInput"), sg = $("#sugg");
let sgT, sgIdx = -1;
si.addEventListener("input", () => {
  clearTimeout(sgT);
  sgT = setTimeout(async () => {
    const q = si.value.trim();
    if (!q) { sg.style.display = "none"; return; }
    const r = await api("/api/suggest?q=" + enc(q));
    sgIdx = -1;
    sg.innerHTML = r.items.map(t => `<div data-q="${esc(t)}">${ico("search")}<span>${esc(t)}</span></div>`).join("");
    sg.style.display = r.items.length ? "block" : "none";
  }, 150);
});
si.addEventListener("keydown", e => {
  const items = [...sg.children];
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    sgIdx = (sgIdx + (e.key === "ArrowDown" ? 1 : -1) + items.length) % (items.length || 1);
    items.forEach((d, i) => d.classList.toggle("on", i === sgIdx));
    if (items[sgIdx]) si.value = items[sgIdx].dataset.q;
  }
  if (e.key === "Escape") sg.style.display = "none";
});
sg.addEventListener("mousedown", e => { const d = e.target.closest("[data-q]"); if (d) { si.value = d.dataset.q; doSearch(); } });
si.addEventListener("blur", () => setTimeout(() => sg.style.display = "none", 120));
function doSearch() { const q = si.value.trim(); sg.style.display = "none"; if (q) location.hash = "#/search/" + enc(q); }
$("#searchForm").addEventListener("submit", e => { e.preventDefault(); doSearch(); });

/* ---------- Reescaneo ---------- */
async function status(silent) {
  const st = await api("/api/status");
  if (st.scanning) { toast("Indexando carpetas… " + st.count + " vídeos"); setTimeout(() => status(), 2000); }
  else if (!silent && S.lastScanning) { toast("Biblioteca actualizada: " + st.count + " vídeos"); route(); loadChannels(); }
  if (!st.scanning) S.libVersion = st.library_version;
  S.lastScanning = st.scanning;
}
$("#rescanBtn").onclick = async () => { await post("/api/rescan", {}); S.lastScanning = true; toast("Reescaneando carpetas…"); setTimeout(() => status(), 800); };

/* El servidor revisa las carpetas cada poco; al detectar cambios refrescamos sin cortar la reproducción. */
async function watchLibrary() {
  let st;
  try { st = await api("/api/status"); } catch (e) { return; }
  if (!st || st.library_version == null) return;
  if (S.libVersion != null && st.library_version !== S.libVersion && !S.lastScanning) {
    const ch = st.last_changes || {};
    const parts = [ch.added && `${ch.added} nuevos`, ch.moved && `${ch.moved} movidos`, ch.removed && `${ch.removed} quitados`].filter(Boolean);
    toast("Biblioteca actualizada" + (parts.length ? ": " + parts.join(", ") : ""));
    loadChannels();
    const page = curRoute().parts[0] || "";
    const busy = ["watch", "random", "splits", "duplicates", "icons"].includes(page) || window.scrollY > 150 ||
      document.activeElement?.matches("input, textarea, select");
    if (!busy) route();
  }
  S.libVersion = st.library_version;
}
if (!secondaryFrame) { watchLibrary(); setInterval(watchLibrary, 15000); }

/* ---------- Página de reproducción ---------- */
const { multiWatch, splitBlocked, splitExcluded, reserveSplit, releaseSplit, beginSplitVideo, renameMultiWatch, mountMultiWatch } = createMultiWatch({ $, VC, cleanups, curRoute, esc, renameStoredVideo, secondaryFrame, sessionStorage });

const watchPage = (id, qs) => watchPageModule(id, qs, { $, PLAYLIST_PREVIEW_SIZE, RSORTS, getSeed: () => SEED, VC, api, avImg, avStyle, beginSplitVideo, cleanups, compatibleOn, ctSel, enc, esc, fmtDur, fmtSize, fmtViews, fmtWatch, hdLevel, hideBtn, ico, ini, isTop, loadChannels, mountMultiWatch, multiWatch, plural, post, relCard, releaseSplit, renameStoredVideo, reserveSplit, secondaryFrame, sessionStorage, splitBlocked, splitExcluded, subBtn, toast, topOn, topVideo, unrevOn, view });

const timelinePinBtn = $("#timelinePinBtn");
const timelinePinKey = "lt_timeline_pinned";
const smartSeekBtn = $("#smartSeekBtn");
const smartSeekKey = "lt_smart_seek";
function syncTimelinePin() {
  const pinned = localStorage.getItem(timelinePinKey) === "1";
  document.documentElement.classList.toggle("timeline-pinned", pinned);
  timelinePinBtn.setAttribute("aria-pressed", String(pinned));
  timelinePinBtn.title = pinned ? "Desanclar línea de tiempo" : "Anclar línea de tiempo";
}
syncTimelinePin();
function syncSmartSeek() {
  const enabled = localStorage.getItem(smartSeekKey) === "1";
  smartSeekBtn.setAttribute("aria-pressed", String(enabled));
  smartSeekBtn.title = enabled ? "Desactivar salto inteligente (R)" : "Activar salto inteligente (R)";
}
syncSmartSeek();
smartSeekBtn.addEventListener("click", () => {
  localStorage.setItem(smartSeekKey, localStorage.getItem(smartSeekKey) === "1" ? "0" : "1");
  syncSmartSeek();
});
timelinePinBtn.addEventListener("click", () => {
  localStorage.setItem(timelinePinKey, timelinePinBtn.getAttribute("aria-pressed") === "true" ? "0" : "1");
  syncTimelinePin();
});
window.addEventListener("storage", event => {
  if (event.storageArea !== localStorage) return;
  if (event.key === timelinePinKey || event.key === null) syncTimelinePin();
  if (event.key === smartSeekKey || event.key === null) syncSmartSeek();
});

const rndBox = $("#rndMode");
rndBox.checked = localStorage.lt_rnd === "1";
rndBox.onchange = () => { localStorage.lt_rnd = rndBox.checked ? "1" : "0"; toast(rndBox.checked ? "🎲 Modo aleatorio: los vídeos empiezan en un segundo al azar" : "Modo aleatorio desactivado"); };

const cheerBox = $("#cheerMode");
cheerBox.checked = localStorage.lt_cheer_start === "1";
cheerBox.onchange = () => {
  localStorage.lt_cheer_start = cheerBox.checked ? "1" : "0";
  toast(cheerBox.checked ? "🍻 Modo Cheer: los vídeos empiezan en un cheer aleatorio" : "Modo Cheer desactivado");
};

const hdBox = $("#hdMode");
const hdControl = hdBox.closest("label");
function syncHdControl() {
  const level = hdLevel();
  const description = level === "4k"
    ? "Solo vídeos de 4K o superior; pulsa para quitar el filtro"
    : level === "1"
      ? "Solo vídeos de 1080p o superior; pulsa para cambiar a 4K"
      : "Filtro de resolución desactivado; pulsa para mostrar vídeos de 1080p o superior";
  hdBox.checked = level !== "0";
  hdBox.setAttribute("aria-label", description);
  hdControl.title = description + (level !== "0" ? "; se ocultan los de resolución desconocida" : "");
  hdControl.querySelector("span").textContent = hdLabel();
  hdControl.querySelector("svg text").textContent = level === "4k" ? "4K" : "HD";
}
syncHdControl();
hdBox.onchange = () => {
  const level = hdLevel();
  localStorage.lt_hd = level === "0" ? "1" : level === "1" ? "4k" : "0";
  syncHdControl();
  const { parts, qs } = curRoute();
  const activeList = parts[0] === "watch" && qs.has("pl");
  toast(hdOn() ? `Solo vídeos de ${hdName()} o superior` + (activeList ? " · La lista actual no cambia" : "") : "Filtro de resolución desactivado");
  route();
};

const compatibleBox = $("#compatibleMode");
compatibleBox.checked = compatibleOn();
compatibleBox.onchange = () => {
  localStorage.lt_compatible = compatibleBox.checked ? "1" : "0";
  const { parts, qs } = curRoute();
  const activeList = parts[0] === "watch" && qs.has("pl");
  toast(compatibleBox.checked ? "Solo compatibles por extensión" + (activeList ? " · La lista actual no cambia" : "") : "Filtro C+ desactivado");
  route();
};

const topBox = $("#topMode");
topBox.checked = topOn();
topBox.onchange = () => { localStorage.lt_top = topBox.checked ? "1" : "0"; toast(topBox.checked ? "★ Solo vídeos con TOP en el nombre" : "Filtro TOP desactivado"); route(); };

const unrevBox = $("#unrevMode");
unrevBox.checked = unrevOn();
unrevBox.onchange = () => { localStorage.lt_unrev = unrevBox.checked ? "1" : "0"; toast(unrevBox.checked ? "Solo vídeos sin revisar (sin rwd)" : "Filtro Sin revisar desactivado"); route(); };

async function unrevCount() {
  try { const ch = await fetch("/api/channels").then(x => x.json()); const m = new Map(ch.channels.map(c => [c.name, c.unrev])); if (S.channels) { S.channels.forEach(c => { c.unrev = m.get(c.name) || 0; }); renderSide(); } } catch (e) {}
  try {
    const r = await fetch("/api/videos?list=unrev&limit=1").then(x => x.json());
    const label = $("#unrevMode").closest("label");
    $("span", label).textContent = "Sin revisar (" + r.total + ")";
    label.title = "Sin revisar (" + r.total + "): solo vídeos sin rwd en el nombre";
    $("#unrevMode").setAttribute("aria-label", "Sin revisar: " + r.total + " vídeos");
  } catch (e) { console.error("No se pudo actualizar el contador de vídeos sin revisar:", e); }
}
window.addEventListener("hashchange", unrevCount);

const ctBtn = $("#ctBtn"), ctPop = $("#ctPop");
function ctLabel() { const n = ctSel().length; ctBtn.innerHTML = `${ico("cheer")} Cheers${n ? " (" + n + ")" : ""}`; ctBtn.classList.toggle("on", n > 0); ctBtn.setAttribute("aria-pressed", n > 0); }
ctLabel();
ctBtn.onclick = async e => {
  e.stopPropagation();
  if (!ctPop.hidden) { ctPop.hidden = true; return; }
  const r = await fetch("/api/ctypes").then(x => x.json());
  const sel = ctSel();
  ctPop.innerHTML = r.ctypes.length ? r.ctypes.map((t, i) => `<label><input type="checkbox" value="${t.id}" ${sel.includes(t.id) ? "checked" : ""}><kbd style="background:${t.color || "#3ddc84"};color:#000">${i}</kbd>${esc(t.name)}<small class="ctn" data-n="${t.id}"></small></label>`).join("") + `<div class="ctsum" id="ctSum"></div><div class="ctauto"><label title="Elegir Cheers de la lista de reproducción actual"><input type="checkbox" id="ctAuto" ${localStorage.lt_cauto === "1" ? "checked" : ""}>Cambiar solo cada</label><input type="number" id="ctSec" min="2" max="3600" value="${parseInt(localStorage.lt_csec, 10) || 20}"><span>s</span></div><button class="btn" id="ctClear">Quitar filtro</button>` : `<div class="ctempty">Aún no hay tipos. Pulsa C en un vídeo para crearlos.</div>`;
  ctPop.hidden = false;
  ctStats();
};
async function ctStats() {
  const ids = [...ctPop.querySelectorAll("input[value]:checked")].map(i => i.value).join(",");
  let r; try { r = await api("/api/ctstats?ct=" + ids); } catch (e) { return; }
  ctPop.querySelectorAll(".ctn").forEach(s => { const x = r.types[s.dataset.n]; s.textContent = x ? `${x.cheers} cheers \u00b7 ${x.videos} v\u00eddeos` : "0"; });
  const sum = $("#ctSum"); if (!sum) return;
  const s = r.sel;
  sum.innerHTML = !s ? "" : ids.includes(",")
    ? `<b>${s.any}</b> v\u00eddeos con alguno \u00b7 <b>${s.all}</b> con todos \u00b7 ${s.cheers} cheers`
    : `<b>${s.any}</b> v\u00eddeos \u00b7 ${s.cheers} cheers`;
}
ctPop.addEventListener("change", e => {
  if (e.target.id === "ctAuto") { localStorage.lt_cauto = e.target.checked ? "1" : "0"; toast(e.target.checked ? "\u{1F37B} Cambio autom\u00e1tico de cheers activado" : "Cambio autom\u00e1tico desactivado"); return; }
  if (e.target.id === "ctSec") { localStorage.lt_csec = Math.max(2, Math.min(3600, parseInt(e.target.value, 10) || 20)); return; }
  localStorage.lt_ct = [...ctPop.querySelectorAll("input[value]:checked")].map(i => i.value).join(",");
  ctLabel(); ctStats(); route();
});
ctPop.addEventListener("click", e => {
  e.stopPropagation();
  if (e.target.id === "ctClear") { localStorage.lt_ct = ""; ctPop.querySelectorAll("input[value]").forEach(i => i.checked = false); ctLabel(); ctStats(); ctPop.hidden = true; route(); }
});
document.addEventListener("click", () => { ctPop.hidden = true; });
unrevCount();
window.addEventListener("hashchange", route);
loadChannels().then(route);


/* ---------- Splits (solo canal tnsnames) ---------- */
const splitsPage = () => splitsPageModule({ $, api, cleanups, compatibleOn, esc, hdLabel, hdLevel, hdOn, ico, post, toast, topOn, unrevOn, view });
})();

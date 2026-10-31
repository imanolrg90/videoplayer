import { renderWatchMarkup } from "./watch-markup.js";
import { openCheerEditor } from "./cheer-editor.js";
import { mountChannelAssociations } from "./channel-associations.js";
import { mountFrameCapture } from "./frame-capture.js";
import { startAutomaticCheers } from "./cheer-auto.js";
import { createWatchShortcuts } from "./watch-shortcuts.js";

export async function watchPage(id, qs, {
  $, PLAYLIST_PREVIEW_SIZE, RSORTS, getSeed, VC, api, avImg, avStyle,
  beginSplitVideo, cleanups, ctSel, enc, esc, fmtDur, fmtSize, fmtViews, fmtWatch,
  hideBtn, ico, ini, isTop, loadChannels, mountMultiWatch, multiWatch, plural,
  post, relCard, releaseSplit, renameStoredVideo, reserveSplit, secondaryFrame,
  sessionStorage, splitBlocked, splitExcluded, subBtn, toast, topOn, topVideo,
  unrevOn, view,
}) {
  let active = true;
  cleanups.push(() => { active = false; });
  beginSplitVideo(id);
  const rsort0 = localStorage.lt_rsort || "";
  const seed0 = rsort0 === "random" ? Math.random().toString(36).slice(2) : getSeed();
  let d;
  try { d = await api(`/api/video/${id}?seed=${seed0}${rsort0 ? "&rsort=" + rsort0 : ""}`); }
  catch (error) { releaseSplit(id); throw error; }
  if (!active) { releaseSplit(id); return; }
  if (d.error) {
    releaseSplit(id);
    multiWatch.controller?.stop();
    multiWatch.controller = null;
    view.innerHTML = `<div class="empty"><b>Este vídeo no está disponible</b>Puede que se haya movido o borrado.</div>`;
    return;
  }
  if (!/rwd/i.test(d.video.path.split(/[\\/]/).pop())) {
    let rr;
    try { rr = await post("/api/reviewed", { id: d.video.id }); }
    catch (error) { releaseSplit(id); throw error; }
    if (rr.ok && rr.changed) {
      const o = d.video.id, n = rr.new_id;
      if (!secondaryFrame && multiWatch.pendingMain === o) multiWatch.pendingMain = n;
      try {
        renameStoredVideo(sessionStorage, "lt_pl", o, n);
        renameStoredVideo(sessionStorage, "lt_side", o, n);
      } catch (error) {
        releaseSplit(n);
        console.error("No se pudo actualizar la lista tras renombrar el vídeo:", error);
        toast("⚠ No se pudo actualizar la lista de reproducción");
        return;
      }
      if (!active) { releaseSplit(n); return; }
      const q0 = qs.toString();
      location.replace("#/watch/" + n + (q0 ? "?" + q0 : ""));
      return;
    }
    if (!active) { releaseSplit(id); return; }
  }
  const v = d.video, chan = d.channel;
  const randomMode = qs.get("random");
  const randomSelection = qs.get("selection");
  const randomSuffix = randomMode ? "&random=" + enc(randomMode) +
    (randomSelection ? "&selection=" + enc(randomSelection) : "") : "";
  const sideKey = rsort0 + "|" + localStorage.lt_top + "|" + localStorage.lt_unrev + "|" + localStorage.lt_ct;
  const plq = qs.get("pl") ? JSON.parse(sessionStorage.lt_pl || "null") : null;
  let rel = d.related;
  if (plq?.channel) {
    if (v.id !== id) plq.items.forEach(item => { if (item.id === id) item.id = v.id; });
    const index = plq.items.findIndex(item => item.id === v.id);
    if (index < 0) {
      releaseSplit(id);
      multiWatch.controller?.stop();
      multiWatch.controller = null;
      console.error("El vídeo no pertenece a la lista del canal:", v.id);
      view.innerHTML = '<div class="empty"><b>Este vídeo no pertenece a la lista actual</b>Vuelve al canal para iniciar otra lista.</div>';
      return;
    }
    if (plq.i !== index) plq.i = index;
    sessionStorage.lt_pl = JSON.stringify(plq);
  }
  if (secondaryFrame) {
    const onPrimaryRename = e => {
      const { oldId, newId } = e.detail;
      [...(plq?.items || []), ...rel].forEach(item => { if (item.id === oldId) item.id = newId; });
    };
    window.addEventListener("primary-renamed", onPrimaryRename);
    cleanups.push(() => window.removeEventListener("primary-renamed", onPrimaryRename));
  } else if (plq?.channel) {
    const frame = $("iframe[data-secondary-watch]", view);
    if (frame) {
      const onSecondaryRename = e => {
        const { oldId, newId } = e.detail;
        [...plq.items, ...rel].forEach(item => { if (item.id === oldId) item.id = newId; });
        try { sessionStorage.lt_pl = JSON.stringify(plq); }
        catch (error) {
          console.error("No se pudo actualizar la lista tras renombrar el vídeo:", error);
          toast("⚠ No se pudo actualizar la lista de reproducción");
        }
      };
      frame.addEventListener("secondary-renamed", onSecondaryRename);
      cleanups.push(() => frame.removeEventListener("secondary-renamed", onSecondaryRename));
    }
  }
  const fromSide = sessionStorage.lt_fs === "1";
  sessionStorage.lt_fs = "";
  if (plq?.channel) {
    rel = [];
    const previewIds = () => plq.items.slice(plq.i + 1, plq.i + 1 + PLAYLIST_PREVIEW_SIZE).map(item => item.id);
    try {
      while (true) {
        const ids = previewIds();
        if (!ids.length) break;
        const result = await post("/api/playlist-video-cards", { ids });
        if (!active) { releaseSplit(id); return; }
        const currentIds = previewIds();
        if (ids.length !== currentIds.length || ids.some((item, index) => item !== currentIds[index])) continue;
        if (!result.ok || !Array.isArray(result.items) || result.items.length !== ids.length ||
            result.items.some((item, index) => item.id !== ids[index])) {
          throw new Error(result.error || "Respuesta de la lista no válida");
        }
        rel = result.items;
        break;
      }
      sessionStorage.lt_side = JSON.stringify({ key: "pl", items: [v, ...rel] });
    } catch (error) {
      console.error("No se pudieron cargar los vídeos de la lista:", error);
      if (active) toast("⚠ " + error.message);
    }
    if (!active) { releaseSplit(id); return; }
  } else {
    try {
      const sd = JSON.parse(sessionStorage.lt_side || "null");
      const useKey = qs.get("pl") && sd && sd.key === "pl" ? "pl" : sideKey;
      const ix = sd && sd.key === useKey ? sd.items.findIndex(x => x.id === v.id) : -1;
      if (useKey === "pl" && ix >= 0) rel = sd.items.slice(ix + 1);
      else if (fromSide && ix >= 0 && rsort0 !== "random" && sd.items.length - ix > 8) rel = sd.items.slice(ix + 1);
    } catch (e) {}
    try { const sd0 = JSON.parse(sessionStorage.lt_side || "null"); if (!(qs.get("pl") && sd0 && sd0.key === "pl")) sessionStorage.lt_side = JSON.stringify({ key: sideKey, items: [v, ...rel] }); } catch (e) {}
  }
  VC[v.id] = v;
  document.title = v.title + " - LocalTube";
  const date = new Date(v.mtime * 1000).toLocaleDateString("es", { day: "numeric", month: "long", year: "numeric" });
  let moments = d.moments || [];
  let cheers = d.cheers || [];
  let ctypes = d.ctypes || [];
  const ctName = id => (ctypes.find(t => t.id === id) || {}).name || "";
  const ctColor = id => (ctypes.find(t => t.id === id) || {}).color || "#3ddc84";
  let heat = d.heat || [];
  const auto0 = localStorage.lt_auto !== "0";
  if (localStorage.lt_theater === "1") document.body.classList.add("theater");
  const watchMarkup = renderWatchMarkup({
    v, chan, auto0, randomMode, randomSelection, date, rel, rsort0, RSORTS, ico,
    esc, enc, avStyle, ini, avImg, plural, subBtn, isTop, hideBtn, fmtViews,
    fmtWatch, fmtSize, relCard,
  });

  if (multiWatch.controller && $("#watchVideos", view)) {
    // Mantener conectado el iframe evita reiniciar su documento y su reproducción.
    const template = document.createElement("template");
    template.innerHTML = watchMarkup;
    $(".primary-panel", view).replaceWith($(".primary-panel", template.content));
    $(".watch-side", view).replaceWith($(".watch-side", template.content));
  } else {
    view.innerHTML = watchMarkup;
  }

  const el = $("#vid"), pl = $("#player"), spin = $("#spin"), endcard = $("#endcard");
  let alive = true, offset = 0, transcode = v.transcode, dur = v.duration, counted = false, nextTimer, idleT, clickT;
  document.querySelectorAll("[data-random-mode]").forEach(button => {
    button.onclick = () => {
      localStorage.lt_random_mode = button.dataset.randomMode;
      location.hash = `#/random?mode=${button.dataset.randomMode}&exclude=${v.id}`;
    };
  });
  const cheerStart = !qs.get("t") && localStorage.lt_cheer_start === "1" && cheers.length
    ? cheers[Math.floor(Math.random() * cheers.length)] : null;
  const ctHit = !qs.get("t") && ctSel().length ? cheers.find(c => ctSel().includes(c.type)) : null;
  const rndOn = localStorage.lt_rnd === "1" && !qs.get("t") && !cheerStart && !ctHit;
  const rndMoment = rndOn && moments.length ? moments[Math.floor(Math.random() * moments.length)] : null;
  let startAt = qs.get("t") ? +qs.get("t") : cheerStart ? Math.max(0, cheerStart.t) : ctHit ? Math.max(0, ctHit.t) : rndMoment ? Math.max(0, Math.floor(rndMoment.t) - 2) : rndOn ? (dur > 30 ? Math.floor(dur * (0.05 + Math.random() * 0.85)) : 0) : (v.progress > 5 && !v.completed ? v.progress : 0);
  let pendingRnd = rndOn && !rndMoment && !(dur > 30);
  let plOff = false;
  const markNow = () => { const f = $("#relList .rel"); if (f) f.classList.add("now"); };
  markNow();
  $("#relList").addEventListener("click", e => {
    const a = e.target.closest("a[href^='#/watch/']"); if (!a) return;
    sessionStorage.lt_fs = "1";
    if (!plq || plOff) return;
    const id2 = a.getAttribute("href").slice(8), ix = plq.items.findIndex(x => x.id === id2);
    if (ix < 0) return;
    e.preventDefault(); plq.i = ix; sessionStorage.lt_pl = JSON.stringify(plq);
    location.hash = `#/watch/${id2}?pl=1`;
  });
  const splitVideos = new Map([
    ...(JSON.parse(sessionStorage.lt_side || "null")?.items || []), v, ...rel,
  ].map(item => [item.id, item]));
  const splitItems = plq ? plq.items.map(item => ({ ...splitVideos.get(item.id), ...item })) : [v, ...rel];
  const split = mountMultiWatch(v, splitItems,
    plq ? plq.splitKey || "pl:" + sessionStorage.lt_origin : sideKey + ":" + (sessionStorage.lt_origin || ""),
    (oldId, newId) => {
      [...(plq?.items || []), ...rel].forEach(item => { if (item.id === oldId) item.id = newId; });
      if (plq) sessionStorage.lt_pl = JSON.stringify(plq);
      const side = JSON.parse(sessionStorage.lt_side || "null");
      if (side) {
        side.items.forEach(item => { if (item.id === oldId) item.id = newId; });
        sessionStorage.lt_side = JSON.stringify(side);
      }
      if (v.id === oldId) location.hash = `#/watch/${newId}?t=${cur()}${plq ? "&pl=1" : ""}${randomSuffix}`;
    },
    deletedId => {
      rel = rel.filter(item => item.id !== deletedId);
      next = freeNext();
      if (plq) {
        const index = plq.items.findIndex(item => item.id === deletedId);
        if (index >= 0) {
          plq.items.splice(index, 1);
          if (index < plq.i) plq.i--;
        }
        sessionStorage.lt_pl = JSON.stringify(plq);
      }
      const side = JSON.parse(sessionStorage.lt_side || "null");
      if (side) {
        side.items = side.items.filter(item => item.id !== deletedId);
        sessionStorage.lt_side = JSON.stringify(side);
      }
      $(`#relList [data-id="${deletedId}"]`)?.remove();
      if (v.id === deletedId) {
        alive = false;
        const item = plq ? plq.items[Math.min(plq.i, plq.items.length - 1)] : next;
        if (plq && item) { plq.i = Math.min(plq.i, plq.items.length - 1); sessionStorage.lt_pl = JSON.stringify(plq); }
        location.hash = item ? `#/watch/${item.id}${plq ? "?pl=1" : ""}` : "#/";
      }
    }, plq);
  let plDone = false;
  const setSideTitle = () => {
    const sortName = (RSORTS.find(([k]) => k === (localStorage.lt_rsort || "")) || RSORTS[0])[1];
    const origin = sessionStorage.lt_origin;
    const fromList = plq && !plOff;
    $("#relTitle").textContent = fromList
      ? `A continuación · Lista: ${origin || "reproducción"} (${plq.i + 1} de ${plq.items.length})`
      : origin && !userSorted ? `A continuación · Viene de: ${origin}` : `A continuación · ${sortName}`;
  };
  let userSorted = false;
  setSideTitle();
  const plFree = from => {
    for (let i = from; i < plq.items.length; i++) if (!splitBlocked(plq.items[i].id)) return i;
    return -1;
  };
  const plNext = () => {
    if (!plq || plDone || plOff) return false;
    plDone = true;
    const i = plFree(plq.i + 1);
    if (i < 0) { toast("Fin de la lista"); return false; }
    plq.i = i;
    sessionStorage.lt_pl = JSON.stringify(plq);
    const m = plq.items[plq.i];
    location.hash = `#/watch/${m.id}?${m.t ? "t=" + m.t + "&" : ""}pl=1`;
    return true;
  };
  const goNext = () => {
    if (randomMode) { location.hash = `#/random?mode=${enc(randomMode)}&exclude=${v.id}`; return; }
    if (secondaryFrame && plq) { plNext(); return; }
    if (plq && !plOff && (plNext() || plq.stopAtEnd)) return;
    next = freeNext();
    if (next) sessionStorage.lt_fs = "1";
    if (next) location.hash = "#/watch/" + next.id;
  };
  const cur = () => offset + (el.currentTime || 0);
  const total = () => dur > 0 ? dur : (isFinite(el.duration) ? offset + el.duration : 0);
  const notifySecondary = () => {
    if (!secondaryFrame) return;
    secondaryFrame.dispatchEvent(new CustomEvent("secondary-state", {
      detail: { id: v.id, title: v.title, index: plq?.i ?? -1, t: cur(), paused: el.paused },
    }));
  };
  el.addEventListener("timeupdate", notifySecondary);
  el.addEventListener("play", notifySecondary);
  el.addEventListener("pause", notifySecondary);
  notifySecondary();
  const freeNext = () => rel.find(item => !splitBlocked(item.id));
  let next = freeNext();
  $("#relSort").onchange = async e => {
    localStorage.lt_rsort = e.target.value;
    userSorted = true;
    const r = await api(`/api/video/${v.id}?seed=${getSeed()}${e.target.value ? "&rsort=" + e.target.value : ""}`);
    if (!alive || !r.related) return;
    rel = r.related;
    next = freeNext();
    split.setItems([v, ...r.related], e.target.value + "|" + localStorage.lt_top + "|" + localStorage.lt_unrev + "|" + localStorage.lt_ct + ":" + (sessionStorage.lt_origin || ""));
    try { sessionStorage.lt_side = JSON.stringify({ key: e.target.value + "|" + localStorage.lt_top + "|" + localStorage.lt_unrev + "|" + localStorage.lt_ct, items: [v, ...r.related] }); } catch (e2) {}
    plOff = true;
    $("#relList").innerHTML = [v, ...r.related].map(relCard).join("");
    $("#relCount").textContent = "(" + (r.related.length + 1) + ")";
    setSideTitle();
    markNow();
    $(".watch-side").scrollTop = 0;
  };

  function load(t, paused = false) {
    clearInterval(nextTimer); endcard.style.display = "none";
    if (transcode) { offset = t; el.src = `/transcode/${v.id}?t=${Math.floor(t)}`; }
    else { offset = 0; el.src = `/stream/${v.id}`; if (t > 0) el.addEventListener("loadedmetadata", () => { try { el.currentTime = t; } catch (e) { } }, { once: true }); }
    if (!paused) {
      el.play().catch(error => {
        if (secondaryFrame && error.name !== "AbortError") {
          console.error("Reproducción secundaria:", error);
          toast("Pulsa Reproducir para iniciar el secundario");
        }
      });
    }
  }
  function fallback() {
    if (transcode) return;
    transcode = true;
    toast("Formato no compatible con el navegador: convirtiendo al vuelo…");
    load(Math.max(cur(), startAt));
  }
  function seek(t) {
    t = Math.max(0, total() ? Math.min(t, total() - 0.1) : t);
    startAt = t;
    if (transcode) load(t); else el.currentTime = t;
    ui();
  }
  const tgl = () => el.paused ? el.play().catch(() => { }) : el.pause();
  function drawMont(tot) {
    const box = $("#mont");
    const N = 100, sg = 3, a = new Array(N + 1).fill(0);
    if (heat.length) {
      for (let i = 0; i < N; i++) for (let j = -2; j <= 2; j++) { const k = i + j; if (k >= 0 && k < N) a[i] += heat[k] * Math.exp(-(j * j) / 2); }
      a[N] = a[N - 1];
    } else {
      if (!tot || !moments.length) { box.innerHTML = ""; return; }
      for (const m of moments) { const c = m.t / tot * N; for (let i = 0; i <= N; i++) a[i] += Math.exp(-((i - c) ** 2) / (2 * sg * sg)); }
    }
    const mx = Math.max(...a) || 1, H = 100;
    const y = i => (H - (a[i] / mx) * (H - 8) - 2).toFixed(1);
    let d = `M0,${H} L0,${y(0)}`;
    for (let i = 1; i <= N; i++) { const x0 = (i - 1), x1 = i, cx = (x0 + x1) / 2; d += ` C${cx},${y(i - 1)} ${cx},${y(i)} ${x1},${y(i)}`; }
    d += ` L${N},${H} Z`;
    box.innerHTML = `<svg viewBox="0 0 ${N} ${H}" preserveAspectRatio="none"><path d="${d}"/></svg>`;
  }
  function drawMoments() {
    const tot = total();
    $("#ticks").innerHTML = tot ? moments.map(m => `<i style="left:${Math.min(100, m.t / tot * 100)}%"></i>`).join("") : "";
    drawMont(tot);
    $("#ticks").innerHTML += tot ? cheers.map(m => `<i class="ch" style="left:${Math.min(100, m.t / tot * 100)}%;background:${ctColor(m.type)}"></i>${ctName(m.type) ? `<span class="cl" style="left:${Math.min(100, m.t / tot * 100)}%;color:${ctColor(m.type)}">${esc(ctName(m.type))}</span>` : ""}`).join("") : "";
    $("#cheerRow").innerHTML = cheers.length ? `<b>\u{1F37B} Cheers</b>` + cheers.map(m => `<button class="mchip" data-t="${m.t}" style="border-left:4px solid ${ctColor(m.type)}">${ctName(m.type) ? esc(ctName(m.type)) + " \u00b7 " : ""}${fmtDur(m.t)}<span class="x" data-cid="${m.id}" title="Quitar">\u00d7</span></button>`).join("") : "";
    $("#cheerN").textContent = cheers.length || "";
    $("#momRow").innerHTML = moments.length ? `<b>🔥 Momentos</b>` + moments.map(m => `<button class="mchip" data-t="${m.t}">${fmtDur(m.t)}<span class="x" data-hid="${m.id}" title="Quitar">×</span></button>`).join("") : "";
    $("#hypeN").textContent = moments.length || "";
  }
  $("#momRow").addEventListener("click", async e => {
    const x = e.target.closest("[data-hid]");
    if (x) { const r = await post("/api/hype_del", { id: v.id, hid: +x.dataset.hid }); moments = r.moments; return drawMoments(); }
    const b = e.target.closest("[data-t]");
    if (b) seek(+b.dataset.t);
  });
  $("#cheerRow").addEventListener("click", async e => {
    const x = e.target.closest("[data-cid]");
    if (x) { const r = await post("/api/cheer_del", { id: v.id, hid: +x.dataset.cid }); cheers = r.cheers; return drawMoments(); }
    const b = e.target.closest("[data-t]");
    if (b) seek(+b.dataset.t);
  });
  async function cheer() {
    const t = cur();
    if (!(t >= 0)) return;
    const r = await post("/api/cheer", { id: v.id, t });
    cheers = r.cheers;
    drawMoments();
    toast("\u{1F37B} Cheers en " + fmtDur(t));
    openCheerModal(Math.max(...cheers.map(c => c.id)));
  }
  const openCheerModal = cid => openCheerEditor(cid, {
    state: {
      get cheers() { return cheers; },
      set cheers(value) { cheers = value; },
      get ctypes() { return ctypes; },
      set ctypes(value) { ctypes = value; },
    },
    videoId: v.id, post, toast, esc, drawMoments,
  });
  $("#bCheer").onclick = cheer;
  async function hype() {
    const t = cur();
    if (!(t >= 0)) return;
    const r = await post("/api/hype", { id: v.id, t });
    moments = r.moments;
    drawMoments();
    flash("hype");
    toast("🔥 Hype en " + fmtDur(t));
  }
  $("#bHype").onclick = hype;
  $("#bBits").onclick = async () => {
    const r = await post("/api/bits", { id: v.id });
    v.bits = r.video.bits;
    $("#bitsN").textContent = v.bits || "";
    toast("💎 +1 bit");
  };
  $("#bTop").onclick = async () => {
    const t = Math.floor(cur());
    save();
    el.pause(); el.removeAttribute("src"); el.load();
    const r = await topVideo(v);
    if (!r) { load(t); return; }
    if (plq) { plq.items[plq.i].id = r.new_id; sessionStorage.lt_pl = JSON.stringify(plq); }
    location.hash = `#/watch/${r.new_id}?t=${t}${plq ? "&pl=1" : ""}${randomSuffix}`;
  };
  $("#bRename").onclick = async () => {
    const base = (v.path || "").split(/[\\/]/).pop();
    const dot = base.lastIndexOf(".");
    const cur0 = dot > 0 ? base.slice(0, dot) : base;
    const name = prompt("Nuevo nombre (sin extensi\u00f3n):", cur0);
    if (name === null || !name.trim() || name.trim() === cur0) return;
    const t = Math.floor(cur());
    save();
    el.pause(); el.removeAttribute("src"); el.load();
    const r = await post("/api/rename", { id: v.id, name });
    if (!r.ok) { toast("\u26A0 " + (r.error || "No se pudo renombrar")); load(t); return; }
    toast("\u270F\uFE0F Archivo renombrado");
    if (plq) { plq.items[plq.i].id = r.new_id; sessionStorage.lt_pl = JSON.stringify(plq); }
    location.hash = `#/watch/${r.new_id}?t=${t}${plq ? "&pl=1" : ""}${randomSuffix}`;
  };
  mountChannelAssociations({
    $, api, cleanups, enc, esc, initialChannels: d.associated_channels || [],
    isAlive: () => alive, loadChannels, post, toast, videoId: v.id,
  });
  $("#bMove").onclick = async () => {
    const d = await api("/api/movedests");
    const multi = d.roots.length > 1, rl = i => d.roots[i].replace(/[\\/]+$/, "").split(/[\\/]/).pop();
    const cur0 = (v.path || "").toLowerCase();
    const ov = document.createElement("div"); ov.className = "cmodal";
    ov.innerHTML = `<div class="cbox mvbox"><h3>Mover v\u00eddeo a\u2026</h3><input type="search" class="mvq" placeholder="Buscar carpeta\u2026" autofocus><div class="mvlist">${d.dests.map((x, i) => `<button type="button" class="mvit" data-i="${i}" data-n="${esc((x.rel + " " + rl(x.ri)).toLowerCase())}"><span>${esc(x.rel.replace("/", " \u203A "))}</span>${multi ? `<small>${esc(rl(x.ri))}</small>` : ""}</button>`).join("")}</div><div class="cfoot"><button class="btn" data-x>Cancelar</button></div></div>`;
    document.body.appendChild(ov);
    const close = () => ov.remove();
    ov.onclick = async e => {
      if (e.target === ov || e.target.hasAttribute("data-x")) return close();
      const b = e.target.closest(".mvit"); if (!b) return;
      const x = d.dests[+b.dataset.i];
      close();
      const t = Math.floor(cur());
      save();
      el.pause(); el.removeAttribute("src"); el.load();
      const r = await post("/api/move", { id: v.id, ri: x.ri, rel: x.rel });
      if (!r.ok) { toast("\u26A0 " + (r.error || "No se pudo mover")); load(t); return; }
      toast(r.renamed ? "\uD83D\uDCC1 Movido como " + r.filename : "\uD83D\uDCC1 Movido a " + x.rel);
      if (plq) { plq.items[plq.i].id = r.new_id; sessionStorage.lt_pl = JSON.stringify(plq); }
      location.hash = `#/watch/${r.new_id}?t=${t}${plq ? "&pl=1" : ""}${randomSuffix}`;
    };
    ov.querySelector(".mvq").oninput = e => { const q = e.target.value.trim().toLowerCase(); ov.querySelectorAll(".mvit").forEach(b => b.hidden = !!q && !b.dataset.n.includes(q)); };
    ov.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Escape") close(); });
    ov.querySelector(".mvq").focus();
  };
  $("#bDel").onclick = async () => {
    el.pause(); el.removeAttribute("src"); el.load();
    const r = await post("/api/delete", { id: v.id });
    if (!r.ok) { toast("⚠ " + (r.error || "Error")); load(cur()); return; }
    toast("🗑 Vídeo borrado (enviado a la papelera)");
    alive = false;
    if (randomMode) { goNext(); return; }
    if (plq) { plq.items.splice(plq.i, 1); const i = plFree(plq.i); if (i >= 0) plq.i = i; sessionStorage.lt_pl = JSON.stringify(plq); const m = i >= 0 && plq.items[i]; if (m) { location.hash = `#/watch/${m.id}?pl=1`; return; } }
    if (secondaryFrame) {
      let j = plq ? Math.min(plq.i, plq.items.length) - 1 : -1;
      while (j >= 0 && splitBlocked(plq.items[j].id)) j--;
      if (j >= 0) {
        plq.i = j;
        sessionStorage.lt_pl = JSON.stringify(plq);
        location.hash = `#/watch/${plq.items[plq.i].id}?pl=1`;
      } else {
        view.innerHTML = '<div class="empty"><b>Fin de la lista del secundario</b>No quedan vídeos en esta lista.</div>';
      }
      return;
    }
    location.hash = (next = freeNext()) ? "#/watch/" + next.id : "#/";
  };

  function flash(k) { const f = $("#flash"); f.innerHTML = ico(k); f.classList.remove("go"); void f.offsetWidth; f.classList.add("go"); }

  function ui() {
    if (!alive) return;
    const t = cur(), tot = total(), pct = tot ? Math.min(100, t / tot * 100) : 0;
    $("#played").style.width = pct + "%";
    $("#knob").style.left = pct + "%";
    $("#time").textContent = fmtDur(t) + " / " + fmtDur(tot);
    const b = el.buffered;
    $("#buf").style.width = tot && b.length ? Math.min(100, (offset + b.end(b.length - 1)) / tot * 100) + "%" : "0";
    $("#bPlay").innerHTML = ico(el.paused ? "play" : "pause");
    $("#bMute").innerHTML = ico(el.muted || el.volume === 0 ? "mute" : "vol");
  }
  const save = beacon => {
    notifySecondary();
    const t = cur(), dd = total();
    if (!(t > 0)) return;
    if (beacon) navigator.sendBeacon("/api/progress", new Blob([JSON.stringify({ id: v.id, t, d: dd })], { type: "text/plain" }));
    else post("/api/progress", { id: v.id, t, d: dd });
  };

  const volumeKey = secondaryFrame ? "lt_secondary_vol" : "lt_vol";
  const mutedKey = secondaryFrame ? "lt_secondary_muted" : "lt_muted";
  el.volume = +(localStorage[volumeKey] ?? 1); el.muted = localStorage[mutedKey] === "1";
  $("#vol").value = el.muted ? 0 : el.volume;
  el.addEventListener("volumechange", () => { localStorage[volumeKey] = el.volume; localStorage[mutedKey] = el.muted ? "1" : "0"; $("#vol").value = el.muted ? 0 : el.volume; ui(); });
  $("#vol").oninput = e => { el.muted = false; el.volume = +e.target.value; };
  ["timeupdate", "progress", "play", "pause", "durationchange"].forEach(n => el.addEventListener(n, ui));
  el.addEventListener("pause", () => { if (alive) save(); });
  el.addEventListener("waiting", () => spin.style.display = "block");
  ["playing", "canplay", "seeked"].forEach(n => el.addEventListener(n, () => spin.style.display = "none"));
  const heatTimer = setInterval(() => {
    const tt = total();
    if (!alive || el.paused || !(tt > 0)) return;
    const b = Math.min(99, Math.floor(cur() / tt * 100));
    heat[b] = (heat[b] || 0) + 1;
    if (heat.length < 100) heat = Array.from({ length: 100 }, (_, i) => heat[i] || 0);
    post("/api/heat", { id: v.id, b });
    drawMont(tt);
    v.wsec = (v.wsec || 0) + 2;
    $("#viewsTxt").textContent = fmtViews(v.views) + fmtWatch(v.wsec);
  }, 2000);
  el.addEventListener("playing", () => {
    if (counted) return;
    counted = true;
    post("/api/view", { id: v.id }).then(r => { if (r.video && alive) { v.views = r.video.views; $("#viewsTxt").textContent = fmtViews(v.views) + fmtWatch(v.wsec); } });
  });
  el.addEventListener("loadedmetadata", () => {
    if (!transcode && el.videoWidth === 0) return fallback();
    if (!(dur > 0) && !transcode && isFinite(el.duration)) { dur = el.duration; post("/api/duration", { id: v.id, d: dur }); }
    if (pendingRnd && !transcode && isFinite(el.duration) && el.duration > 30) {
      pendingRnd = false;
      startAt = Math.floor(el.duration * (0.05 + Math.random() * 0.85));
      el.currentTime = startAt;
      toast("Modo aleatorio: empezando en " + fmtDur(startAt));
    }
    drawMoments();
    ui();
  });
  el.addEventListener("timeupdate", () => { if (plq && plq.lim !== 0 && !plDone && cur() >= startAt + (plq.lim || 20)) plNext(); });
  el.addEventListener("error", () => { if (!alive) return; if (!transcode) fallback(); else toast("No se puede reproducir este vídeo"); });
  el.addEventListener("ended", () => {
    save();
    if (randomMode && localStorage.lt_auto !== "0") { goNext(); return; }
    if (plq?.stopAtEnd && !plOff) {
      const i = plFree(plq.i + 1);
      if (i < 0) { toast("Fin de la lista"); return; }
      if (secondaryFrame) { if (localStorage.lt_auto !== "0") plNext(); return; }
      if (rel.some(item => item.id === plq.items[i].id)) showEnd();
      else {
        toast("⚠ No se pudo mostrar el siguiente vídeo de la lista");
        if (localStorage.lt_auto !== "0") plNext();
      }
      return;
    }
    if (!plNext() && !secondaryFrame) showEnd();
  });

  function showEnd() {
    next = freeNext();
    if (!next) return;
    let c = 8;
    const auto = localStorage.lt_auto !== "0";
    endcard.style.display = "flex";
    endcard.innerHTML = `<div class="up">A continuación</div><div class="nt">${esc(next.title)}</div>${auto ? `<div class="count"><b id="cnt">${c}</b></div>` : ""}
      <div class="actions"><button class="btn" id="eCancel">${auto ? "Cancelar" : "Cerrar"}</button><button class="btn" id="eReplay">Volver a ver</button><a class="btn primary" href="#/watch/${next.id}">Reproducir ahora</a></div>`;
    $("#eCancel").onclick = () => { clearInterval(nextTimer); endcard.style.display = "none"; };
    $("#eReplay").onclick = () => { startAt = 0; load(0); };
    if (randomMode) {
      $("#eReplay").nextElementSibling.href = `#/random?mode=${enc(randomMode)}&exclude=${v.id}`;
    } else if (plq?.stopAtEnd && !plOff) {
      $("#eReplay").nextElementSibling.onclick = e => { e.preventDefault(); goNext(); };
    }
    if (auto) nextTimer = setInterval(() => { c--; const n = $("#cnt"); if (n) n.textContent = c; if (c <= 0) { clearInterval(nextTimer); goNext(); } }, 1000);
  }

  /* barra de progreso */
  const bar = $("#bar");
  const frac = e => { const r = bar.getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)); };
  let drag = false;
  bar.addEventListener("pointerdown", e => { drag = true; bar.setPointerCapture(e.pointerId); const p = frac(e) * 100; $("#played").style.width = p + "%"; $("#knob").style.left = p + "%"; });
  bar.addEventListener("pointermove", e => {
    const f = frac(e), tip = $("#tip");
    tip.textContent = fmtDur(f * total()); tip.style.left = f * 100 + "%";
    if (drag) { $("#played").style.width = f * 100 + "%"; $("#knob").style.left = f * 100 + "%"; }
  });
  bar.addEventListener("pointerup", e => { if (!drag) return; drag = false; seek(frac(e) * total()); });

  /* controles */
  $("#bPlay").onclick = tgl;
  $("#bNext").onclick = goNext;
  $("#bMute").onclick = () => { el.muted = !el.muted; };
  $("#bAuto").onclick = () => { const on = localStorage.lt_auto === "0"; localStorage.lt_auto = on ? "1" : "0"; $("#sw").classList.toggle("on", on); toast("Reproducción automática " + (on ? "activada" : "desactivada")); };
  const speeds = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2];
  const setSpeed = dir => { const i = Math.max(0, Math.min(speeds.length - 1, speeds.indexOf(el.playbackRate) + dir)); el.playbackRate = speeds[i]; $("#bSpeed").textContent = speeds[i] + "x"; toast("Velocidad " + speeds[i] + "x"); };
  $("#bSpeed").onclick = () => { el.playbackRate = speeds[(speeds.indexOf(el.playbackRate) + 1) % speeds.length]; $("#bSpeed").textContent = el.playbackRate + "x"; };
  const pip = () => document.pictureInPictureElement ? document.exitPictureInPicture() : el.requestPictureInPicture?.().catch(() => toast("Minireproductor no disponible"));
  const theater = () => { const on = document.body.classList.toggle("theater"); localStorage.lt_theater = on ? "1" : "0"; };
  const full = async () => {
    const fe = document.fullscreenElement || document.webkitFullscreenElement;
    if (fe) { (document.exitFullscreen || document.webkitExitFullscreen).call(document); return; }
    try {
      const target = multiWatch.enabled ? $("#watchVideos") : pl;
      const rq = target.requestFullscreen || target.webkitRequestFullscreen;
      if (rq) {
        await rq.call(target);
        try { await screen.orientation.lock("landscape"); } catch (e) {}
        return;
      }
    } catch (e) {}
    if (el.webkitEnterFullscreen) el.webkitEnterFullscreen();
    else toast("Este navegador no permite pantalla completa");
  };
  $("#bPip").onclick = pip; $("#bTheater").onclick = theater; $("#bFull").onclick = full;
  el.addEventListener("click", () => { clearTimeout(clickT); clickT = setTimeout(() => { tgl(); flash(el.paused ? "pause" : "play"); }, 230); });
  el.addEventListener("dblclick", e => { clearTimeout(clickT); const r = el.getBoundingClientRect(); if (e.clientX - r.left > r.width * 0.6) { flash("next"); goNext(); } else full(); });
  pl.addEventListener("pointermove", () => { pl.classList.remove("idle"); clearTimeout(idleT); idleT = setTimeout(() => { if (!el.paused) pl.classList.add("idle"); }, 2500); });
  pl.addEventListener("mouseleave", () => { if (!el.paused) pl.classList.add("idle"); });

  /* acciones bajo el vídeo */
  const likeBtn = (k, val) => async () => { const r = await post("/api/like", { id: v.id, v: val }); v.liked = r.video.liked; $("#bLike span").textContent = v.liked > 1 ? "×" + v.liked : ""; $("#bDis").title = v.liked > 0 ? "Quitar un me gusta" : "No me gusta"; $("#bLike").classList.toggle("on", v.liked > 0); $("#bDis").classList.toggle("on", v.liked === -1); };
  $("#bLike").onclick = likeBtn("like", 1);
  $("#bDis").onclick = likeBtn("dis", -1);
  $("#bLater").onclick = async () => { const r = await post("/api/later", { id: v.id }); v.later = r.video.later; $("#bLater").classList.toggle("on", !!v.later); toast(v.later ? "Guardado en Ver más tarde" : "Quitado de Ver más tarde"); };
  mountFrameCapture({ $, pl, el, cur, post, toast, videoId: v.id });
  $("#bShare").onclick = () => { navigator.clipboard?.writeText(location.origin + "/#/watch/" + v.id); toast("Enlace copiado"); };

  const onKey = createWatchShortcuts({
    $, cheer, cur, el, flash, fmtDur, full, getHeat: () => heat, goNext, hype,
    isAlive: () => alive, pip, post, seek, setSpeed, theater, tgl, toast,
    toggleCheerHold: () => cheerAuto.toggleHold(), total, video: v,
  });
  document.addEventListener("keydown", onKey);
  $("#secondaryPanel").addEventListener("keydown", onKey, true);
  const onUnload = () => save(true);
  window.addEventListener("beforeunload", onUnload);
  const saveIv = setInterval(() => { if (!el.paused) save(); }, 5000);

  cleanups.push(() => {
    save(true);
    alive = false;
    clearInterval(saveIv); clearInterval(heatTimer); clearInterval(nextTimer); clearTimeout(idleT); clearTimeout(clickT);
    document.removeEventListener("keydown", onKey);
    $("#secondaryPanel")?.removeEventListener("keydown", onKey, true);
    window.removeEventListener("beforeunload", onUnload);
    if (document.fullscreenElement) document.exitFullscreen();
    if (document.pictureInPictureElement) document.exitPictureInPicture().catch(() => { });
    el.pause(); el.removeAttribute("src"); el.load();
  });

  /* las miniaturas de relacionados esperan a que el video arranque, para no competir por las conexiones */
  const loadRel = () => document.querySelectorAll(".watch-side img[data-src]").forEach(i => { i.src = i.dataset.src; i.removeAttribute("data-src"); });
  el.addEventListener("playing", loadRel, { once: true });
  const relT = setTimeout(loadRel, 4000);
  cleanups.push(() => clearTimeout(relT));

  const cheerAuto = startAutomaticCheers({
    ctSel, cur, el, fmtDur, getPlaylist: () => plq && !plOff ? plq : null,
    getRelated: () => rel, isAlive: () => alive, multiWatch, pl, post,
    releaseSplit, reserveSplit, secondaryFrame, seek, sessionStorage, splitBlocked,
    splitExcluded, toast, topOn, unrevOn, video: v,
  });
  cleanups.push(cheerAuto.stop);

  drawMoments();
  ui();
  if (qs.get("cheer") && plq) toast(`🍻 Cheer · vídeo ${plq.i + 1} de ${plq.items.length}`);
  else if (qs.get("t") && plq) toast(`🔥 Momento ${plq.i + 1} de ${plq.items.length}`);
  else if (cheerStart) toast("🍻 Modo Cheer: empezando en " + fmtDur(startAt));
  else if (rndOn && startAt > 0) toast("Modo aleatorio: empezando en " + fmtDur(startAt));
  else if (!rndOn && startAt > 5) toast("Reanudando desde " + fmtDur(startAt));
  load(startAt, secondaryFrame && qs.get("paused") === "1");
}

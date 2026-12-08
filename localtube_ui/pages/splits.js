export async function splitsPage({ $, api, cleanups, compatibleOn, esc, hdLabel, hdLevel, hdOn, ico, post, toast, topOn, unrevOn, view }) {
  document.title = "Splits - LocalTube";
  view.innerHTML = '<div class="spwrap"><div class="sphead"><div class="h2">Splits <small>tnsnames' + (topOn() ? ' \u00b7 solo TOP' : '') + (unrevOn() ? ' \u00b7 sin revisar' : '') + (hdOn() ? ' \u00b7 ' + hdLabel() : '') + (compatibleOn() ? ' \u00b7 C+' : '') + '</small></div><div class="spbtns"><button class="btn" id="spKeys" title="Atajos de teclado (?)">' + ico("keyboard") + '</button><button class="btn" id="spCfg">' + ico("gear") + 'Configurar</button><button class="btn primary" id="spFs">' + ico("full") + 'Pantalla completa</button></div></div><div class="sppanel" id="spPanel" hidden></div><div class="spgrid" id="spGrid"></div></div>';
  const info = await api("/api/splits");
  const folders = info.folders;
  if (!folders.length) { $("#spGrid").innerHTML = '<div class="empty">No existe la carpeta tnsnames en las rutas indexadas.</div>'; return; }
  let cfg = info.config;
  if (!cfg) {
    cfg = { n: 4, dur: 4, cells: [[], [], [], []] };
    folders.forEach((f, i) => cfg.cells[i % 4].push(f));
  }
  while (cfg.cells.length < cfg.n) cfg.cells.push([]);
  const grid = $("#spGrid"), panel = $("#spPanel");
  let cells = [], dead = false, hoverIdx = -1;
  const fitPref = (() => { try { return JSON.parse(localStorage.lt_sp_fit || "[]"); } catch (e) { return []; } })();
  const onVis = () => cells.forEach(c => c.hide(document.hidden));
  document.addEventListener("visibilitychange", onVis);
  cleanups.push(() => { dead = true; cells.forEach(c => c.stop()); document.removeEventListener("keydown", onKey); document.removeEventListener("visibilitychange", onVis); });
  const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

  function makeCell(el, fl, items, idx, icons) {
    const st = { q: [], timer: null, items: null, fails: 0, hist: [], pos: -1, cur: null, busy: false, paused: false, hidden: false, wasPaused: false };
    el.innerHTML = `<div class="spmedia"></div><div class="sppause">${ico("pause")}</div><div class="spcnt"></div><div class="spflags"><span class="spstar">${ico("star")}</span><span class="sphype">${ico("hype")}</span><span class="splike">${ico("like")}</span></div><img class="spicon" alt="" hidden><div class="splabel"></div><div class="sptl"><div class="spfill"></div><span class="sptm"></span></div><div class="spbar"><button data-a="snd" title="Sonido (M)">${ico("mute")}</button><button data-a="prev" title="Anterior (\u2190)">${ico("prev")}</button><button data-a="next" title="Siguiente (\u2192)">${ico("next")}</button><button data-a="fit" title="Ajustar / rellenar">${ico(fitPref[idx] ? "shrink" : "expand")}</button><button data-a="top" title="TOP (escribe/quita TOP delante)">${ico("star")}</button><button data-a="hype" title="HYPE (escribe/quita HYPE delante)">${ico("hype")}</button><button data-a="like" title="Me gusta">${ico("like")}</button><button data-a="del" title="Borrar">${ico("trash")}</button></div>`;
    el.classList.toggle("cover", !!fitPref[idx]);
    const box = el.querySelector(".spmedia"), badge = el.querySelector(".spicon"), lab = el.querySelector(".splabel"), cnt = el.querySelector(".spcnt"), tl = el.querySelector(".sptl"), fill = tl.querySelector(".spfill"), tm = tl.querySelector(".sptm"), topB = el.querySelector('[data-a="top"]'), hypeB = el.querySelector('[data-a="hype"]'), likeB = el.querySelector('[data-a="like"]'), sndB = el.querySelector('[data-a="snd"]');
    let muted = true, actT = null, pre = null, fileAction = Promise.resolve(), deleting = null, iconItem = null;
    const wake = () => { el.classList.add("act"); clearTimeout(actT); actT = setTimeout(() => el.classList.remove("act"), 2000); };
    el.addEventListener("pointermove", wake);
    // Con el cursor encima se congela la cuenta atrás (y el final de vídeo) para no perder el elemento
    const disarm = () => { clearTimeout(st.timer); st.due = st.left = null; st.pend = false; };
    const arm = ms => {
      clearTimeout(st.timer); st.left = ms; st.due = null;
      if (st.hover) return;
      st.due = Date.now() + ms;
      st.timer = setTimeout(() => { st.due = st.left = null; go(1); }, ms);
    };
    el.addEventListener("pointerenter", () => {
      hoverIdx = idx; wake(); st.hover = true;
      if (st.due) { clearTimeout(st.timer); st.left = Math.max(0, st.due - Date.now()); st.due = null; }
    });
    el.addEventListener("pointerleave", () => {
      if (hoverIdx === idx) hoverIdx = -1; clearTimeout(actT); el.classList.remove("act"); st.hover = false;
      if (st.pend) { st.pend = false; go(1); }
      else if (st.left != null && !st.paused) arm(st.left);
    });
    const setMuted = m => { muted = m; const v = box.querySelector("video"); if (v) v.muted = muted; el.classList.toggle("snd", !muted); sndB.innerHTML = ico(muted ? "mute" : "vol"); };
    const nameOf = it => decodeURIComponent(it.u.split("/").slice(3).join("/"));
    const isTopIt = it => /(^|\/)TOP /i.test(nameOf(it));
    const isHypeIt = it => /(^|\/)(TOP )?HYPE /i.test(nameOf(it));
    function showIcon(it) {
      if (iconItem === it) return;
      iconItem = it;
      badge.hidden = true;
      badge.onload = badge.onerror = null;
      badge.removeAttribute("src");
      el.classList.remove("has-icon");
      if (!it) return;
      const key = it.u.split("/").slice(0, 4).join("/");
      const remaining = (icons[key] || []).slice();
      const tryNext = () => {
        if (iconItem !== it || !remaining.length) return;
        const src = remaining.splice(Math.floor(Math.random() * remaining.length), 1)[0];
        badge.onload = () => { if (iconItem === it) { badge.hidden = false; el.classList.add("has-icon"); } };
        badge.onerror = () => {
          if (iconItem !== it) return;
          console.error("No se pudo cargar el icono del split:", src);
          tryNext();
        };
        badge.src = src;
      };
      tryNext();
    }
    function setCnt() {
      const tot = st.items.length;
      cnt.textContent = Math.max(1, Math.min(tot, tot - st.q.length - (st.hist.length - 1 - st.pos))) + "/" + tot + " \u00b7 \uD83D\uDC41 " + ((st.cur && st.cur.n) || 0) + (st.cur && st.cur.like ? " \u00b7 \uD83D\uDC4D " + new Date(st.cur.like * 1000).toLocaleDateString("es-ES") : "");
    }
    async function countView(it) {
      const r = await fileAct(it, "view");
      if (r.ok) { it.n = r.views; if (st.cur === it) setCnt(); }
    }
    const fmtT = s => { s = Math.floor(s || 0); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };
    let drag = false;
    function seekAt(e) {
      const v = box.querySelector("video"); if (!v || !isFinite(v.duration)) return;
      const r = tl.getBoundingClientRect();
      v.currentTime = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * v.duration;
    }
    tl.addEventListener("pointerdown", e => { e.stopPropagation(); tl.setPointerCapture(e.pointerId); drag = true; seekAt(e); });
    tl.addEventListener("pointermove", e => { if (drag) seekAt(e); });
    tl.addEventListener("pointerup", () => { drag = false; });
    tl.addEventListener("click", e => e.stopPropagation());
    tl.addEventListener("dblclick", e => e.stopPropagation());
    const markTop = it => { const on = isTopIt(it); topB.classList.toggle("on", on); el.classList.toggle("istop", on); const h = isHypeIt(it); hypeB.classList.toggle("on", h); el.classList.toggle("ishype", h); markLike(it); };
    const fmtD = ts => new Date(ts * 1000).toLocaleDateString("es-ES", { day: "numeric", month: "short", year: "numeric" });
    function markLike(it) {
      const on = !!it.like;
      likeB.classList.toggle("on", on); el.classList.toggle("isliked", on);
      likeB.title = on ? "Te gusta desde el " + fmtD(it.like) + " (pulsa para quitar)" : "Me gusta";
      setCnt();
    }
    async function onLike() {
      const it = st.cur; if (!it) return;
      const r = await fileAct(it, "like");
      if (!r.ok) { toast && toast(r.error || "No se pudo"); return; }
      it.like = r.like || null;
      if (st.cur === it) markLike(it);
      toast && toast(it.like ? "Te gusta \u00b7 " + fmtD(it.like) : "Quitado de Me gusta");
    }
    // Al soltar el elemento actual se deja una "copia fantasma" (último fotograma) para hacer fundido con el siguiente
    const release = (keep = true) => {
      disarm();
      const cur = box.querySelector(".spm:not(.ghost)");
      if (!cur) { if (!keep) box.replaceChildren(); return; }
      let g = null;
      if (cur.tagName === "VIDEO") {
        if (keep && cur.readyState >= 2 && cur.videoWidth) {
          const sc = Math.min(1, (box.clientWidth * 2) / cur.videoWidth || 1);
          g = document.createElement("canvas"); g.width = Math.round(cur.videoWidth * sc); g.height = Math.round(cur.videoHeight * sc);
          try { g.getContext("2d").drawImage(cur, 0, 0, g.width, g.height); } catch (e) { g = null; }
        }
        cur.onended = cur.onerror = cur.onplaying = cur.onloadeddata = cur.ontimeupdate = null; cur.pause(); cur.removeAttribute("src"); cur.load(); cur.remove();
      } else {
        cur.onload = cur.onerror = null;
        if (keep && cur.complete && cur.naturalWidth) g = cur; else cur.remove();
      }
      if (!keep) { box.replaceChildren(); return; }
      if (g) { box.querySelectorAll(".ghost").forEach(x => x.remove()); g.className = "spm ghost on"; if (!g.isConnected) box.appendChild(g); }
    };
    const dropPre = () => { if (pre && pre.el.tagName === "VIDEO") { pre.el.removeAttribute("src"); pre.el.load(); } pre = null; };
    const peekNext = () => st.pos < st.hist.length - 1 ? st.hist[st.pos + 1] : st.q[st.q.length - 1];
    function preload() {
      const it = peekNext();
      if (pre && pre.it === it) return;
      dropPre();
      // Con muchos splits de vídeo la precarga competiría por las conexiones del navegador
      if (!it || it === st.cur || (it.k === "v" && cfg.n > 4)) return;
      let m;
      if (it.k === "i") { m = new Image(); m.decoding = "async"; }
      else { m = document.createElement("video"); m.preload = "metadata"; m.muted = true; m.playsInline = true; }
      m.src = it.u;
      pre = { it, el: m };
    }
    const reveal = m => {
      requestAnimationFrame(() => m.classList.add("on"));
      setTimeout(() => { if (m.isConnected && m.classList.contains("on")) box.querySelectorAll(".ghost").forEach(x => x.remove()); }, 180);
      preload();
    };
    function fileAct(it, action) {
      // Serializa las acciones para no usar la ruta anterior a un renombrado.
      const run = async () => {
        const r = await post("/api/split_file", { u: it.u, action });
        if (r.ok && r.u) it.u = r.u;
        return r;
      };
      fileAction = fileAction.then(run, run);
      return fileAction;
    }
    async function markRwd(it) {
      if (!it || /rwd/i.test(nameOf(it).split("/").pop())) return;
      const r = await fileAct(it, "rwd");
      if (r.ok && st.cur === it) { lab.textContent = nameOf(it); }
    }
    async function load() {
      if (!fl.length) { showIcon(null); box.innerHTML = '<div class="spempty">Sin carpetas asignadas</div>'; return false; }
      if (!st.items) st.items = items;
      if (!st.items.length) { showIcon(null); box.innerHTML = '<div class="spempty">Sin contenido</div>'; return false; }
      st.q = shuffle(st.items.slice());
      if (cfg.sort === "least") st.q.sort((a, b) => (b.n || 0) - (a.n || 0));
      else if (cfg.sort === "most") st.q.sort((a, b) => (a.n || 0) - (b.n || 0));
      return true;
    }
    function setPaused(p) {
      st.paused = p;
      el.classList.toggle("paused", p);
      const v = box.querySelector("video.spm:not(.ghost)");
      if (v) { if (p) v.pause(); else v.play().catch(() => { }); }
      disarm();
      if (!p && st.cur && st.cur.k === "i") arm(cfg.dur * 1000);
    }
    function show(it) {
      disarm();
      st.paused = st.hidden; el.classList.toggle("paused", st.paused);
      st.cur = it;
      showIcon(it);
      st.counted = false;
      setCnt();
      el.classList.toggle("isvid", it.k === "v");
      fill.style.width = "0"; tm.textContent = "";
      lab.textContent = nameOf(it);
      markTop(it);
      box.querySelectorAll(":scope>:not(.spm)").forEach(x => x.remove());
      const reuse = pre && pre.it === it ? pre.el : null;
      if (reuse) pre = null;
      let m;
      if (it.k === "i") {
        m = reuse || document.createElement("img");
        m.onerror = () => fail();
        m.onload = () => { st.fails = 0; reveal(m); countView(it).then(() => { if (deleting !== it && st.items.includes(it)) return markRwd(it); }); if (!st.paused) arm(cfg.dur * 1000); };
      } else {
        m = reuse || document.createElement("video");
        m.muted = muted; m.playsInline = true; m.preload = "auto";
        m.onended = () => { if (st.hover) st.pend = true; else go(1); };
        m.onerror = () => fail();
        m.onplaying = () => { st.fails = 0; if (!m.classList.contains("on")) reveal(m); if (!st.counted) { st.counted = true; countView(it); } };
        m.onloadeddata = () => { if (!m.classList.contains("on")) reveal(m); };
        m.ontimeupdate = () => { if (m.duration) { fill.style.width = (m.currentTime / m.duration * 100) + "%"; tm.textContent = fmtT(m.currentTime) + " / " + fmtT(m.duration); } };
      }
      m.className = "spm";
      if (!reuse) m.src = it.u;
      box.appendChild(m);
      if (it.k === "v") { if (reuse && m.readyState >= 2) reveal(m); if (!st.paused) m.play().catch(() => { }); }
      else if (reuse && m.complete && m.naturalWidth) m.onload();
    }
    // Los vÃ­deos se marcan rwd al salir de ellos, cuando el archivo ya no estÃ¡ en uso
    async function go(dir) {
      if (dead || st.busy) return;
      st.busy = true;
      try {
        const prev = st.cur;
        release();
        if (pre && pre.it === prev) dropPre();
        if (prev && prev.k === "v") await markRwd(prev);
        if (dir < 0) {
          if (st.pos > 0) { st.pos--; show(st.hist[st.pos]); }
          else if (prev) show(prev);
          return;
        }
        if (st.pos < st.hist.length - 1) { st.pos++; show(st.hist[st.pos]); return; }
        if (!st.q.length && !(await load())) return;
        const it = st.q.pop();
        st.hist.push(it);
        if (st.hist.length > 50) st.hist.shift();
        st.pos = st.hist.length - 1;
        show(it);
      } finally { st.busy = false; }
    }
    function fail() { if (++st.fails > 20) return; st.timer = setTimeout(() => go(1), 200); }
    async function onTop(action = "top") {
      const it = st.cur; if (!it || st.busy) return;
      st.busy = true;
      try {
        const wasVideo = it.k === "v";
        if (wasVideo) release();
        const r = await fileAct(it, action);
        if (!r.ok) { toast && toast(r.error || "No se pudo"); }
        else if (!wasVideo) { lab.textContent = nameOf(it); markTop(it); }
        if (wasVideo) { st.busy = false; show(it); }
      } finally { st.busy = false; }
    }
    async function onDel() {
      const it = st.cur; if (!it || st.busy) return;
      st.busy = true;
      deleting = it;
      try {
        release();
        if (pre && pre.it === it) dropPre();
        const r = await fileAct(it, "delete");
        if (r.ok) {
          const rm = a => { const i = a.indexOf(it); if (i >= 0) a.splice(i, 1); };
          rm(st.items); rm(st.q);
          const hi = st.hist.indexOf(it); if (hi >= 0) { st.hist.splice(hi, 1); if (hi <= st.pos) st.pos--; }
          st.cur = null;
        } else if (toast) toast(r.error || "No se pudo borrar");
      } catch (error) {
        toast && toast("No se pudo borrar: " + error.message);
      } finally { st.busy = false; deleting = null; }
      if (st.cur === null) { if (st.pos < st.hist.length - 1) { st.pos++; show(st.hist[st.pos]); } else { st.pos = st.hist.length - 1; go(1); } }
      else show(st.cur);
    }
    el.querySelector(".spbar").addEventListener("click", e => {
      e.stopPropagation();
      const b = e.target.closest("button"); if (!b) return;
      ({ snd: () => setMuted(!muted), prev: () => go(-1), next: () => go(1), top: () => onTop("top"), hype: () => onTop("hype"), like: onLike, del: onDel,
        fit: () => { fitPref[idx] = el.classList.toggle("cover"); b.innerHTML = ico(fitPref[idx] ? "shrink" : "expand"); localStorage.lt_sp_fit = JSON.stringify(fitPref); } })[b.dataset.a]();
    });
    el.querySelector(".spbar").addEventListener("dblclick", e => e.stopPropagation());
    el.ondblclick = e => { e.preventDefault(); go(1); };
    el.onclick = () => { if (st.cur) setPaused(!st.paused); };
    go(1);
    return {
      next: () => go(1), prev: () => go(-1), paused: () => st.paused, setPaused: p => { if (st.cur && !st.hidden) setPaused(p); },
      muted: () => muted, setMuted, top: () => onTop("top"), hype: () => onTop("hype"), like: onLike, del: onDel,
      hide(h) { if (h === st.hidden) return; if (h) { st.wasPaused = st.paused; st.hidden = true; setPaused(true); } else { st.hidden = false; if (!st.wasPaused) setPaused(false); } },
      stop() { const it = st.cur; release(false); showIcon(null); dropPre(); clearTimeout(actT); if (it && it.k === "v") markRwd(it); },
    };
  }

  // Si una carpeta está en varios splits, sus elementos se reparten entre ellos sin repetirse
  const kindOf = i => (cfg.kind && cfg.kind[i]) || "all";
  const includeShort = i => !cfg.short || cfg.short[i] !== false;
  const includeLong = i => !cfg.long || cfg.long[i] !== false;
  const durFilter = i => !includeShort(i) || !includeLong(i);
  const durOk = (it, i) => it.k !== "v" || !(it.duration > 0) || (it.duration <= 10 ? includeShort(i) : includeLong(i));
  const triOf = v => v === true ? "only" : (v === "only" || v === "no" ? v : "");
  const topMode = i => triOf(cfg.top && cfg.top[i]);
  const hypeMode = i => triOf(cfg.hype && cfg.hype[i]);
  const likeMode = i => triOf(cfg.like && cfg.like[i]);
  const onlyModes = i => [
    ["top", topMode(i)], ["hype", hypeMode(i)], ["like", likeMode(i)],
  ].filter(([, mode]) => mode === "only");
  const fits = (m, has) => m === "only" ? has : m === "no" ? !has : true;
  const anyOf = i => !!(cfg.any && cfg.any[i]);
  const flagsOk = (i, tp, hp, lk) => {
    const modes = [["top", topMode(i), tp], ["hype", hypeMode(i), hp], ["like", likeMode(i), lk]];
    const selected = modes.filter(([, mode]) => mode === "only");
    const othersFit = modes.filter(([, mode]) => mode !== "only")
      .every(([, mode, has]) => fits(mode, has));
    return othersFit && (anyOf(i) && selected.length > 1
      ? selected.some(([, , has]) => has)
      : selected.every(([, , has]) => has));
  };
    const isHypeName = it => /(?<![\p{L}\p{N}])hype(?![\p{L}\p{N}])/iu.test(decodeURIComponent(it.u.split("/").pop()).replace(/\.[^.]*$/, ""));
  const isTopName = it => /(?<![\p{L}\p{N}])top(?![\p{L}\p{N}])/iu.test(decodeURIComponent(it.u.split("/").pop()).replace(/\.[^.]*$/, ""));
  async function build() {
    cells.forEach(c => c.stop());
    cells = [];
    const n = cfg.n, cols = Math.ceil(Math.sqrt(n));
    grid.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
    grid.style.gridTemplateRows = `repeat(${Math.ceil(n / cols)}, 1fr)`;
    grid.innerHTML = Array.from({ length: n }, (_, i) => `<div class="spcell sploading" style="--d:${i * 0.12}s"><div class="spspin"></div><span>Leyendo carpetas\u2026</span></div>`).join("");
    const used = [...new Set(cfg.cells.slice(0, cfg.n).flat())];
    const filterShort = cfg.cells.slice(0, cfg.n).some((fl, i) => fl.length && kindOf(i) !== "i" && durFilter(i));
    const data = used.length ? await api("/api/splitmedia?f=" + encodeURIComponent(used.join("|")) + (topOn() ? "&top=1" : "") + (unrevOn() ? "&unrev=1" : "") + (hdOn() ? "&hd=" + hdLevel() : "") + (filterShort ? "&durations=1" : "")) : { items: [], icons: {}, icon_errors: [] };
    if (dead) return;
    if (data.error) { toast("No se pudieron cargar los splits: " + data.error); grid.innerHTML = '<div class="empty">No se pudieron cargar los splits.</div>'; return; }
    const all = data.items, hasIconData = data.icons && Array.isArray(data.icon_errors);
    const icons = hasIconData ? data.icons : {};
    const byF = {};
    all.forEach(it => (byF[decodeURIComponent(it.u.split("/")[3])] ||= []).push(it));
    const assigned = Array.from({ length: cfg.n }, () => []);
    let unknownDuration = false;
    for (const f of used) {
      const owners = []; for (let i = 0; i < cfg.n; i++) if ((cfg.cells[i] || []).includes(f)) owners.push(i);
      let rr = 0;
      shuffle(byF[f] || []).forEach(it => {
        const tp = isTopName(it), hp = isHypeName(it);
        const lk = it.like != null;
        const ok = owners.filter(i => kindOf(i) !== (it.k === "i" ? "v" : "i") && flagsOk(i, tp, hp, lk) && durOk(it, i));
        if (it.k === "v" && !(it.duration > 0) && ok.some(durFilter)) unknownDuration = true;
        if (!ok.length) return;
        const free = ok.filter(i => !onlyModes(i).length);
        const pref = (tp || hp || lk) ? ok : (free.length ? free : ok);
        assigned[pref[rr++ % pref.length]].push(it);
      });
    }
    grid.innerHTML = Array.from({ length: n }, () => '<div class="spcell"></div>').join("");
    cells = [...grid.children].map((el, i) => makeCell(el, cfg.cells[i] || [], assigned[i], i, icons));
    const warnings = [];
    if (!hasIconData) warnings.push("Reinicia LocalTube para mostrar los iconos en Splits.");
    else if (data.icon_errors.length) warnings.push("No se pudieron leer algunos iconos: " + data.icon_errors[0]);
    if (unknownDuration) warnings.push("No se pudo obtener la duraci\u00f3n de algunos v\u00eddeos; se mantienen incluidos aunque el filtro de duraci\u00f3n est\u00e9 activo.");
    if (warnings.length) toast(warnings.join(" "));
  }

  function renderPanel() {
    const opt = (v, l) => `<option value="${v}" ${(cfg.sort || "random") === v ? "selected" : ""}>${l}</option>`;
    const KINDS = [["all", ico("grid") + "Todo"], ["i", ico("photo") + "Fotos"], ["v", ico("video") + "V\u00eddeos"]];
    const TRI = (k, label, i, m) => `<div class="trirow"><span>${label}</span><div class="seg tri" data-tri="${k}" data-ti="${i}">${[["", "Todos"], ["only", "Solo"], ["no", "Sin"]].map(([v, l]) => `<button type="button" data-v="${v}" class="${m === v ? "on" : ""}">${l}</button>`).join("")}</div></div>`;
    const triVal = (k, i) => { const b = panel.querySelector(`[data-tri="${k}"][data-ti="${i}"] .on`); return b ? b.dataset.v : ""; };
    const showMix = i => ["top", "hype", "like"].filter(k => triVal(k, i) === "only").length > 1;
    panel.innerHTML = `<div class="sphd"><div><h3>Configurar splits</h3><p>Elige qu\u00e9 carpetas de tnsnames alimentan cada split</p></div><button class="spx" id="spCancel" title="Cerrar">\u00d7</button></div>
      <div class="spopts">
        <div class="spopt"><span>N.\u00ba de splits</span><div class="stepper"><button type="button" data-step="n" data-d="-1">\u2212</button><input type="number" id="spN" min="1" max="9" value="${cfg.n}"><button type="button" data-step="n" data-d="1">+</button></div></div>
        <div class="spopt"><span>Segundos por foto</span><div class="stepper"><button type="button" data-step="dur" data-d="-1">\u2212</button><input type="number" id="spDur" min="1" max="120" value="${cfg.dur}"><button type="button" data-step="dur" data-d="1">+</button></div></div>
        <div class="spopt"><span>Orden</span><select id="spSort">${opt("random", "\uD83C\uDFB2 Aleatorio")}${opt("least", "\u2193 Menos vistos primero")}${opt("most", "\u2191 M\u00e1s vistos primero")}</select></div>
        <div class="spopt grow"><span>Buscar carpeta</span><input type="search" id="spQ" placeholder="Filtrar carpetas\u2026"></div>
      </div>
      <div class="spcols">${Array.from({ length: cfg.n }, (_, i) => `<div class="spcol">
        <div class="spch"><span class="spnum">${i + 1}</span><b>Split ${i + 1}</b><span class="spn" data-n="${i}"></span></div>
        <div class="seg" data-segfor="${i}">${KINDS.map(([k, l]) => `<button type="button" data-seg="${k}" class="${kindOf(i) === k ? "on" : ""}">${l}</button>`).join("")}</div>
        <select class="spkind" data-kind="${i}" hidden>${KINDS.map(([k]) => `<option value="${k}" ${kindOf(i) === k ? "selected" : ""}>${k}</option>`).join("")}</select>
        <label class="spall" title="Al desactivarlo se excluyen los v\u00eddeos de hasta 10 segundos. No afecta a las fotos."><input type="checkbox" data-short="${i}" ${includeShort(i) ? "checked" : ""}><span>Incluir v\u00eddeos cortos (\u226410 s)</span></label>
        <label class="spall" title="Al desactivarlo se excluyen los v\u00eddeos de m\u00e1s de 10 segundos. No afecta a las fotos."><input type="checkbox" data-long="${i}" ${includeLong(i) ? "checked" : ""}><span>Incluir v\u00eddeos largos (&gt;10 s)</span></label>
        ${TRI("top", ico("star") + "TOP", i, topMode(i))}
        ${TRI("hype", ico("hype") + "HYPE", i, hypeMode(i))}
        ${TRI("like", ico("like") + "Me gusta", i, likeMode(i))}
        <div class="trirow spmix" data-mixrow="${i}" ${showMix(i) ? "" : "hidden"} title="Con varios filtros en Solo: exigir todos o basta con cualquiera"><span>Combinar</span><div class="seg tri" data-tri="mix" data-ti="${i}"><button type="button" data-v="" class="${anyOf(i) ? "" : "on"}">Todos</button><button type="button" data-v="or" class="${anyOf(i) ? "on" : ""}">Cualquiera</button></div></div>
        <label class="spall"><input type="checkbox" data-all="${i}" ${folders.every(f => (cfg.cells[i] || []).includes(f)) ? "checked" : ""}><span>Seleccionar todas</span></label>
        <div class="spchips">${folders.map(f => `<label class="spchip" data-name="${esc(f.toLowerCase())}"><input type="checkbox" data-i="${i}" data-f="${esc(f)}" ${(cfg.cells[i] || []).includes(f) ? "checked" : ""}><span>${esc(f)}</span></label>`).join("")}</div>
      </div>`).join("")}</div>
      <div class="spact"><button class="btn" id="spCancel2">Cancelar</button><button class="btn primary" id="spSave">Guardar y aplicar</button></div>`;
    const updCnt = () => panel.querySelectorAll(".spn").forEach(s => { const i = s.dataset.n; s.textContent = panel.querySelectorAll(`input[data-i="${i}"]:checked`).length + "/" + folders.length; });
    updCnt();
    panel.onchange = e => {
      const a = e.target.dataset.all;
      if (a !== undefined) { panel.querySelectorAll(`input[data-i="${a}"]`).forEach(x => { if (!x.closest(".spchip").hidden) x.checked = e.target.checked; }); updCnt(); return; }
      const i = e.target.dataset.i;
      if (i !== undefined) { const all = panel.querySelector(`input[data-all="${i}"]`), bx = [...panel.querySelectorAll(`input[data-i="${i}"]`)]; if (all) all.checked = bx.every(x => x.checked); updCnt(); }
    };
    panel.onclick = e => {
      const tb = e.target.closest("[data-tri] button");
      if (tb) {
        tb.parentElement.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === tb));
        const ti = tb.parentElement.dataset.ti;
        panel.querySelector(`[data-mixrow="${ti}"]`).hidden = !showMix(ti);
        return;
      }
      const sg = e.target.closest("[data-seg]");
      if (sg) { const box = sg.parentElement; box.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === sg)); panel.querySelector(`select[data-kind="${box.dataset.segfor}"]`).value = sg.dataset.seg; return; }
      const st = e.target.closest("[data-step]");
      if (st) { const inp = $(st.dataset.step === "n" ? "#spN" : "#spDur"); inp.value = Math.min(+inp.max, Math.max(+inp.min, (+inp.value || 0) + +st.dataset.d)); if (st.dataset.step === "n") inp.onchange(); }
    };
    $("#spQ").oninput = e => { const q = e.target.value.trim().toLowerCase(); panel.querySelectorAll(".spchip").forEach(c => c.hidden = !!q && !c.dataset.name.includes(q)); };
    const close = () => { panel.hidden = true; };
    $("#spCancel").onclick = close; $("#spCancel2").onclick = close;
    $("#spSave").onclick = async () => {
      const n = Math.min(9, Math.max(1, +$("#spN").value || 4));
      const cells2 = Array.from({ length: n }, (_, i) => [...panel.querySelectorAll(`input[data-i="${i}"]:checked`)].map(x => x.dataset.f));
      cfg = { n, dur: Math.min(120, Math.max(1, +$("#spDur").value || 4)), sort: $("#spSort").value, cells: cells2, top: Array.from({ length: n }, (_, i) => triVal("top", i)), hype: Array.from({ length: n }, (_, i) => triVal("hype", i)), like: Array.from({ length: n }, (_, i) => triVal("like", i)), kind: Array.from({ length: n }, (_, i) => panel.querySelector(`select[data-kind="${i}"]`).value), short: Array.from({ length: n }, (_, i) => panel.querySelector(`input[data-short="${i}"]`).checked), long: Array.from({ length: n }, (_, i) => panel.querySelector(`input[data-long="${i}"]`).checked), any: Array.from({ length: n }, (_, i) => triVal("mix", i) === "or") };
      await post("/api/splits_cfg", cfg);
      panel.hidden = true;
      build();
    };
    $("#spN").onchange = () => {
      const keep = Array.from({ length: cfg.n }, (_, i) => [...panel.querySelectorAll(`input[data-i="${i}"]:checked`)].map(x => x.dataset.f));
      cfg.n = Math.min(9, Math.max(1, +$("#spN").value || 4)); cfg.cells = keep; cfg.dur = +$("#spDur").value || cfg.dur; cfg.sort = $("#spSort").value; cfg.kind = Array.from({ length: cfg.n }, (_, i) => { const e = panel.querySelector(`select[data-kind="${i}"]`); return e ? e.value : "all"; }); cfg.top = Array.from({ length: cfg.n }, (_, i) => triVal("top", i)); cfg.hype = Array.from({ length: cfg.n }, (_, i) => triVal("hype", i)); cfg.like = Array.from({ length: cfg.n }, (_, i) => triVal("like", i));
      cfg.short = Array.from({ length: cfg.n }, (_, i) => { const e = panel.querySelector(`input[data-short="${i}"]`); return e ? e.checked : true; });
      cfg.long = Array.from({ length: cfg.n }, (_, i) => { const e = panel.querySelector(`input[data-long="${i}"]`); return e ? e.checked : true; });
      cfg.any = Array.from({ length: cfg.n }, (_, i) => triVal("mix", i) === "or");
      while (cfg.cells.length < cfg.n) cfg.cells.push([]);
      renderPanel();
    };
  }
  const toggleFs = () => { document.fullscreenElement ? document.exitFullscreen() : grid.requestFullscreen && grid.requestFullscreen(); };
  $("#spFs").onclick = toggleFs;
  $("#spCfg").onclick = () => { panel.hidden = !panel.hidden; if (!panel.hidden) renderPanel(); };
  const KEYS = [[["Espacio"], "Pausar / reanudar todos"], [["N"], "Siguiente en todos"], [["1", "\u2013", "9"], "Siguiente en ese split"], [["\u2190", "\u2192"], "Anterior / siguiente (split bajo el rat\u00f3n)"], [["B"], "Borrar (split bajo el rat\u00f3n; con 1 split, no hace falta)"], [["M"], "Sonido del split bajo el rat\u00f3n (fuera de ellos: silenciar todos)"], [["F"], "Pantalla completa"], [["Clic"], "Pausar ese split"], [["Doble clic"], "Siguiente en ese split"], [["?"], "Mostrar / ocultar esta ayuda"]];
  const KEYS1 = [[["A"], "Anterior (solo con 1 split)"], [["S"], "Siguiente (solo con 1 split)"], [["T"], "TOP (solo con 1 split)"], [["H"], "HYPE (solo con 1 split)"], [["G"], "Me gusta (solo con 1 split)"]];
  function toggleHelp(show) {
    const h = grid.querySelector(".sphelp");
    if (show === undefined) show = !h;
    if (!show) { if (h) h.remove(); return; }
    if (h) return;
    const d = document.createElement("div"); d.className = "sphelp";
    const keys = cfg.n === 1 ? KEYS.concat(KEYS1) : KEYS;
    d.innerHTML = `<div><h3>${ico("keyboard")}Atajos de teclado</h3><dl>${keys.map(([ks, txt]) => `<dt>${ks.map(x => x === "\u2013" ? x : `<kbd>${x}</kbd>`).join(" ")}</dt><dd>${txt}</dd>`).join("")}</dl><small>Pulsa ? o Esc para cerrar</small></div>`;
    d.onclick = e => { e.stopPropagation(); d.remove(); };
    grid.appendChild(d);
  }
  $("#spKeys").onclick = () => toggleHelp();
  function onKey(e) {
    if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key, hov = cells[hoverIdx];
    const one = cfg.n === 1 && cells[0], act1 = one && { a: "prev", s: "next", t: "top", h: "hype", g: "like", b: "del" }[k.toLowerCase()];
    if (act1) { e.preventDefault(); if (!e.repeat || act1 === "prev" || act1 === "next") one[act1](); return; }
    if (k === "f" || k === "F") toggleFs();
    else if (k === "n" || k === "N") cells.forEach(c => c.next());
    else if (k === " ") { e.preventDefault(); const pause = cells.some(c => !c.paused()); cells.forEach(c => c.setPaused(pause)); }
    else if (/^[1-9]$/.test(k)) { const c = cells[+k - 1]; if (c) c.next(); }
    else if (k === "ArrowRight" && hov) { e.preventDefault(); hov.next(); }
    else if (k === "ArrowLeft" && hov) { e.preventDefault(); hov.prev(); }
    else if ((k === "b" || k === "B") && hov) { e.preventDefault(); if (!e.repeat) hov.del(); }
    else if (k === "m" || k === "M") { if (hov) hov.setMuted(!hov.muted()); else cells.forEach(c => c.setMuted(true)); }
    else if (k === "?") toggleHelp();
    else if (k === "Escape") toggleHelp(false);
  }
  document.addEventListener("keydown", onKey);
  build();
}

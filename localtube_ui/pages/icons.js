export async function iconsPage({ $, api, cleanups, enc, esc, post, toast, view }) {
  let active = true;
  cleanups.push(() => { active = false; });
  view.innerHTML = '<div class="empty"><b>Buscando iconos…</b></div>';
  const r = await api("/api/icons");
  if (!active) return;
  const items = r.items || [];
  if (!items.length) { view.innerHTML = '<div class="empty"><b>No hay iconos</b>No se encontró ningún archivo .ico en las carpetas.</div>'; return; }
  const iconUrl = it => `/icon-file/${it.ri}/${it.rel.split("/").map(enc).join("/")}`;
  view.innerHTML = `<div class="page"><div class="h2">Iconos <small id="icoCount">${items.length}</small>
    <label class="icotoday"><input type="checkbox" id="icoToday"${localStorage.lt_ico_today === "1" ? " checked" : ""}> Modificados hoy</label>
    <select class="icofolder" id="icoFolder" title="Filtrar por carpeta"><option value="">Todas las carpetas</option>${[...new Set(items.map(it => it.folder))].map(f => `<option value="${esc(f)}">${esc(f)} (${items.filter(it => it.folder === f).length})</option>`).join("")}</select>
    <button class="btn del" id="icoFaces" title="Borra los iconos repetidos de cada subcarpeta (primero los de ico bak), los que no tengan claramente una cara de mujer y los de una persona distinta a la que predomina en su carpeta, y deja como mucho 10 iconos en cada ico bak">Borrado inteligente</button>
    <button class="btn del" id="icoDelSel" hidden>Borrar seleccionados (<span>0</span>)</button>
    <button class="btn" id="icoClearSel" hidden>Quitar selección</button></div>
    <div class="icohint">Haz clic en los iconos para seleccionarlos (Mayús+clic selecciona un rango).</div>
    <div class="icofaces" id="icoFacesPanel" hidden></div>
    <div class="icogrid">${items.map((it, i) => `
    <div class="icocard" data-i="${i}" title="${esc(it.rel)}">
      <img src="${iconUrl(it)}" loading="lazy" alt="">
      <div class="n">${esc(it.folder)}</div>
      <div class="d">${it.bak ? '<span class="icobak">ico bak</span> ' : ""}${esc(it.name)}</div>
      <button class="btn del" data-del="${i}">Borrar</button>
    </div>`).join("")}</div></div>`;
  const grid = view.querySelector(".icogrid"), delSel = $("#icoDelSel"), clearSel = $("#icoClearSel"), today = $("#icoToday"), folderSel = $("#icoFolder");
  if ([...folderSel.options].some(o => o.value && o.value === localStorage.lt_ico_folder)) folderSel.value = localStorage.lt_ico_folder;
  const sel = new Set();
  let last = null;
  const visibleCards = () => [...grid.querySelectorAll(".icocard:not([hidden])")];
  const refresh = () => {
    $("#icoCount").textContent = visibleCards().length;
    delSel.hidden = clearSel.hidden = !sel.size;
    delSel.querySelector("span").textContent = sel.size;
  };
  const applyFilter = () => {
    const start = new Date(); start.setHours(0, 0, 0, 0);
    const from = start.getTime() / 1000, to = from + 86400;
    grid.querySelectorAll(".icocard").forEach(card => {
      const it = items[+card.dataset.i], m = it.mtime;
      const hide = (today.checked && !(m >= from && m < to)) || (folderSel.value && it.folder !== folderSel.value);
      card.hidden = hide;
      if (hide) setSel(card, false);
    });
    refresh();
  };
  today.addEventListener("change", () => { localStorage.lt_ico_today = today.checked ? "1" : ""; applyFilter(); });
  folderSel.addEventListener("change", () => { localStorage.lt_ico_folder = folderSel.value; applyFilter(); });
  const setSel = (card, on) => {
    const i = +card.dataset.i;
    on ? sel.add(i) : sel.delete(i);
    card.classList.toggle("sel", on);
  };
  const remove = async idx => {
    let ok = 0, fail = null;
    for (const i of idx) {
      const it = items[i];
      const res = await post("/api/icon-delete", { ri: it.ri, rel: it.rel });
      if (!res.ok) { fail = res.error || "Error"; continue; }
      ok++;
      sel.delete(i);
      grid.querySelector(`.icocard[data-i="${i}"]`)?.remove();
    }
    refresh();
    if (fail) toast("⚠ " + fail);
    else toast(ok === 1 ? "🗑 Icono borrado (enviado a la papelera)" : `🗑 ${ok} iconos borrados (enviados a la papelera)`);
  };
  grid.addEventListener("click", async e => {
    const b = e.target.closest("[data-del]");
    if (b) { b.disabled = true; await remove([+b.dataset.del]); b.disabled = false; return; }
    const card = e.target.closest(".icocard");
    if (!card) return;
    const on = !card.classList.contains("sel");
    if (e.shiftKey && last && last.isConnected && !last.hidden) {
      const cards = visibleCards();
      const [a, z] = [cards.indexOf(last), cards.indexOf(card)].sort((x, y) => x - y);
      cards.slice(a, z + 1).forEach(c => setSel(c, on));
    } else setSel(card, on);
    last = card;
    refresh();
  });
  clearSel.addEventListener("click", () => { grid.querySelectorAll(".icocard.sel").forEach(c => setSel(c, false)); refresh(); });
  delSel.addEventListener("click", async () => {
    delSel.disabled = true;
    await remove([...sel]);
    delSel.disabled = false;
  });
  applyFilter();
  const facesBtn = $("#icoFaces"), facesPanel = $("#icoFacesPanel");
  let facesTimer = null, facesWasRunning = false;
  cleanups.push(() => clearTimeout(facesTimer));
  const drawFaces = st => {
    facesBtn.disabled = st.running;
    facesBtn.textContent = st.running ? "Borrado inteligente en marcha…" : "Borrado inteligente";
    if (!st.running && !st.finished) { facesPanel.hidden = true; return; }
    facesPanel.hidden = false;
    const pct = st.total ? Math.round(st.done * 100 / st.total) : 100;
    facesPanel.innerHTML = `<div class="icofaces-head"><b>${st.running ? `${esc(st.phase || "")}${st.total ? ` ${st.done}/${st.total} (${pct}%)` : ""}` : `Borrado inteligente: ${esc((st.phase || "terminado").toLowerCase())}`}</b>
      <span>🗑 ${st.deleted} borrados (${st.dupes} repetidos · ${st.nofaces} sin cara de mujer · ${st.others} otra persona${st.excess ? ` · ${st.excess} sobrantes en ico bak` : ""}) · ✓ ${st.kept} con cara de mujer${st.cached ? ` · ${st.cached} ya revisados antes` : ""}${st.skipped ? ` · ${st.skipped} omitidos` : ""}</span>
      ${st.running ? '<button class="btn" id="icoFacesStop">Detener</button>' : '<button class="btn" id="icoFacesHide">Cerrar</button>'}</div>
      ${st.running ? `<div class="icofaces-bar"><i style="width:${pct}%"></i></div><small>${esc(st.current || "")}</small>` : ""}
      ${st.error ? `<small class="icofaces-err">⚠ ${esc(st.error)}</small>` : ""}
      ${st.removed && st.removed.length ? `<details><summary>Iconos borrados (${st.removed.length})</summary><ul>${st.removed.slice().reverse().map(x => `<li>${esc(x.rel)} <small>· ${esc(x.reason)}</small></li>`).join("")}</ul></details>` : ""}`;
    const stop = $("#icoFacesStop");
    if (stop) stop.onclick = () => { stop.disabled = true; post("/api/icon-smart-stop", {}); };
    const hide = $("#icoFacesHide");
    if (hide) hide.onclick = () => { facesPanel.hidden = true; };
  };
  const pollFaces = async () => {
    const st = await api("/api/icon-smart-status");
    if (!active) return;
    drawFaces(st);
    if (st.running) { facesWasRunning = true; facesTimer = setTimeout(pollFaces, 1000); return; }
    if (facesWasRunning) {
      facesWasRunning = false;
      if (st.deleted) {
        const gone = new Set(st.removed.map(x => x.rel));
        grid.querySelectorAll(".icocard").forEach(card => { if (gone.has(items[+card.dataset.i].rel)) { setSel(card, false); card.remove(); } });
        refresh();
      }
      toast(`Borrado inteligente terminado: ${st.deleted} iconos borrados`);
    }
  };
  facesBtn.addEventListener("click", async () => {
    facesBtn.disabled = true;
    const res = await post("/api/icon-smart-start", {});
    if (!res.ok) { toast("⚠ " + (res.error || "Error")); facesBtn.disabled = false; return; }
    facesWasRunning = true;
    pollFaces();
  });
  api("/api/icon-smart-status").then(st => { if (!active) return; if (st.running) { facesWasRunning = true; pollFaces(); } else drawFaces({ ...st, finished: 0 }); });
}

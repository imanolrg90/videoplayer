export async function duplicatesPage({ $, ago, api, cleanups, esc, fmtSize, post, toast, view }) {
  const kindLabel = (k, other = "Foto") => ({ video: "Vídeo", foto: "Foto", icono: "Icono" })[k] || other;
  document.title = "Repetidos - LocalTube";
  view.innerHTML = '<div class="page dup-page"><div class="h2">Vídeos y fotos repetidos</div><section class="dup-progress" id="dupProgress"><div class="dup-progress-head"><b id="dupPhase">Preparando búsqueda...</b><span class="dup-head-actions"><button class="btn dup-pause" id="dupPause" type="button">⏸ Pausar</button><span id="dupPercent">0%</span></span></div><div class="dup-progress-track"><i id="dupProgressBar"></i></div><div class="dup-progress-detail" id="dupDetail"></div><div class="dup-progress-current" id="dupCurrent"></div><div class="dup-workers" id="dupWorkers"></div></section><section class="dup-rescan"><form id="dupRescanForm"><label for="dupRescanFolder">🔁 Repetir una carpeta entera</label><select id="dupRescanFolder"><option value="">Cargando carpetas…</option></select><button class="btn" type="submit" id="dupRescanBtn" title="Analiza ahora desde cero todos los archivos de la carpeta elegida y sus subcarpetas">Repetir carpeta</button></form><p class="dup-rescan-hint">Inicia ahora un nuevo análisis de todos los archivos de la carpeta elegida, incluidas sus subcarpetas.</p><div class="dup-rescan-status" id="dupRescanStatus" aria-live="polite"></div></section><p class="dup-status" id="dupStatus"></p><div class="dup-status" id="dupReview"></div><div class="dup-groups" id="dupGroups"></div><details class="dup-dismissed" id="dupDismissedBox" hidden><summary id="dupDismissedSum"></summary><div id="dupDismissedList"></div></details><section class="dup-inventory"><div class="dup-inventory-head"><div><h2>Todos los archivos analizados</h2><p>Ordena por cualquier columna. Los SHA-256 no calculados aparecen como pendientes.</p></div><label>Filas por página <select id="dupPageSize"><option value="25">25</option><option value="50" selected>50</option><option value="100">100</option></select></label></div><form class="dup-search" id="dupSearchForm"><button type="submit" title="Buscar" aria-label="Buscar">🔍</button><input type="search" id="dupSearch" placeholder="Buscar por nombre, carpeta o hash..." autocomplete="off"></form><div class="dup-table-wrap" id="dupTable"></div><div class="dup-pager" id="dupPager"></div></section></div>';
  const progress = $("#dupProgress"), phase = $("#dupPhase");
  progress.insertAdjacentHTML("afterend", `<section class="dup-rescan dup-worker-settings">
    <form id="dupWorkerForm">
      <label for="dupWorkerCount">Hilos de análisis</label>
      <input id="dupWorkerCount" type="number" min="1" max="32" step="1" required disabled>
      <button class="btn" type="submit" id="dupWorkerSave" disabled>Guardar</button>
    </form>
    <p class="dup-rescan-hint">Entre 1 y 32. Se aplica en la siguiente pasada; más hilos consumen más recursos.</p>
  </section>`);
  const progressToggle = document.createElement("button");
  progressToggle.type = "button";
  progressToggle.id = "dupProgressToggle";
  progressToggle.className = "dup-progress-toggle";
  progressToggle.setAttribute("aria-expanded", "false");
  progressToggle.setAttribute("aria-controls", "dupProgressBar dupDetail dupCurrent dupWorkers");
  phase.replaceWith(progressToggle);
  progressToggle.append(phase);
  progress.classList.add("is-collapsed");
  let alive = true, busy = false, pausedNow = false, reviewRunning = false, lastReprocess = {};
  let workersDirty = false, workersSaving = false;
  let timer, lastGroupsScan = -1, lastGroupFetch = 0, groupsBusy = false;
  const pendingDeleteIds = new Set();
  const inventory = { page: 1, pageSize: 50, sort: "name", direction: "asc", q: "", request: 0, scan: -1, lastFetch: 0 };
  let searchTimer;
  const inventoryColumns = [
    ["name", "Archivo"], ["folder", "Carpeta"], ["kind", "Tipo"], ["hash", "SHA-256"],
    ["duration", "Duración"], ["size", "Tamaño"], ["resolution", "Resolución"], ["modified", "Modificado"],
  ];
  cleanups.push(() => {
    alive = false;
    clearInterval(timer);
    clearTimeout(searchTimer);
    view.removeEventListener("input", onSearchInput);
    view.removeEventListener("input", onWorkerInput);
    view.removeEventListener("submit", onSearchSubmit);
    view.removeEventListener("submit", onRescanSubmit);
    view.removeEventListener("submit", onWorkerSubmit);
    view.removeEventListener("click", onClick);
    view.removeEventListener("change", onInventoryChange);
  });

  function formatDuration(value) {
    if (value == null || !Number.isFinite(Number(value)) || Number(value) <= 0) return "—";
    const seconds = Math.floor(Number(value));
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}` :
      `${minutes}:${String(seconds % 60).padStart(2, "0")}`;
  }

  function renderInventory(data) {
    const table = $("#dupTable"), pager = $("#dupPager");
    const sortMark = key => inventory.sort === key ? (inventory.direction === "asc" ? " ▲" : " ▼") : "";
    const head = inventoryColumns.map(([key, label]) =>
      `<th aria-sort="${inventory.sort === key ? (inventory.direction === "asc" ? "ascending" : "descending") : "none"}"><button type="button" data-inv-sort="${key}">${label}${sortMark(key)}</button></th>`
    ).join("");
    const body = data.items.map(file => `<tr>
      <td title="${esc(file.path)}">${esc(file.name)}</td><td>${esc(file.folder)}</td>
      <td>${kindLabel(file.kind)}</td>
      <td class="dup-hash" title="${file.sha256 ? esc(file.sha256) : "Hash no calculado"}">${file.sha256 ? esc(file.sha256) : '<span class="dup-pending">Pendiente</span>'}</td>
      <td>${formatDuration(file.duration)}</td><td>${fmtSize(file.size)}</td>
      <td>${file.width && file.height ? `${file.width} × ${file.height}` : "—"}</td>
      <td>${file.mtime ? esc(new Date(file.mtime * 1000).toLocaleString()) : "—"}</td>
      <td><button class="btn dup-hash-btn" type="button" data-inv-hash="${esc(file.id)}" title="${file.sha256 ? "Recalcular hash" : "Calcular hash"}" aria-label="${file.sha256 ? "Recalcular hash" : "Calcular hash"}">▶</button></td>
    </tr>`).join("");
    table.innerHTML = data.items.length
      ? `<table class="dup-inventory-table"><thead><tr>${head}<th></th></tr></thead><tbody>${body}</tbody></table>`
      : `<div class="empty dup-inventory-empty">${inventory.q ? "Ningún archivo coincide con la búsqueda." : "Todavía no hay archivos analizados."}</div>`;
    const start = data.total ? (data.page - 1) * data.page_size + 1 : 0;
    const end = Math.min(data.page * data.page_size, data.total);
    pager.innerHTML = `<span>${start}–${end} de ${data.total} archivos</span><div><button class="btn" type="button" data-inv-page="${data.page - 1}" ${data.page <= 1 ? "disabled" : ""}>Anterior</button><span>Página ${data.page} de ${Math.max(1, data.pages)}</span><button class="btn" type="button" data-inv-page="${data.page + 1}" ${data.page >= data.pages ? "disabled" : ""}>Siguiente</button></div>`;
  }

  async function refreshInventory() {
    const request = ++inventory.request;
    inventory.lastFetch = Date.now();
    const query = new URLSearchParams({
      page: inventory.page, page_size: inventory.pageSize,
      sort: inventory.sort, direction: inventory.direction, q: inventory.q,
    });
    try {
      const data = await api("/api/duplicate-files?" + query);
      if (alive && request === inventory.request) renderInventory(data);
    } catch (error) {
      if (alive && request === inventory.request) $("#dupTable").textContent = "No se pudo cargar el inventario: " + error.message;
    }
  }

  async function loadRescanFolders() {
    const select = $("#dupRescanFolder");
    if (!select) return;
    try {
      const r = await api("/api/duplicate-folders");
      if (!alive) return;
      const current = select.value;
      const folders = r.folders || [];
      select.innerHTML = '<option value="">Elige una carpeta…</option>' + folders.map(f =>
        `<option value="${esc(f.path)}">${esc(f.path)} (${f.count} archivo${f.count === 1 ? "" : "s"})</option>`).join("");
      if (current) select.value = current;
    } catch (error) {
      if (alive) select.innerHTML = '<option value="">No se pudieron cargar las carpetas</option>';
    }
  }

  function statBadges(f) {
    const s = f.stats;
    if (!s) return f.kind === "video" ? '<span class="dup-badges"><i>Fuera de la biblioteca</i></span>' : "";
    const items = [];
    if (s.top) items.push('<i class="is-top">⭐ Top</i>');
    if (s.liked > 0) items.push("<i>👍 Me gusta</i>");
    else if (s.liked < 0) items.push("<i>👎 No me gusta</i>");
    if (s.cheers) items.push(`<i>🎉 ${s.cheers} cheers</i>`);
    if (s.hype) items.push(`<i>🔥 ${s.hype} hype</i>`);
    if (s.views) items.push(`<i>👁 ${s.views}</i>`);
    return `<span class="dup-badges">${items.join("") || "<i>Sin valoraciones</i>"}</span>`;
  }

  function showGroups(groups, dismissed) {
    const host = $("#dupGroups");
    const visibleGroups = groups.map(group => {
      const files = group.files.filter(file => !pendingDeleteIds.has(file.id));
      return { ...group, files, size: files.reduce((total, file) => total + file.size, 0) };
    }).filter(group => group.files.length > 1);
    const restore = dismissed ? `<div class="dup-restore"><span>${dismissed} grupo${dismissed === 1 ? "" : "s"} descartado${dismissed === 1 ? "" : "s"}.</span> <button class="btn" type="button" data-duprestore>Restaurar descartados</button> <button class="btn" type="button" data-dupreview title="Compara a fondo, uno por uno, los pares descartados y recupera los que sí son repetidos">${reviewRunning ? "⏹ Detener revisión" : "🔎 Revisar descartados a fondo"}</button></div>` : "";
    host.innerHTML = restore + (visibleGroups.length ? visibleGroups.map(g => `<section class="dup-group">
      <h3>${esc(g.match)} <small>${g.files.length} archivos · ${fmtSize(g.size)}</small>
        <button class="btn dup-compare" type="button" data-dupcompare title="Ver todos los archivos del grupo a la vez, a tamaño grande">🔍 Ver todos juntos</button>
        <button class="btn dup-keep" type="button" data-dupkeep="${g.files.map(f => esc(f.id)).join(",")}" title="Quiero conservarlos todos: no son repetidos y no volverán a proponerse, ni al revisar a fondo">✔ Conservar todos</button>
        <button class="btn dup-dismiss" type="button" data-dupdismiss="${g.files.map(f => esc(f.id)).join(",")}" title="Ocultar este grupo por ahora; se puede revisar a fondo más tarde desde Descartados">✖ Descartar (falso parecido)</button></h3>
      <div class="dup-files">${g.files.map(f => `<article class="dup-file" data-dup-id="${esc(f.id)}">
        <div class="dup-preview">${f.src ? `<img loading="lazy" src="${esc(f.src)}" alt="">` : `<span>${f.kind === "video" ? "🎞" : "🖼"}</span>`}</div>
        <div class="dup-meta"><b title="${esc(f.name)}">${esc(f.name)}</b><small>${esc(f.path)}</small><small>${kindLabel(f.kind)} · ${fmtSize(f.size)}${f.kind === "video" ? ` · ⏱ ${formatDuration(f.duration)}` : ""}</small>${statBadges(f)}</div>
        <div class="dup-actions"><button class="btn dup-play" data-dupplay="${esc(f.id)}" data-kind="${f.kind}" data-vid="${esc(f.vid || "")}" data-name="${esc(f.name)}">▶ Reproducir</button>
        <button class="btn dup-delete${f.id === g.recommended_delete ? " dup-delete-recommended" : ""}" data-dupdel="${esc(f.id)}"${f.id === g.recommended_delete ? ' title="Recomendado para borrar: conserva el archivo de mayor calidad y, en caso de empate, el más valorado"' : ""}>🗑 Papelera${f.id === g.recommended_delete ? " · recomendado" : ""}</button></div>
      </article>`).join("")}</div>
    </section>`).join("") : pendingDeleteIds.size
      ? '<div class="dup-status" role="status">Enviando archivo a la Papelera…</div>'
      : '<div class="empty"><b>Aún no se han encontrado repetidos</b>Los vídeos idénticos se envían automáticamente a la papelera, conservando el más antiguo y su historial combinado. Los fragmentos coincidentes y las fotos se revisan manualmente.</div>');
  }

  function renderDismissed(packs) {
    const box = $("#dupDismissedBox");
    box.hidden = !packs.length;
    $("#dupDismissedSum").textContent = `Descartados (${packs.length} pack${packs.length === 1 ? "" : "s"})`;
    $("#dupDismissedList").innerHTML = packs.map(p => `<section class="dup-group" data-rp-pack="${esc(p.pack)}">
      <h3>Pack descartado <small>${p.files.length} archivos</small>
        <button class="btn dup-compare" type="button" data-dupcompare title="Ver todos los archivos del pack a la vez, a tamaño grande">🔍 Ver todos juntos</button>
        <button class="btn dup-keep" type="button" data-dupkeep="${p.files.map(f => esc(f.id)).join(",")}" title="Quiero conservarlos todos: no son repetidos y no volverán a proponerse">✔ Conservar todos</button>
        <button class="btn dup-reprocess" type="button" data-dupreprocess="${p.files.map(f => esc(f.id)).join(",")}" title="Comparar a fondo solo los archivos de este pack, sin pasar por el flujo principal">🔁 Reprocesar</button></h3>
      <div class="dup-files">${p.files.map(f => `<article class="dup-file">
        <div class="dup-preview">${f.src ? `<img loading="lazy" src="${esc(f.src)}" alt="">` : `<span>${f.kind === "video" ? "??" : "??"}</span>`}</div>
        <div class="dup-meta"><b title="${esc(f.name)}">${esc(f.name)}</b><small>${esc(f.path)}</small><small>${f.kind === "video" ? "V?deo" : f.kind === "foto" ? "Foto" : f.kind === "icono" ? "Icono" : ""}${f.size ? ` ? ${fmtSize(f.size)}` : ""}${f.kind === "video" ? ` ? ? ${formatDuration(f.duration)}` : ""}${f.missing ? " ? ? no disponible" : ""}</small></div>
        <div class="dup-actions">${f.missing ? "" : `<button class="btn dup-play" data-dupplay="${esc(f.id)}" data-kind="${f.kind}" data-vid="${esc(f.vid || "")}" data-name="${esc(f.name)}">? Reproducir</button>`}</div>
      </article>`).join("")}</div>
      <div class="dup-status" data-rp-status></div>
    </section>`).join("");
    applyReprocess(lastReprocess);
  }

  function applyReprocess(map) {
    lastReprocess = map || {};
    document.querySelectorAll("[data-rp-pack]").forEach(sec => {
      const r = lastReprocess[sec.dataset.rpPack];
      const btn = sec.querySelector("[data-dupreprocess]");
      const out = sec.querySelector("[data-rp-status]");
      if (!r) { btn.disabled = false; out.innerHTML = ""; return; }
      btn.disabled = !!r.running;
      btn.textContent = r.running ? "⏳ Reprocesando..." : "🔁 Reprocesar";
      const icon = { match: "? repetidos", different: "? distintos", skipped: "? no comprobado", missing: "archivo eliminado" };
      const lines = (r.results || []).map(x => `<li>${esc(x.a)} ? ${esc(x.b)} ? ${icon[x.state] || ""}${x.detail ? ` (${esc(x.detail)})` : ""}</li>`).join("");
      const head = r.running
        ? `Reprocesando: ${esc(r.step || "")}`
        : r.error ? esc(r.error)
        : r.found ? `Reprocesado: ${r.found} par${r.found === 1 ? "" : "es"} recuperado${r.found === 1 ? "" : "s"} (vuelve a la lista de repetidos).${r.removed ? ` ${r.removed} archivo${r.removed === 1 ? "" : "s"} inexistente${r.removed === 1 ? "" : "s"} eliminado${r.removed === 1 ? "" : "s"} del índice.` : ""}`
        : r.rejected ? `Reprocesado: ${r.rejected} pares no repetidos retirados de descartados.${r.removed ? ` ${r.removed} archivo${r.removed === 1 ? "" : "s"} inexistente${r.removed === 1 ? "" : "s"} eliminado${r.removed === 1 ? "" : "s"} del índice.` : ""}`
        : r.removed ? `Reprocesado: ${r.removed} registro${r.removed === 1 ? "" : "s"} de archivo${r.removed === 1 ? "" : "s"} inexistente${r.removed === 1 ? "" : "s"} eliminado${r.removed === 1 ? "" : "s"} del índice.`
        : "Reprocesado: no se pudieron comprobar los pares; permanecen en descartados.";
      out.innerHTML = `${head}${lines ? `<ul>${lines}</ul>` : ""}`;
    });
  }

  function updateReview(st) {
    const prev = lastReprocess;
    applyReprocess(st.reprocess);
    const justFinished = Object.keys(lastReprocess).some(k =>
      !lastReprocess[k].running && lastReprocess[k].finished &&
      (!prev[k] || prev[k].running || prev[k].finished !== lastReprocess[k].finished));
    if (justFinished) refreshGroups();
    const host = $("#dupReview");
    const wasRunning = reviewRunning;
    reviewRunning = !!st.review_running;
    document.querySelectorAll("[data-dupreview]").forEach(b => {
      b.textContent = reviewRunning ? "⏹ Detener revisión" : "🔎 Revisar descartados a fondo";
    });
    if (!reviewRunning && !st.review_finished) { host.innerHTML = ""; return; }
    const matches = Array.isArray(st.review_matches) ? st.review_matches : [];
    const head = reviewRunning
      ? `Revisión a fondo: ${st.review_done || 0} de ${st.review_total || 0} pares${st.review_current ? ` · ${esc(st.review_current)}` : ""}${st.review_step ? ` · ${esc(st.review_step)}` : ""}`
      : `Revisión a fondo terminada: ${st.review_found || 0} par${st.review_found === 1 ? "" : "es"} recuperado${st.review_found === 1 ? "" : "s"}; ${st.review_rejected || 0} par${st.review_rejected === 1 ? "" : "es"} confirmado${st.review_rejected === 1 ? "" : "s"} como no repetido${st.review_rejected === 1 ? "" : "s"} y oculto${st.review_rejected === 1 ? "" : "s"}${st.review_skipped ? `, ${st.review_skipped} no se pudieron comprobar` : ""}.`;
    const rejected = Array.isArray(st.review_nonmatches) ? st.review_nonmatches : [];
    const results = [...matches.map(m => `Recuperado: ${m}`), ...rejected.map(m => `No repetido: ${m}`)];
    host.innerHTML = `${head}${st.review_error ? `<br>${esc(st.review_error)}` : ""}${results.length ? `<ul>${results.map(m => `<li>${esc(m)}</li>`).join("")}</ul>` : ""}`;
    if (wasRunning && !reviewRunning) refreshGroups();
  }

  function updateProgress(st, playing) {
    updateReview(st);
    const folderScan = st.duplicate_folder_scan || {};
    const rescanButton = $("#dupRescanBtn");
    const rescanStatus = $("#dupRescanStatus");
    rescanButton.disabled = !!folderScan.running;
    rescanButton.textContent = folderScan.running
      ? folderScan.queued ? "En cola…" : "Analizando…"
      : "Repetir carpeta";
    if (folderScan.running) {
      rescanStatus.classList.remove("is-error", "is-done");
      rescanStatus.textContent = folderScan.queued
        ? `Análisis en cola para ${folderScan.folder}; comenzará al terminar la pasada actual.`
        : `${st.duplicate_paused ? "Análisis pausado" : playing ? "Esperando a que termine el vídeo" : folderScan.phase || "Analizando"}: ${folderScan.folder}` +
          (folderScan.total
            ? ` · ${folderScan.scanned || 0} de ${folderScan.total} archivos`
            : " · Buscando archivos…");
    } else if (folderScan.error) {
      rescanStatus.classList.add("is-error");
      rescanStatus.classList.remove("is-done");
      rescanStatus.textContent = `No se pudo completar el análisis de ${folderScan.folder}: ${folderScan.error}`;
    } else if (folderScan.finished) {
      rescanStatus.classList.remove("is-error");
      rescanStatus.classList.add("is-done");
      rescanStatus.textContent = `${folderScan.phase || "Análisis completado"}: ${folderScan.folder} · ${folderScan.scanned || 0} archivos analizados.`;
    } else {
      rescanStatus.classList.remove("is-error", "is-done");
      rescanStatus.textContent = "";
    }
    const total = st.duplicate_total || 0, scanned = st.duplicate_scanned || 0;
    const currentPercent = Number.isFinite(st.duplicate_current_percent) ? st.duplicate_current_percent : null;
    const percent = total ? Math.min(100, Math.floor((scanned + (currentPercent || 0) / 100) * 100 / total)) : 0;
    const running = st.duplicate_scanning;
    const paused = !!st.duplicate_paused;
    pausedNow = paused;
    $("#dupPause").textContent = paused ? "▶ Reanudar" : "⏸ Pausar";
    $("#dupPause").title = paused ? "Reanudar la búsqueda de repetidos" : "Pausar la búsqueda de repetidos";
    $("#dupProgress").classList.toggle("is-idle", !running && !playing);
    $("#dupPhase").textContent = paused
      ? "Búsqueda pausada por ti"
      : playing
      ? "Búsqueda pausada mientras se reproduce un vídeo"
      : st.duplicate_phase || (running ? "Trabajando..." : st.duplicate_last_scan ? "En espera del siguiente análisis" : "Preparando búsqueda...");
    $("#dupPercent").textContent = total ? `${percent}%` : running ? "…" : "0%";
    $("#dupProgressBar").style.width = `${percent}%`;
    $("#dupProgressBar").classList.toggle("indeterminate", running && !total);
    $("#dupDetail").textContent = total
      ? `${scanned} de ${total} archivos analizados${currentPercent !== null ? ` · ${currentPercent}% de lectura del archivo actual` : ""}`
      : running ? `${scanned} archivos encontrados hasta ahora` : "La búsqueda se inicia al quedar libre el reproductor.";
    const current = st.duplicate_current_file;
    $("#dupCurrent").textContent = st.duplicate_error
      ? `Aviso: ${st.duplicate_error}${current ? ` · En: ${current}` : ""}`
      : current
      ? `${kindLabel(st.duplicate_current_kind, "Carpeta")} actual: ${current}${st.duplicate_current_step ? ` · ${st.duplicate_current_step}` : ""}`
      : st.duplicate_last_scan ? `Última búsqueda completada ${ago(st.duplicate_last_scan)}.` : "";
    const workers = Array.isArray(st.duplicate_active) ? st.duplicate_active : [];
    $("#dupWorkers").innerHTML = workers.length > 1
      ? `<b class="dup-workers-title">Archivos procesándose en paralelo (${workers.length})</b>${workers.map(item => {
        const kind = kindLabel(item.kind);
        const progress = Number.isFinite(item.percent) ? ` · ${item.percent}%` : "";
        return `<div class="dup-worker"><span>${kind}: ${esc(item.path || "")}</span><small>${esc(item.step || "En cola")}${progress}</small></div>`;
      }).join("")}`
      : "";
  }

  async function refreshGroups() {
    if (groupsBusy || !alive) return;
    groupsBusy = true;
    try {
      const r = await api("/api/duplicates");
      if (!alive) return;
      if (!r.groups) throw new Error(r.error || "Respuesta no válida del servidor");
      showGroups(r.groups, r.dismissed || 0);
      try { renderDismissed((await api("/api/duplicate-dismissed")).packs || []); } catch (error) { }
      lastGroupsScan = r.status.duplicate_last_scan || 0;
      lastGroupFetch = Date.now();
      const comparisons = r.video_fragments
        ? "También detecta fragmentos de vídeo de al menos 5 segundos dentro de vídeos más largos."
        : "Sin FFmpeg: solo se comparan vídeos idénticos.";
      $("#dupStatus").textContent = [comparisons,
        r.similar_photos ? "También se comparan fotos visualmente parecidas." : "",
        r.fragments_computing ? "Comparando fragmentos de vídeo en segundo plano; los grupos se actualizarán al terminar." : "",
        r.status.duplicate_error]
        .filter(Boolean).join(" ");
      if (r.fragments_computing) setTimeout(() => { if (alive) refreshGroups(); }, 5000);
    } catch (error) {
      if (alive) $("#dupStatus").textContent = "No se pudo cargar la lista de repetidos: " + error.message;
    } finally {
      groupsBusy = false;
    }
  }

  async function refresh() {
    if (busy || !alive) return;
    busy = true;
    try {
      const r = await api("/api/duplicate-status");
      if (!alive) return;
      const st = r.status || {};
      updateProgress(st, r.playing);
      if (!workersDirty && !workersSaving) $("#dupWorkerCount").value = r.workers;
      if (!workersSaving) {
        $("#dupWorkerCount").disabled = false;
        $("#dupWorkerSave").disabled = false;
      }
      const scanId = st.duplicate_last_scan || 0;
      if (inventory.scan !== scanId && scanId) {
        inventory.scan = scanId;
        refreshInventory();
        loadRescanFolders();
      } else if (st.duplicate_scanning && Date.now() - inventory.lastFetch > 5000) {
        refreshInventory();
      }
      if (lastGroupsScan < 0 || scanId !== lastGroupsScan ||
          Date.now() - lastGroupFetch > (st.duplicate_scanning ? 5000 : 30000)) {
        refreshGroups();
      }
    } catch (error) {
      if (alive) $("#dupPhase").textContent = "No se pudo consultar el progreso: " + error.message;
    } finally {
      busy = false;
    }
  }

  function closePreview() {
    const old = document.getElementById("dupPreviewModal");
    if (!old) return;
    old.querySelectorAll("video").forEach(media => { media.pause(); media.removeAttribute("src"); media.load(); });
    old.remove();
  }

  function openPreview(button) {
    closePreview();
    const id = button.dataset.dupplay, name = button.dataset.name || "";
    const modal = document.createElement("div");
    modal.id = "dupPreviewModal";
    modal.className = "dup-modal";
    const body = button.dataset.kind === "video"
      ? `<video controls autoplay src="/duplicate-media/${encodeURIComponent(id)}"></video>`
      : `<img src="/duplicate-media/${encodeURIComponent(id)}" alt="">`;
    modal.innerHTML = `<div class="dup-modal-box"><div class="dup-modal-head"><b>${esc(name)}</b><button class="btn" type="button" data-dupclose>✕ Cerrar</button></div>${body}</div>`;
    const video = modal.querySelector("video");
    if (video && button.dataset.vid) {
      video.addEventListener("error", () => {
        if (video.dataset.fallback) return;
        video.dataset.fallback = "1";
        video.src = `/transcode/${button.dataset.vid}?pv=1`;
        video.play().catch(() => { });
      });
    }
    view.appendChild(modal);
  }

  function openCompare(section) {
    closePreview();
    const items = [...section.querySelectorAll("[data-dupplay]")];
    if (!items.length) return;
    const modal = document.createElement("div");
    modal.id = "dupPreviewModal";
    modal.className = "dup-modal";
    const cells = items.map(b => {
      const src = `/duplicate-media/${encodeURIComponent(b.dataset.dupplay)}`;
      const media = b.dataset.kind === "video"
        ? `<video controls muted preload="metadata" src="${src}" data-vid="${esc(b.dataset.vid || "")}"></video>`
        : `<a href="${src}" target="_blank" rel="noopener" title="Abrir a tamaño completo"><img src="${src}" alt=""></a>`;
      return `<figure class="dup-compare-cell">${media}<figcaption title="${esc(b.dataset.name || "")}">${esc(b.dataset.name || "")}</figcaption></figure>`;
    }).join("");
    const cols = Math.min(items.length, items.length > 4 ? 3 : 2);
    modal.innerHTML = `<div class="dup-modal-box dup-compare-box"><div class="dup-modal-head"><b>${items.length} archivos</b><button class="btn" type="button" data-dupclose>✕ Cerrar</button></div><div class="dup-compare-grid" style="--dup-cols:${cols};--dup-rows:${Math.ceil(items.length / cols)}">${cells}</div></div>`;
    modal.querySelectorAll("video[data-vid]").forEach(video => {
      if (!video.dataset.vid) return;
      video.addEventListener("error", () => {
        if (video.dataset.fallback) return;
        video.dataset.fallback = "1";
        video.src = `/transcode/${video.dataset.vid}?pv=1`;
      });
    });
    view.appendChild(modal);
  }

  function onPreviewKey(e) { if (e.key === "Escape") closePreview(); }
  document.addEventListener("keydown", onPreviewKey);
  cleanups.push(() => { document.removeEventListener("keydown", onPreviewKey); closePreview(); });

  async function onClick(e) {
    if (e.target.closest("#dupProgressToggle")) {
      const collapsed = progress.classList.toggle("is-collapsed");
      progressToggle.setAttribute("aria-expanded", String(!collapsed));
      return;
    }
    if (e.target.closest("[data-dupclose]") || e.target.id === "dupPreviewModal") { closePreview(); return; }
    const playButton = e.target.closest("[data-dupplay]");
    if (playButton) { openPreview(playButton); return; }
    const compareButton = e.target.closest("[data-dupcompare]");
    if (compareButton) { openCompare(compareButton.closest(".dup-group")); return; }
    const keepButton = e.target.closest("[data-dupkeep]");
    if (keepButton) {
      keepButton.disabled = true;
      try {
        const r = await post("/api/duplicate-keep", { ids: keepButton.dataset.dupkeep.split(",") });
        if (!r.ok) throw new Error(r.error || "No se pudo guardar");
        toast("Se conservan todos; no volverán a proponerse como repetidos");
      } catch (error) {
        toast("⚠ " + error.message);
        keepButton.disabled = false;
        return;
      }
      await refreshGroups();
      return;
    }
    const dismissButton = e.target.closest("[data-dupdismiss]");
    if (dismissButton) {
      dismissButton.disabled = true;
      try {
        const r = await post("/api/duplicate-dismiss", { ids: dismissButton.dataset.dupdismiss.split(",") });
        if (!r.ok) throw new Error(r.error || "No se pudo descartar");
        toast("Grupo descartado");
      } catch (error) {
        toast("⚠ " + error.message);
        dismissButton.disabled = false;
        return;
      }
      await refreshGroups();
      return;
    }
    const reprocessButton = e.target.closest("[data-dupreprocess]");
    if (reprocessButton) {
      reprocessButton.disabled = true;
      try {
        const r = await post("/api/duplicate-reprocess", { ids: reprocessButton.dataset.dupreprocess.split(",") });
        if (r.ok === false) throw new Error(r.error || "No se pudo reprocesar");
        busy = false;
        await refresh();
      } catch (error) {
        toast("? " + error.message);
        reprocessButton.disabled = false;
      }
      return;
    }
    const reviewButton = e.target.closest("[data-dupreview]");
    if (reviewButton) {
      reviewButton.disabled = true;
      try {
        const r = await post(reviewRunning ? "/api/duplicate-review-stop" : "/api/duplicate-review-start", {});
        if (r.ok === false) throw new Error(r.error || "No se pudo iniciar la revisión");
        busy = false;
        await refresh();
      } catch (error) {
        toast("⚠ " + error.message);
      } finally {
        reviewButton.disabled = false;
      }
      return;
    }
    if (e.target.closest("[data-duprestore]")) {
      try { await post("/api/duplicate-restore", {}); toast("Descartados restaurados"); } catch (error) { toast("⚠ " + error.message); return; }
      await refreshGroups();
      return;
    }
    const hashButton = e.target.closest("[data-inv-hash]");
    if (hashButton) {
      if (hashButton.disabled) return;
      hashButton.disabled = true;
      hashButton.textContent = "⏳";
      try {
        const r = await post("/api/duplicate-hash", { id: hashButton.dataset.invHash });
        toast(r.ok ? "Hash calculado" : "⚠ " + (r.error || "No se pudo calcular el hash"));
      } catch (error) {
        toast("⚠ No se pudo contactar con el servidor");
      }
      if (alive) await refreshInventory();
      refreshGroups();
      return;
    }
    const sortButton = e.target.closest("[data-inv-sort]");
    if (sortButton) {
      const sort = sortButton.dataset.invSort;
      if (inventory.sort === sort) inventory.direction = inventory.direction === "asc" ? "desc" : "asc";
      else { inventory.sort = sort; inventory.direction = "asc"; }
      inventory.page = 1;
      await refreshInventory();
      return;
    }
    const pageButton = e.target.closest("[data-inv-page]");
    if (pageButton && !pageButton.disabled) {
      inventory.page = Number(pageButton.dataset.invPage);
      await refreshInventory();
      return;
    }
    const pause = e.target.closest("#dupPause");
    if (pause) {
      pause.disabled = true;
      try {
        await post("/api/duplicate-pause", { paused: !pausedNow });
        busy = false;
        await refresh();
      } catch (error) {
        $("#dupStatus").textContent = "No se pudo cambiar la pausa: " + error.message;
      } finally {
        pause.disabled = false;
      }
      return;
    }
    const button = e.target.closest("[data-dupdel]");
    if (!button) return;
    const fileId = button.dataset.dupdel;
    const group = button.closest(".dup-group");
    const survivors = [...group.querySelectorAll("[data-dup-id]")]
      .map(file => file.dataset.dupId)
      .filter(id => id !== fileId);
    pendingDeleteIds.add(fileId);
    $("#dupGroups").querySelectorAll(".dup-file").forEach(file => {
      if (file.dataset.dupId === fileId) file.remove();
    });
    $("#dupGroups").querySelectorAll(".dup-group").forEach(section => {
      if (section.querySelectorAll("[data-dup-id]").length < 2) section.remove();
    });
    toast("Enviando archivo a la Papelera…");
    try {
      const r = await post("/api/duplicate-delete", { id: fileId, survivors });
      pendingDeleteIds.delete(fileId);
      if (!r.ok) {
        toast("⚠ " + (r.error || "No se pudo enviar a la papelera"));
      } else {
        toast(r.transferred ? "Archivo a la papelera; datos sumados al duplicado que queda" : "Archivo enviado a la papelera");
      }
    } catch (error) {
      pendingDeleteIds.delete(fileId);
      console.error("No se pudo enviar el archivo a la papelera:", error);
      toast("⚠ No se pudo contactar con el servidor");
    }
    inventory.scan = -1;
    lastGroupFetch = 0;
    refreshInventory();
    refreshGroups();
  }
  async function onInventoryChange(e) {
    if (e.target.id !== "dupPageSize") return;
    inventory.pageSize = Number(e.target.value);
    inventory.page = 1;
    await refreshInventory();
  }
  function applySearch() {
    clearTimeout(searchTimer);
    const q = $("#dupSearch").value.trim();
    if (q === inventory.q) return;
    inventory.q = q;
    inventory.page = 1;
    refreshInventory();
  }
  function onSearchInput(e) {
    if (e.target.id !== "dupSearch") return;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(applySearch, 300);
  }
  function onSearchSubmit(e) {
    if (e.target.id !== "dupSearchForm") return;
    e.preventDefault();
    applySearch();
  }
  function onWorkerInput(e) {
    if (e.target.id === "dupWorkerCount") workersDirty = true;
  }
  async function onWorkerSubmit(e) {
    if (e.target.id !== "dupWorkerForm") return;
    e.preventDefault();
    const input = $("#dupWorkerCount"), button = $("#dupWorkerSave");
    const workers = Number(input.value);
    if (!input.value || !Number.isInteger(workers) || workers < 1 || workers > 32) {
      toast("⚠ El número de hilos debe ser un entero entre 1 y 32");
      return;
    }
    workersSaving = true;
    input.disabled = button.disabled = true;
    try {
      const r = await post("/api/duplicate-workers", { workers });
      if (!r.ok) throw new Error(r.error || "No se pudo guardar");
      input.value = r.workers;
      workersDirty = false;
      toast("Hilos guardados; se aplicarán en la siguiente pasada");
    } catch (error) {
      toast("⚠ " + error.message);
    } finally {
      workersSaving = false;
      input.disabled = button.disabled = false;
    }
  }
  async function onRescanSubmit(e) {
    if (e.target.id !== "dupRescanForm") return;
    e.preventDefault();
    const select = $("#dupRescanFolder"), button = $("#dupRescanBtn");
    const folder = select.value;
    if (!folder) { toast("Elige primero una carpeta"); return; }
    button.disabled = true;
    try {
      const r = await post("/api/duplicate-rescan-folder", { folder });
      if (!r.ok) throw new Error(r.error || "No se pudo programar el reanálisis");
      toast(`Iniciado el análisis de ${r.folder} (${r.count} archivos ya registrados)`);
      busy = false;
      await refresh();
    } catch (error) {
      toast("⚠ " + error.message);
      button.disabled = false;
    }
  }
  view.addEventListener("input", onSearchInput);
  view.addEventListener("input", onWorkerInput);
  view.addEventListener("submit", onSearchSubmit);
  view.addEventListener("submit", onRescanSubmit);
  view.addEventListener("submit", onWorkerSubmit);
  view.addEventListener("change", onInventoryChange);
  view.addEventListener("click", onClick);
  timer = setInterval(refresh, 1500);
  refreshInventory();
  loadRescanFolders();
  await refresh();
}

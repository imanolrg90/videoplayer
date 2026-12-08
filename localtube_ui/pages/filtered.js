const RANGES = [
  ["views", "Visualizaciones", "veces", "1"],
  ["watch", "Tiempo visto", "segundos", "1"],
  ["duration", "Duración", "segundos", "1"],
  ["bits", "Bits", "bits", "1"],
  ["hype", "Hype", "marcas", "1"],
  ["cheers", "Cheers", "marcas", "1"],
  ["likes", "Me gusta", "puntos", "1"],
  ["size_mb", "Tamaño del archivo", "MB", "0.1"],
  ["width", "Anchura", "píxeles", "1"],
  ["height", "Altura", "píxeles", "1"],
  ["progress", "Progreso guardado", "segundos", "1"],
];
const FILTER_STORAGE_KEY = "lt_filtered_query";

export async function filteredPage(qs, { $, api, card, cleanups, esc, mountList, view }) {
  document.title = "Filtrado - LocalTube";
  let filterQuery = new URLSearchParams(qs);
  const requestedQuery = filterQuery.toString();
  if (requestedQuery) {
    localStorage.setItem(FILTER_STORAGE_KEY, requestedQuery);
  } else {
    const savedQuery = localStorage.getItem(FILTER_STORAGE_KEY) || "";
    if (savedQuery) {
      filterQuery = new URLSearchParams(savedQuery);
      history.replaceState(null, "", location.pathname + location.search + "#/filtered?" + filterQuery.toString());
    }
  }
  view.innerHTML = '<div class="empty"><b>Cargando filtros…</b></div>';
  let active = true;
  cleanups.push(() => { active = false; });

  let channels, types;
  try {
    const [channelData, typeData] = await Promise.all([api("/api/channels"), api("/api/ctypes")]);
    if (!active) return;
    if (!Array.isArray(channelData.channels) || !Array.isArray(typeData.ctypes)) {
      throw new Error("La respuesta de filtros no es válida.");
    }
    channels = channelData.channels;
    types = typeData.ctypes;
  } catch (error) {
    if (!active) return;
    console.error("No se pudieron cargar las opciones de filtrado:", error);
    view.innerHTML = `<div class="empty"><b>No se pudieron cargar los filtros</b>${esc(error.message)}</div>`;
    return;
  }

  const value = (key, fallback = "") => filterQuery.get(key) || fallback;
  const select = (name, label, options, fallback = "all") => `
    <label class="filtered-field">${esc(label)}
      <select name="${name}">${options.map(([key, text]) =>
        `<option value="${key}"${value(name, fallback) === key ? " selected" : ""}>${esc(text)}</option>`
      ).join("")}</select>
    </label>`;
  const range = ([key, label, unit, step]) => `
    <fieldset class="filtered-range">
      <legend>${esc(label)} <small>(${esc(unit)})</small></legend>
      <label>Mínimo<input type="number" min="0" step="${step}" name="f_${key}_min" value="${esc(value(`f_${key}_min`))}"></label>
      <label>Máximo<input type="number" min="0" step="${step}" name="f_${key}_max" value="${esc(value(`f_${key}_max`))}"></label>
    </fieldset>`;
  const selectedTypes = new Set(value("f_cheer_types").split(",").filter(Boolean));
  const sortOptions = [
    ["recent", "Más recientes"], ["views", "Más visualizaciones"], ["leastviews", "Menos visualizaciones"],
    ["mostwatched", "Más tiempo visto"], ["leastwatched", "Menos tiempo visto"], ["longest", "Más largos"],
    ["shortest", "Más cortos"], ["bits", "Más Bits"], ["hype", "Más Hype"], ["random", "Aleatorio"],
    ["best", "Mejores vídeos"], ["foryou", "Recomendados"], ["oldest", "Más antiguos"],
  ];

  view.innerHTML = `<div class="page filtered-page">
    <details class="filtered-panel" open>
      <summary class="filtered-panel-summary">Filtrado</summary>
      <p class="filtered-help">Combina los criterios que quieras. Los mínimos y máximos son inclusivos; también se respetan los filtros activos de la barra superior.</p>
      <form class="filtered-form" id="filteredForm">
      <div class="filtered-grid">
        <label class="filtered-field">Buscar título o canal
          <input type="search" name="q" value="${esc(value("q"))}" placeholder="Texto que contenga…">
        </label>
        <label class="filtered-field">Canal
          <select name="channel"><option value="">Todos los canales</option>${channels.map(channel =>
            `<option value="${esc(channel.name)}"${value("channel") === channel.name ? " selected" : ""}>${esc(channel.name)}${channel.hidden ? " (oculto)" : ""}</option>`
          ).join("")}</select>
        </label>
        ${select("sort", "Orden", sortOptions, "recent")}
        ${select("f_seen", "Reproducción", [["all", "Cualquiera"], ["yes", "Vistos"], ["no", "Sin ver"]])}
        ${select("f_completed", "Estado visto", [["all", "Cualquiera"], ["yes", "Completados"], ["no", "No completados"]])}
        ${select("f_later", "Ver más tarde", [["all", "Cualquiera"], ["yes", "Guardados"], ["no", "No guardados"]])}
        ${select("f_liked", "Me gusta", [["all", "Cualquiera"], ["yes", "Con Me gusta"], ["no", "Sin marcar"], ["disliked", "No me gusta"]])}
        ${select("f_top", "TOP en el nombre", [["all", "Cualquiera"], ["yes", "Solo TOP"], ["no", "Sin TOP"]])}
        ${select("f_review", "Revisión", [["all", "Cualquiera"], ["reviewed", "Revisados"], ["unreviewed", "Sin revisar"]])}
        ${select("f_cheer_presence", "Cheers", [["all", "Cualquiera"], ["yes", "Con Cheers"], ["no", "Sin Cheers"]])}
        ${select("f_hd", "Resolución mínima", [["", "Cualquiera"], ["1", "1080p+"], ["4k", "4K+"]], "")}
        <label class="filtered-field">Extensión
          <input type="text" name="f_extension" value="${esc(value("f_extension"))}" placeholder="mp4, mkv…" maxlength="8" pattern="[A-Za-z0-9]{1,8}">
        </label>
        <label class="filtered-field">Modificado desde
          <input type="date" name="f_date_from" value="${esc(value("f_date_from"))}">
        </label>
        <label class="filtered-field">Modificado hasta
          <input type="date" name="f_date_to" value="${esc(value("f_date_to"))}">
        </label>
        <label class="filtered-field">Visto desde
          <input type="date" name="f_watched_from" value="${esc(value("f_watched_from"))}">
        </label>
        <label class="filtered-field">Visto hasta
          <input type="date" name="f_watched_to" value="${esc(value("f_watched_to"))}">
        </label>
      </div>
      <details class="filtered-cheers">
        <summary>Tipos de Cheer <span id="filteredTypeCount"></span></summary>
        <div class="filtered-cheer-options">
          ${types.length ? types.map(type => `
            <label><input type="checkbox" name="cheerType" value="${type.id}"${selectedTypes.has(String(type.id)) ? " checked" : ""}>${esc(type.name)}</label>
          `).join("") : '<span class="filtered-muted">Aún no hay tipos de Cheer.</span>'}
        </div>
        <label class="filtered-field filtered-cheer-mode">Coincidencia
          <select name="f_cheer_mode">
            <option value="any"${value("f_cheer_mode", "any") === "any" ? " selected" : ""}>Cualquiera de los seleccionados</option>
            <option value="all"${value("f_cheer_mode", "any") === "all" ? " selected" : ""}>Todos los seleccionados</option>
          </select>
        </label>
      </details>
      <div class="filtered-ranges">${RANGES.map(range).join("")}</div>
      <div class="filtered-actions">
        <button class="btn primary" type="submit">Aplicar filtros</button>
        <button class="btn" type="button" id="filteredClear">Limpiar</button>
      </div>
      </form>
    </details>
    <div class="filtered-count" id="filteredCount" aria-live="polite" aria-atomic="true">Calculando resultados…</div>
    <div id="filteredResults"></div>
  </div>`;

  const form = $("#filteredForm", view);
  const typeCount = $("#filteredTypeCount", view);
  const updateTypeCount = () => {
    const count = form.querySelectorAll('input[name="cheerType"]:checked').length;
    typeCount.textContent = count ? `(${count} seleccionados)` : "(sin filtro)";
  };
  form.addEventListener("change", event => {
    if (event.target.name === "cheerType") updateTypeCount();
  });
  updateTypeCount();
  form.addEventListener("submit", event => {
    event.preventDefault();
    const params = new URLSearchParams();
    for (const [key, item] of new FormData(form)) {
      if (key !== "cheerType" && item !== "") params.set(key, item);
    }
    const cheerTypes = [...form.querySelectorAll('input[name="cheerType"]:checked')].map(input => input.value);
    if (cheerTypes.length) params.set("f_cheer_types", cheerTypes.join(","));
    const query = params.toString();
    localStorage.setItem(FILTER_STORAGE_KEY, query);
    location.hash = "#/filtered?" + query;
  });
  $("#filteredClear", view).onclick = () => {
    localStorage.removeItem(FILTER_STORAGE_KEY);
    location.hash = "#/filtered";
  };

  let filteredTotal = null;
  let filteredError = false;
  let libraryTotal = null;
  let totalError = false;
  const count = $("#filteredCount", view);
  const updateCount = () => {
    const found = filteredTotal === null
      ? filteredError ? "No se pudo calcular la cantidad de resultados" : "Calculando resultados…"
      : `Encontrados con estos filtros: ${filteredTotal} ${filteredTotal === 1 ? "vídeo" : "vídeos"}`;
    const total = libraryTotal === null
      ? totalError ? " · Total no disponible" : ""
      : ` · Total: ${libraryTotal} ${libraryTotal === 1 ? "vídeo" : "vídeos"}`;
    count.textContent = found + total;
  };

  const params = Object.fromEntries(filterQuery.entries());
  params.list = "filtered";
  mountList($("#filteredResults", view), params, {
    title: "Filtrado",
    emptyTitle: "No hay vídeos que coincidan",
    emptyText: "Prueba a quitar o ampliar alguno de los filtros.",
    deleteButton: true,
    onTotal: total => {
      if (!Number.isInteger(total) || total < 0) {
        console.error("La respuesta del catálogo no contiene un total válido.");
        filteredError = true;
        return updateCount();
      }
      filteredError = false;
      filteredTotal = total;
      updateCount();
    },
    onDeleted: () => {
      if (filteredTotal !== null) filteredTotal = Math.max(0, filteredTotal - 1);
      if (libraryTotal !== null) libraryTotal = Math.max(0, libraryTotal - 1);
      updateCount();
    },
    onError: error => {
      if (!active) return;
      console.error("No se pudieron cargar los resultados filtrados:", error);
      filteredError = true;
      updateCount();
    },
    fn: card,
  });

  api("/api/videos?list=all&limit=1&include_hidden=1").then(result => {
    if (!active) return;
    if (result.error || !Number.isInteger(result.total) || result.total < 0) {
      throw new Error(result.error || "La respuesta del catálogo no contiene un total válido.");
    }
    libraryTotal = result.total;
    updateCount();
  }).catch(error => {
    if (!active) return;
    console.error("No se pudo cargar el total de vídeos:", error);
    totalError = true;
    updateCount();
  });
}

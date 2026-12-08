export function createSavedPlaylists({ $, api, card, cleanups, compatibleOn, esc, hdLabel, hdOn, ico, nextPlaylistSerial, plural, post, startPlaylist, toast, view }) {
  const PAGE_SIZE = 60;

  function validSummary(item) {
    return item && Number.isSafeInteger(item.id) && item.id > 0 && typeof item.name === "string" &&
      Number.isInteger(item.revision) && item.revision >= 0 && Number.isInteger(item.count) &&
      Number.isInteger(item.available) && item.available >= 0 && item.count >= item.available &&
      (!Object.hasOwn(item, "total_count") || Number.isInteger(item.total_count) &&
        Number.isInteger(item.total_available) && item.total_count >= item.total_available &&
        item.total_available >= item.available && item.total_count >= item.count);
  }

  function checkSummaries(result) {
    if (!result?.ok || !Array.isArray(result.items) || result.items.some(item => !validSummary(item))) {
      throw new Error(result?.error || "No se pudieron cargar las listas");
    }
  }

  function modal(markup, trigger) {
    const overlay = document.createElement("div");
    overlay.className = "cmodal";
    overlay.innerHTML = markup;
    const close = () => {
      if (!overlay.isConnected) return;
      overlay.remove();
      if (trigger?.isConnected) trigger.focus();
    };
    overlay.addEventListener("click", e => {
      if (!overlay.dataset.busy && (e.target === overlay || e.target.closest("[data-modal-close]"))) close();
    });
    overlay.addEventListener("keydown", e => {
      e.stopPropagation();
      if (e.key === "Escape" && !overlay.dataset.busy) close();
      if (e.key !== "Tab") return;
      const inputs = [...overlay.querySelectorAll("button:not(:disabled),input:not(:disabled)")]
        .filter(input => !input.closest("[hidden]"));
      const first = inputs[0], last = inputs[inputs.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    });
    document.body.appendChild(overlay);
    cleanups.push(close);
    return { overlay, close };
  }

  function setBusy(overlay, busy) {
    if (busy) overlay.dataset.busy = "1";
    else delete overlay.dataset.busy;
    overlay.querySelectorAll("button,input").forEach(element => { element.disabled = busy; });
  }

  function nameDialog({ title, name = "", action, trigger, save, done }) {
    const { overlay, close } = modal(`<form class="cbox playlist-dialog" role="dialog" aria-modal="true" aria-labelledby="playlistNameTitle">
      <h3 id="playlistNameTitle">${esc(title)}</h3>
      <label for="playlistName">Nombre de la lista</label>
      <input id="playlistName" type="text" maxlength="120" value="${esc(name)}" required>
      <p class="playlist-error" role="alert"></p>
      <div class="cfoot"><button class="btn" type="button" data-modal-close>Cancelar</button>
      <button class="btn primary" type="submit">${esc(action)}</button></div></form>`, trigger);
    const input = $("#playlistName", overlay);
    $("form", overlay).onsubmit = async e => {
      e.preventDefault();
      if (overlay.dataset.busy) return;
      const value = input.value.trim();
      if (!value) { $(".playlist-error", overlay).textContent = "Escribe un nombre para la lista"; input.focus(); return; }
      setBusy(overlay, true);
      try {
        const result = await save(value);
        if (!result.ok) throw new Error(result.error || "No se pudo guardar la lista");
        if (!overlay.isConnected) return;
        close();
        await done(result);
      } catch (error) {
        if (overlay.isConnected) $(".playlist-error", overlay).textContent = error.message;
        else { console.error("No se pudo completar la operación de la lista:", error); toast("⚠ " + error.message); }
      } finally {
        setBusy(overlay, false);
      }
    };
    input.focus();
  }

  async function openAddPlaylist({ videoId, channel, title }, trigger = null) {
    const route = location.hash;
    if (trigger) trigger.disabled = true;
    try {
      const response = await api("/api/playlists");
      checkSummaries(response);
      if (route !== location.hash || (trigger && !trigger.isConnected)) return;
      const isChannel = channel != null;
      const { overlay, close } = modal(`<div class="cbox playlist-dialog" role="dialog" aria-modal="true" aria-labelledby="playlistAddTitle">
        <h3 id="playlistAddTitle">${isChannel ? "Añadir canal a una lista" : "Guardar vídeo en una lista"}</h3>
        <p class="playlist-note">${isChannel
          ? `Se añadirán todos los vídeos actuales de «${esc(channel)}», incluidos los asociados y sin aplicar filtros.`
          : `Vídeo: ${esc(title || videoId)}`}</p>
        <div class="playlist-options" data-playlist-options></div>
        <form class="playlist-create-inline" data-create-playlist>
          <label for="playlistNewName">O crea una lista nueva</label>
          <div><input id="playlistNewName" type="text" maxlength="120" placeholder="Nombre de la lista" required>
          <button class="btn primary" type="submit">Crear y añadir</button></div>
        </form>
        <p class="playlist-error" role="alert"></p>
        <div class="cfoot"><button class="btn" type="button" data-modal-close>Cancelar</button></div></div>`, trigger);
      const options = $("[data-playlist-options]", overlay);
      const drawOptions = () => {
        options.innerHTML = response.items.length ? response.items.map(item =>
          `<button class="mvit playlist-option" type="button" data-playlist-id="${item.id}">
            <span>${esc(item.name)}</span><small>${plural(item.count, "vídeo", "vídeos")}</small></button>`).join("")
          : '<p class="playlist-note">Todavía no tienes listas guardadas.</p>';
      };
      drawOptions();
      const add = async playlistId => {
        const result = await post(isChannel ? "/api/playlists/add-channel" : "/api/playlists/add-video",
          isChannel ? { playlist_id: playlistId, channel } : { playlist_id: playlistId, video_id: videoId });
        if (!result.ok) throw new Error(result.error || "No se pudo añadir a la lista");
        return result;
      };
      const finish = (result, name) => {
        close();
        if (isChannel) {
          toast(result.added ? `${plural(result.added, "vídeo añadido", "vídeos añadidos")} a «${name}»` : `Los vídeos del canal ya están en «${name}»`);
        } else {
          toast(result.added ? `Vídeo añadido a «${name}»` : `El vídeo ya está en «${name}»`);
        }
      };
      overlay.addEventListener("click", async e => {
        const button = e.target.closest("[data-playlist-id]");
        if (!button || overlay.dataset.busy) return;
        const list = response.items.find(item => String(item.id) === button.dataset.playlistId);
        if (!list) return;
        setBusy(overlay, true);
        try {
          const result = await add(list.id);
          if (overlay.isConnected) finish(result, list.name);
        } catch (error) {
          if (overlay.isConnected) $(".playlist-error", overlay).textContent = error.message;
          else console.error("No se pudo añadir a la lista:", error);
        } finally {
          setBusy(overlay, false);
        }
      });
      $("[data-create-playlist]", overlay).onsubmit = async e => {
        e.preventDefault();
        if (overlay.dataset.busy) return;
        const name = $("#playlistNewName", overlay).value.trim();
        if (!name) { $(".playlist-error", overlay).textContent = "Escribe un nombre para la lista"; return; }
        setBusy(overlay, true);
        let created;
        try {
          created = await post("/api/playlists/create", { name });
          if (!created.ok) throw new Error(created.error || "No se pudo crear la lista");
          const result = await add(created.id);
          if (overlay.isConnected) finish(result, created.name);
        } catch (error) {
          if (overlay.isConnected) {
            if (created?.ok) {
              response.items.push({ id: created.id, name: created.name, count: 0 });
              drawOptions();
            }
            $(".playlist-error", overlay).textContent = created?.ok
              ? `La lista se creó, pero no se pudo añadir el contenido: ${error.message}` : error.message;
          } else console.error("No se pudo crear o completar la lista:", error);
        } finally {
          setBusy(overlay, false);
        }
      };
      const first = $("[data-playlist-id]", overlay) || $("#playlistNewName", overlay);
      first.focus();
    } catch (error) {
      if (route === location.hash) toast("⚠ " + error.message);
      else console.error("No se pudieron cargar las listas:", error);
    } finally {
      if (trigger) trigger.disabled = false;
    }
  }

  async function playlistsPage() {
    let active = true;
    cleanups.push(() => { active = false; });
    view.innerHTML = `<div class="page"><div class="h2 playlist-heading">Mis listas
      <button class="btn primary" id="newPlaylist">${ico("save")} Nueva lista</button></div>
      <div id="savedPlaylists"></div></div>`;
    const trigger = $("#newPlaylist", view);
    trigger.onclick = () => nameDialog({
      title: "Crear lista", action: "Crear lista", trigger,
      save: name => post("/api/playlists/create", { name }),
      done: result => { location.hash = "#/playlists/" + result.id; },
    });
    try {
      const result = await api("/api/playlists");
      checkSummaries(result);
      if (!active) return;
      $("#savedPlaylists", view).innerHTML = result.items.length
        ? `<div class="playlist-tiles">${result.items.map(item => `<a class="playlist-tile" href="#/playlists/${item.id}">
          <span class="playlist-tile-icon">${ico("save")}</span><b>${esc(item.name)}</b>
          <small>${plural(item.count, "vídeo", "vídeos")}${item.count > item.available ? ` · ${item.count - item.available} no disponibles` : ""}</small></a>`).join("")}</div>`
        : '<div class="empty"><b>Aún no tienes listas</b>Crea una lista vacía y añade vídeos o canales completos.</div>';
    } catch (error) {
      if (active) $("#savedPlaylists", view).innerHTML = `<div class="empty" role="alert"><b>No se pudieron cargar las listas</b>${esc(error.message)}</div>`;
      else console.error("No se pudieron cargar las listas:", error);
    }
  }

  async function playlistPage(rawId) {
    const playlistId = Number(rawId);
    if (!Number.isSafeInteger(playlistId) || playlistId < 1) {
      view.innerHTML = '<div class="empty" role="alert"><b>Lista no válida</b><a href="#/playlists">Volver a Mis listas</a></div>';
      return;
    }
    let active = true, loading = false, busy = false, displayed = 0, current = null;
    cleanups.push(() => { active = false; });
    view.innerHTML = `<div class="page">
      <a class="playlist-back" href="#/playlists">← Mis listas</a>
      <div class="h2 playlist-heading"><span id="playlistTitle">Lista</span>
        <button class="btn primary" id="playlistPlay" disabled>${ico("play")} Reproducir todo</button>
        <button class="btn" id="playlistRename" disabled>${ico("edit")} Renombrar</button>
        <button class="btn del" id="playlistDelete" disabled>${ico("trash")} Eliminar lista</button></div>
      <p class="playlist-note" id="playlistSummary"></p><p class="playlist-error" id="playlistError" role="alert"></p>
      <div id="playlistEntries"></div><button class="btn" id="playlistMore" hidden>Mostrar más</button></div>`;
    const entries = $("#playlistEntries", view), errorBox = $("#playlistError", view);
    const playButton = $("#playlistPlay", view), renameButton = $("#playlistRename", view);
    const deleteButton = $("#playlistDelete", view), moreButton = $("#playlistMore", view);
    const getPage = (offset, limit, ids = false) => api("/api/playlist?" + new URLSearchParams({
      id: String(playlistId), offset: String(offset), limit: String(limit), ...(ids ? { ids: "1" } : {}),
    }));
    const checkPage = result => {
      const meta = result?.playlist;
      if (!result?.ok || !validSummary(meta) || meta.id !== playlistId ||
          !Number.isInteger(result.library_version) || !Array.isArray(result.items)) {
        throw new Error(result?.error || "Respuesta de la lista no válida");
      }
      return meta;
    };
    const sameVersion = (first, next) => first.playlist.revision === next.playlist.revision &&
      first.playlist.count === next.playlist.count && first.playlist.available === next.playlist.available &&
      first.library_version === next.library_version;
    async function refresh(wanted = PAGE_SIZE) {
      if (loading) return;
      loading = true;
      errorBox.textContent = "";
      try {
        const items = [], seen = new Set();
        let first = null;
        do {
          const limit = Math.min(PAGE_SIZE, wanted - items.length);
          const result = await getPage(items.length, limit);
          const meta = checkPage(result);
          if (!first) first = result;
          else if (!sameVersion(first, result)) throw new Error("La lista ha cambiado; vuelve a intentarlo");
          if (result.items.length > limit) throw new Error("Contenido de la lista no válido");
          for (const item of result.items) {
            if (!item || typeof item.id !== "string" || !item.id || seen.has(item.id) ||
                !Object.hasOwn(item, "video") ||
                (item.video !== null && (item.video.id !== item.id || typeof item.video.title !== "string" ||
                  typeof item.video.channel !== "string"))) throw new Error("Contenido de la lista no válido");
            seen.add(item.id);
          }
          items.push(...result.items);
          if ((!result.items.length && items.length < Math.min(wanted, meta.count)) || items.length > meta.count) {
            throw new Error("No se pudo cargar la lista completa");
          }
        } while (items.length < Math.min(wanted, first.playlist.count));
        if (!active) return;
        current = first.playlist;
        displayed = items.length;
        $("#playlistTitle", view).textContent = current.name;
        document.title = current.name + " - LocalTube";
        const filtered = Object.hasOwn(current, "total_count");
        const filterLabel = [hdOn() ? hdLabel() : "", compatibleOn() ? "C+" : ""].filter(Boolean).join(" · ");
        const missing = filtered ? current.total_count - current.total_available : current.count - current.available;
        $("#playlistSummary", view).textContent = (filtered
          ? `${current.count} de ${plural(current.total_count, "vídeo", "vídeos")} · ${filterLabel} · Desactiva los filtros para ordenar`
          : plural(current.count, "vídeo", "vídeos")) +
          (missing ? ` · ${plural(missing, "vídeo no disponible", "vídeos no disponibles")}` : "");
        playButton.disabled = !current.available;
        renameButton.disabled = deleteButton.disabled = false;
        moreButton.hidden = displayed >= current.count;
        entries.innerHTML = items.length ? `<div class="grid playlist-grid">${items.map((item, index) => {
          const label = item.video ? item.video.title : "Vídeo no disponible";
          return `<div class="playlist-entry" data-video-id="${esc(item.id)}">
            ${item.video ? card(item.video) : `<div class="playlist-missing"><b>Vídeo no disponible</b><small>${esc(item.id)}</small></div>`}
            <div class="playlist-entry-actions">
              <button class="btn" data-move="-1" aria-label="Subir ${esc(label)}" ${filtered ? 'title="Desactiva los filtros para ordenar"' : ""} ${filtered || index === 0 ? "disabled" : ""}>↑</button>
              <button class="btn" data-move="1" aria-label="Bajar ${esc(label)}" ${filtered ? 'title="Desactiva los filtros para ordenar"' : ""} ${filtered || index === current.count - 1 ? "disabled" : ""}>↓</button>
              <button class="btn" data-remove aria-label="Quitar ${esc(label)} de la lista">Quitar</button>
            </div></div>`;
        }).join("")}</div>` : filtered && current.total_count
          ? `<div class="empty"><b>No hay vídeos con los filtros ${filterLabel} en esta lista</b>Desactiva los filtros para ver todos los vídeos.</div>`
          : '<div class="empty"><b>La lista está vacía</b>Añade vídeos desde su menú o canales desde su página.</div>';
      } catch (error) {
        if (active) errorBox.textContent = error.message;
        else console.error("No se pudo cargar la lista:", error);
      } finally {
        loading = false;
      }
    }

    async function playFrom(selectedId = null) {
      if (busy || loading || !current) return;
      busy = true;
      playButton.disabled = true;
      try {
        const ids = [], seen = new Set();
        let first = null;
        do {
          const result = await getPage(ids.length, 10000, true);
          const meta = checkPage(result);
          if (!first) first = result;
          else if (!sameVersion(first, result)) throw new Error("La lista ha cambiado; vuelve a intentarlo");
          for (const id of result.items) {
            if (typeof id !== "string" || !id || seen.has(id)) throw new Error("Contenido de la lista no válido");
            seen.add(id);
            ids.push(id);
          }
          if ((!result.items.length && ids.length < meta.available) || ids.length > meta.available) {
            throw new Error("No se pudo cargar la lista completa");
          }
        } while (ids.length < first.playlist.available);
        if (!active) return;
        if (!ids.length) { toast("No hay vídeos disponibles en esta lista"); return; }
        const index = selectedId === null ? 0 : ids.indexOf(selectedId);
        if (index < 0) throw new Error("El vídeo ya no está disponible en esta lista");
        const missing = first.playlist.count - first.playlist.available;
        if (missing) toast(`Se omiten ${plural(missing, "vídeo no disponible", "vídeos no disponibles")}`);
        startPlaylist(ids, first.playlist.name, {
          i: index, savedPlaylistId: playlistId, stopAtEnd: true,
          splitKey: `saved:${playlistId}:${nextPlaylistSerial()}`,
        });
      } catch (error) {
        if (active) { errorBox.textContent = error.message; toast("⚠ " + error.message); }
        else console.error("No se pudo reproducir la lista:", error);
      } finally {
        busy = false;
        if (active) playButton.disabled = !current?.available;
      }
    }

    playButton.onclick = () => playFrom();
    moreButton.onclick = () => refresh(displayed + PAGE_SIZE);
    renameButton.onclick = () => nameDialog({
      title: "Renombrar lista", name: current.name, action: "Guardar", trigger: renameButton,
      save: name => post("/api/playlists/rename", { playlist_id: playlistId, name }),
      done: async () => { await refresh(Math.max(PAGE_SIZE, displayed)); if (active) toast("Lista renombrada"); },
    });
    deleteButton.onclick = async () => {
      if (busy || !current || !confirm(`¿Eliminar la lista «${current.name}»?\n\nLos archivos de vídeo no se borrarán.`)) return;
      busy = true;
      deleteButton.disabled = true;
      try {
        const result = await post("/api/playlists/delete", { playlist_id: playlistId });
        if (!result.ok) throw new Error(result.error || "No se pudo eliminar la lista");
        if (active) { toast("Lista eliminada"); location.hash = "#/playlists"; }
      } catch (error) {
        if (active) { errorBox.textContent = error.message; toast("⚠ " + error.message); }
        else console.error("No se pudo eliminar la lista:", error);
      } finally {
        busy = false;
        if (active) deleteButton.disabled = false;
      }
    };
    entries.addEventListener("click", async e => {
      const entry = e.target.closest(".playlist-entry");
      if (!entry || busy || loading) return;
      const button = e.target.closest("[data-move],[data-remove]");
      if (button) {
        e.preventDefault();
        busy = true;
        button.disabled = true;
        try {
          const moving = button.hasAttribute("data-move");
          const result = await post(moving ? "/api/playlists/move" : "/api/playlists/remove", {
            playlist_id: playlistId, video_id: entry.dataset.videoId,
            ...(moving ? { direction: Number(button.dataset.move) } : {}),
          });
          if (!result.ok) throw new Error(result.error || "No se pudo modificar la lista");
          await refresh(Math.max(PAGE_SIZE, displayed));
        } catch (error) {
          if (active) { errorBox.textContent = error.message; toast("⚠ " + error.message); }
          else console.error("No se pudo modificar la lista:", error);
        } finally {
          busy = false;
          if (button.isConnected) button.disabled = false;
        }
        return;
      }
      const link = e.target.closest(".card a[href^='#/watch/']");
      if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.button) return;
      e.preventDefault();
      await playFrom(entry.dataset.videoId);
    });
    await refresh();
  }

  return { openAddPlaylist, playlistsPage, playlistPage };
}

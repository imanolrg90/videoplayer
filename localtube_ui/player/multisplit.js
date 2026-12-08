export function createMultiWatch({ $, VC, cleanups, curRoute, esc, renameStoredVideo, secondaryFrame, sessionStorage }) {
  const multiWatch = { enabled: false, key: "", items: [], current: null, t: 0, paused: false, controller: null,
    mainId: null, pendingMain: null, pendingSecondary: null, playedMain: new Set(), playedSecondary: new Set() };
  // En multisplit ningún lado puede reproducir el vídeo actual del otro ni uno que el otro ya haya reproducido.
  const splitBlockedFor = (side, id) => side === "secondary"
    ? id === multiWatch.mainId || id === multiWatch.pendingMain || multiWatch.playedMain.has(id)
    : multiWatch.enabled && (id === multiWatch.current?.id || id === multiWatch.pendingSecondary || multiWatch.playedSecondary.has(id));
  const splitBlocked = id => secondaryFrame ? !!secondaryFrame.splitBlocked?.(id) : splitBlockedFor("main", id);
  const splitExcluded = () => secondaryFrame ? secondaryFrame.splitExcluded?.() || []
    : multiWatch.enabled ? [...new Set([multiWatch.current?.id, multiWatch.pendingSecondary, ...multiWatch.playedSecondary])].filter(Boolean) : [];
  // Los dos temporizadores pueden elegir a la vez antes de que termine el cambio de página.
  const reserveSplitFor = (side, id) => {
    if (!multiWatch.enabled) return side === "main";
    if (splitBlockedFor(side, id)) return false;
    if (side === "secondary") multiWatch.pendingSecondary = id;
    else multiWatch.pendingMain = id;
    return true;
  };
  const reserveSplit = id => secondaryFrame ? secondaryFrame.splitReserve?.(id) === true : reserveSplitFor("main", id);
  const releaseSplit = id => {
    if (secondaryFrame) secondaryFrame.splitRelease?.(id);
    else if (multiWatch.pendingMain === id) multiWatch.pendingMain = null;
  };
  const beginSplitVideo = id => {
    if (secondaryFrame) secondaryFrame.splitBegin?.(id);
    else if (multiWatch.pendingMain && multiWatch.pendingMain !== id) multiWatch.pendingMain = null;
  };
  const renameMultiWatch = (oldId, newId) => {
    multiWatch.items.forEach(item => { if (item.id === oldId) item.id = newId; });
    if (multiWatch.mainId === oldId) multiWatch.mainId = newId;
    if (multiWatch.current?.id === oldId) multiWatch.current.id = newId;
    if (multiWatch.pendingMain === oldId) multiWatch.pendingMain = newId;
    if (multiWatch.pendingSecondary === oldId) multiWatch.pendingSecondary = newId;
    [multiWatch.playedMain, multiWatch.playedSecondary].forEach(set => { if (set.delete(oldId)) set.add(newId); });
  };

  function mountMultiWatch(main, items, key, onRename, onDelete, playlist) {
    if (secondaryFrame) return { setItems() {} };
    const cleanup = () => {
      if (["watch", "random"].includes(curRoute().parts[0])) return;
      multiWatch.controller?.stop();
      multiWatch.controller = null;
    };
    cleanups.push(cleanup);
    if (multiWatch.controller) {
      multiWatch.controller.update(main, items, key, onRename, onDelete, playlist);
      return multiWatch.controller;
    }
    const wrap = $("#watchVideos"), panel = $("#secondaryPanel"), toggle = $("#bMulti");
    const select = $("#secondaryList"), message = $("#secondaryMessage");
    let frame = null, observer = null, activePlaylist = playlist;
    const stop = () => {
      observer?.disconnect(); observer = null;
      multiWatch.pendingSecondary = null;
      if (!frame) return;
      frame.contentWindow.dispatchEvent(new Event("secondary-stop"));
      frame.remove(); frame = null;
    };
    const freeFrom = (start, step = 1, wrap = true) => {
      const items = multiWatch.items, n = items.length;
      for (let k = 0; k < n; k++) {
        const i = wrap ? ((start + k * step) % n + n) % n : start + k * step;
        if (i < 0 || i >= n) break;
        if (!splitBlockedFor("secondary", items[i].id)) return items[i];
      }
      return null;
    };
    const firstFree = () => freeFrom((activePlaylist?.bestMoments
      ? activePlaylist.i : multiWatch.items.findIndex(item => item.id === main.id)) + 1);
    const choose = (item, resume = false) => {
      stop();
      multiWatch.playedSecondary.add(item.id);
      const index = multiWatch.items.indexOf(item);
      select.value = String(index);
      message.textContent = "";
      frame = document.createElement("iframe");
      frame.title = "Reproductor secundario";
      frame.dataset.secondaryWatch = "";
      frame.dataset.playlist = JSON.stringify({ items: multiWatch.items, i: index, lim: activePlaylist?.bestMoments ? activePlaylist.lim : 0,
        bestMoments: activePlaylist?.bestMoments,
        channel: activePlaylist?.channel, savedPlaylistId: activePlaylist?.savedPlaylistId,
        stopAtEnd: activePlaylist?.stopAtEnd });
      frame.dataset.side = JSON.stringify({ key: "pl", items: multiWatch.items });
      frame.dataset.origin = sessionStorage.lt_origin || "Misma lista";
      frame.allow = "autoplay; fullscreen; picture-in-picture";
      frame.splitBlocked = id => splitBlockedFor("secondary", id);
      frame.splitExcluded = () => [...new Set([multiWatch.mainId, multiWatch.pendingMain, ...multiWatch.playedMain])].filter(Boolean);
      frame.splitReserve = id => reserveSplitFor("secondary", id);
      frame.splitRelease = id => { if (multiWatch.pendingSecondary === id) multiWatch.pendingSecondary = null; };
      frame.splitBegin = id => { if (multiWatch.pendingSecondary && multiWatch.pendingSecondary !== id) multiWatch.pendingSecondary = null; };
      frame.src = `/#/watch/${item.id}?pl=1&t=${resume ? multiWatch.t : (item.t || 0)}${resume && multiWatch.paused ? "&paused=1" : ""}`;
      frame.addEventListener("secondary-state", e => {
        const state = e.detail;
        if (multiWatch.pendingSecondary === state.id) multiWatch.pendingSecondary = null;
        if (state.index < 0) {
          multiWatch.current = { id: state.id };
          multiWatch.playedSecondary.add(state.id);
          multiWatch.t = state.t;
          multiWatch.paused = state.paused;
          return;
        }
        const entry = multiWatch.items[state.index];
        if (!entry || entry.id !== state.id) return;
        multiWatch.current = { id: state.id };
        multiWatch.playedSecondary.add(state.id);
        multiWatch.t = state.t;
        multiWatch.paused = state.paused;
        if (entry && state.title) entry.title = state.title;
        select.value = String(state.index);
        if (state.index >= 0 && select.options[state.index]) {
          select.options[state.index].textContent = `${state.index + 1}. ${state.title}`;
        }
      });
      frame.addEventListener("secondary-renamed", e => {
        const { oldId, newId } = e.detail;
        renameMultiWatch(oldId, newId);
        onRename(oldId, newId);
      });
      frame.addEventListener("secondary-deleted", e => {
        const id = e.detail.id;
        multiWatch.items = multiWatch.items.filter(item => item.id !== id);
        if (multiWatch.current?.id === id) multiWatch.current = null;
        setItems(multiWatch.items, multiWatch.key);
        onDelete(id);
      });
      frame.addEventListener("load", () => {
        if (!frame?.isConnected) return;
        const resize = () => {
          const content = frame?.contentDocument?.querySelector(".watch-main");
          if (content) frame.style.height = Math.ceil(content.getBoundingClientRect().height) + "px";
        };
        observer = new ResizeObserver(resize);
        observer.observe(frame.contentDocument.querySelector("main"));
        resize();
      });
      panel.prepend(frame);
    };
    const change = step => {
      const item = freeFrom(+select.value + step, step, false);
      if (item) choose(item);
      else message.textContent = step > 0 ? "Fin de la lista del secundario." : "Inicio de la lista.";
    };
    const setItems = (list, listKey) => {
      if (multiWatch.key !== listKey || !multiWatch.items.some(item => item.id === main.id)) {
        if ((activePlaylist?.channel || activePlaylist?.savedPlaylistId) && multiWatch.key !== listKey) {
          multiWatch.current = null;
          multiWatch.t = 0;
          multiWatch.paused = false;
        }
        multiWatch.items = list;
        multiWatch.playedMain.clear();
        multiWatch.playedSecondary.clear();
      }
      multiWatch.key = listKey;
      multiWatch.mainId = main.id;
      if (multiWatch.pendingMain === main.id) multiWatch.pendingMain = null;
      multiWatch.playedMain.add(main.id);
      select.innerHTML = multiWatch.items.map((item, index) =>
        `<option value="${index}">${index + 1}. ${esc(item.title || VC[item.id]?.title || item.id)}</option>`).join("");
      if (multiWatch.current) select.value = String(multiWatch.items.findIndex(item => item.id === multiWatch.current.id));
    };
    const show = () => {
      panel.hidden = !multiWatch.enabled;
      wrap.classList.toggle("is-multi", multiWatch.enabled);
      toggle.classList.toggle("on", multiWatch.enabled);
      toggle.setAttribute("aria-pressed", String(multiWatch.enabled));
      if (!multiWatch.enabled) { multiWatch.pendingMain = null; stop(); return; }
      const saved = multiWatch.items.find(item => item.id === multiWatch.current?.id && !splitBlockedFor("secondary", item.id));
      const item = saved || firstFree();
      if (item) choose(item, !!saved);
      else message.textContent = "No quedan vídeos de la lista sin reproducir por el principal.";
    };
    toggle.onclick = () => { multiWatch.enabled = !multiWatch.enabled; show(); };
    $("#secondaryClose").onclick = () => { multiWatch.enabled = false; show(); };
    select.onchange = () => {
      const item = multiWatch.items[+select.value];
      if (item && !splitBlockedFor("secondary", item.id)) { choose(item); return; }
      select.value = String(multiWatch.items.findIndex(entry => entry.id === multiWatch.current?.id));
      message.textContent = "Ese vídeo lo está reproduciendo o ya lo reprodujo el principal.";
    };
    $("#secondaryPrev").onclick = () => change(-1);
    $("#secondaryNext").onclick = () => change(1);
    setItems(items, key);
    show();
    const controller = {
      stop() { multiWatch.pendingMain = null; stop(); },
      rename(oldId, newId) {
        renameMultiWatch(oldId, newId);
        if (!frame) return;
        renameStoredVideo(frame.dataset, "playlist", oldId, newId);
        renameStoredVideo(frame.dataset, "side", oldId, newId);
        frame.contentWindow.dispatchEvent(new CustomEvent("primary-renamed", { detail: { oldId, newId } }));
      },
      update(video, list, listKey, rename, remove, sourcePlaylist) {
        main = video;
        onRename = rename;
        onDelete = remove;
        activePlaylist = sourcePlaylist;
        setItems(list, listKey);
        // Si el principal pasa a un vídeo que estaba en el secundario, este avanza a otro libre.
        if (multiWatch.enabled && frame && multiWatch.current && splitBlockedFor("secondary", multiWatch.current.id)) {
          const item = freeFrom(multiWatch.items.findIndex(entry => entry.id === multiWatch.current.id) + 1);
          if (item) choose(item);
          else { stop(); message.textContent = "No quedan vídeos de la lista sin reproducir por el principal."; }
        }
      },
      setItems(list, listKey) {
        activePlaylist = null;
        multiWatch.items = list;
        setItems(list, listKey);
        if (multiWatch.enabled) {
          const saved = list.find(item => item.id === multiWatch.current?.id && !splitBlockedFor("secondary", item.id));
          const item = saved || firstFree();
          if (item) choose(item, !!saved);
          else stop();
        }
      },
    };
    multiWatch.controller = controller;
    return controller;
  }

  return { multiWatch, splitBlocked, splitExcluded, reserveSplit, releaseSplit, beginSplitVideo, renameMultiWatch, mountMultiWatch };
}

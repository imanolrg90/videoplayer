export function startAutomaticCheers({
  ctSel, cur, el, fmtDur, getPlaylist, getRelated, isAlive, multiWatch, pl, post,
  releaseSplit, reserveSplit, secondaryFrame, seek, sessionStorage, splitBlocked,
  splitExcluded, toast, topOn, unrevOn, hdLevel, video,
}) {
  const seconds = () => Math.max(2, Math.min(3600, parseInt(localStorage.lt_csec, 10) || 20));
  const holdStore = secondaryFrame ? window.parent.sessionStorage : sessionStorage;
  let elapsed = 0, busy = false, lastError = "", lastErrorScope = null;
  let playing = false, lastTick = performance.now();
  const updateElapsed = () => {
    const now = performance.now();
    if (playing && !el.paused && !busy && isAlive() &&
        localStorage.lt_cauto === "1" && holdStore.lt_chold !== "1") {
      elapsed += (now - lastTick) / 1000;
    }
    lastTick = now;
  };
  const onPlaying = () => { updateElapsed(); playing = true; };
  const onWaiting = () => { updateElapsed(); playing = false; };
  const waitingEvents = ["waiting", "pause", "seeking", "emptied", "ended"];
  el.addEventListener("playing", onPlaying);
  waitingEvents.forEach(event => el.addEventListener(event, onWaiting));
  const countdown = document.createElement("div");
  countdown.className = "cheercd";
  countdown.hidden = true;
  pl.appendChild(countdown);

  const timer = setInterval(async () => {
    updateElapsed();
    if (!isAlive() || localStorage.lt_cauto !== "1") {
      elapsed = 0; lastError = ""; countdown.hidden = true; return;
    }
    if (holdStore.lt_chold === "1") {
      elapsed = 0; countdown.hidden = false; countdown.textContent = "🍻 detenido (Esc / N)"; return;
    }
    if (busy) return;
    const remaining = Math.max(0, Math.ceil(seconds() - elapsed));
    if (el.paused || !playing) {
      countdown.textContent = "🍻 ⏸ " + remaining + "s"; countdown.hidden = false; return;
    }
    countdown.hidden = false; countdown.textContent = "🍻 " + remaining + "s";
    if (elapsed < seconds()) return;
    elapsed = 0; busy = true;
    try {
      const currentPlaylist = getPlaylist(), related = getRelated();
      const scope = currentPlaylist || related;
      const items = currentPlaylist ? currentPlaylist.items : [video, ...related];
      const excluded = splitExcluded().filter(id => id !== video.id);
      const result = await post("/api/cheerpick", {
        ids: [...new Set(items.map(item => item.id))], vid: video.id, t: cur(), exclude: excluded.join(","),
        ct: ctSel().join(","), top: topOn() ? "1" : "0", unrev: unrevOn() ? "1" : "0",
        hd: hdLevel(),
      });
      if (!isAlive() || localStorage.lt_cauto !== "1" || holdStore.lt_chold === "1" || el.paused ||
          scope !== (getPlaylist() || getRelated())) return;
      if (!result.ok) {
        const message = result.error || "No se pudo elegir un Cheer";
        if (message !== lastError || scope !== lastErrorScope) toast("🍻 " + message);
        lastError = message; lastErrorScope = scope;
        return;
      }
      if (typeof result.id !== "string" || !Number.isFinite(result.t)) throw new Error("Respuesta de Cheer no válida");
      const activePlaylist = getPlaylist();
      const currentItems = activePlaylist ? activePlaylist.items : [video, ...getRelated()];
      const index = currentItems.findIndex(item => item.id === result.id);
      if (index < 0) { console.error("El Cheer elegido ya no está en la lista:", result.id); return; }
      if (splitBlocked(result.id)) return;
      lastError = "";
      const t = Math.max(0, result.t - 1);
      if (result.id === video.id) { seek(t); toast("🍻 Cheer en este vídeo: " + fmtDur(t)); return; }
      const playlist = activePlaylist ? { ...activePlaylist, i: index } : {
        items: currentItems.map(item => ({ id: item.id, t: 0 })), i: index, lim: 0, splitKey: multiWatch.key,
      };
      if (!reserveSplit(result.id)) return;
      try {
        if (!activePlaylist) sessionStorage.lt_side = JSON.stringify({ key: "pl", items: currentItems });
        sessionStorage.lt_pl = JSON.stringify(playlist);
        location.hash = `#/watch/${result.id}?t=${t.toFixed(1)}&pl=1&cheer=1`;
      } catch (error) {
        releaseSplit(result.id);
        throw error;
      }
    } catch (error) {
      console.error("No se pudo cambiar de Cheer:", error);
      if (isAlive() && lastError !== "No se pudo cambiar de Cheer") toast("🍻 No se pudo cambiar de Cheer");
      lastError = "No se pudo cambiar de Cheer";
    } finally { busy = false; lastTick = performance.now(); }
  }, 1000);

  return {
    toggleHold() {
      if (localStorage.lt_cauto !== "1") return toast("El cambio automático de cheers no está activo");
      holdStore.lt_chold = holdStore.lt_chold === "1" ? "0" : "1";
      elapsed = 0;
      lastTick = performance.now();
      toast(holdStore.lt_chold === "1" ? "🍻 Cuenta atrás detenida (Esc o N para reanudar)" : "🍻 Cuenta atrás reanudada");
    },
    stop() {
      clearInterval(timer);
      el.removeEventListener("playing", onPlaying);
      waitingEvents.forEach(event => el.removeEventListener(event, onWaiting));
    },
  };
}

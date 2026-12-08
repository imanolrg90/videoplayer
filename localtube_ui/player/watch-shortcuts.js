import { createSmartSeek } from "./smart-seek.js";

export function createWatchShortcuts({
  $, api, applyCheer, applyCombo, cheer, cur, el, flash, fmtDur, full, getCombos, getHeat, goNext, hype, isAlive, pip, post,
  hasMomentCountdown = () => false, seek, setSpeed, theater, tgl, toast, toggleCheerHold, total, video,
}) {
  let smartSeek = createSmartSeek();
  let cheerBins = null, loadingSmartSeek = false;
  return e => {
    const secondary = e.target.closest("#secondaryPanel");
    if (!isAlive() || e.ctrlKey || e.metaKey || e.altKey || !secondary && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) && e.target.id !== "vol") return;
    const k = e.key, t = cur();
    if (k === "Escape") {
      if ((!hasMomentCountdown() && localStorage.lt_cauto !== "1") ||
          $(".cmodal,.cropov") || e.target.isContentEditable) return;
      e.preventDefault();
      if (secondary) e.stopImmediatePropagation();
      if (!e.repeat) toggleCheerHold();
      return;
    }
    const silentBit = () => post("/api/bits", { id: video.id }).then(r => { video.bits = r.video.bits; $("#bitsN").textContent = video.bits || ""; });
    const acts = {
      n: toggleCheerHold,
      " ": () => { tgl(); flash(el.paused ? "play" : "pause"); }, k: () => { tgl(); flash(el.paused ? "play" : "pause"); },
      j: () => seek(t - 10), l: () => seek(t + 10), ArrowLeft: () => seek(t - 5), ArrowRight: () => seek(t + 5),
      ArrowUp: () => { el.muted = false; el.volume = Math.min(1, el.volume + 0.05); }, ArrowDown: () => { el.volume = Math.max(0, el.volume - 0.05); },
      m: () => { el.muted = !el.muted; }, h: hype, c: cheer, f: full, t: theater, i: pip, Home: () => seek(0), End: () => seek(total() - 1),
      "ñ": () => $("#bBits").click(), "Ñ": () => $("#bBits").click(),
      ",": () => el.paused && seek(t - 1 / 30), ".": () => el.paused && seek(t + 1 / 30),
      "<": () => setSpeed(-1), ">": () => setSpeed(1), N: goNext, s: goNext,
      q: () => { const tt = total(); if (tt > 0) seek(cur() - Math.min(tt * 0.01, 10)); },
      w: () => { const tt = total(); if (tt > 0) seek(cur() + Math.min(tt * 0.01, 10)); },
      b: () => $("#bDel").onclick(null, true),
      r: async () => {
        const tt = total();
        const smart = localStorage.getItem("lt_smart_seek") === "1";
        if (smart && e.repeat) return;
        if (!smart) smartSeek = createSmartSeek();
        if (smart && !cheerBins) {
          if (loadingSmartSeek) return;
          loadingSmartSeek = true;
          try {
            const result = await api("/api/cheer-distribution?id=" + encodeURIComponent(video.id));
            if (!Array.isArray(result.bins) || result.bins.length !== 100 ||
                result.bins.some(n => !Number.isFinite(n) || n < 0)) {
              throw new Error(result.error || "Distribución de Cheers no válida");
            }
            cheerBins = result.bins;
          } catch (error) {
            console.error("No se pudo cargar la distribución de Cheers:", error);
            if (isAlive()) toast("⚠ No se pudo cargar la distribución de Cheers");
            return;
          } finally {
            loadingSmartSeek = false;
          }
          if (!isAlive() || localStorage.getItem("lt_smart_seek") !== "1") return;
        }
        const next = smart ? smartSeek(total(), cur(), getHeat(), performance.now(), cheerBins) : null;
        if (next) {
          seek(next.t);
          const label = next.kind === "cheer" ? "Zona frecuente de Cheers" :
            next.kind === "random" ? "Salto aleatorio" :
            next.views === 0 ? "Tramo sin reproducciones registradas" : "Tramo poco visto";
          toast(`✨ ${label} · ${fmtDur(next.t)}`);
        } else if (!smart && tt > 10) {
          const x = Math.floor(tt * (0.03 + Math.random() * 0.92));
          seek(x);
          toast("🎲 Salto a " + fmtDur(x));
        } else if (smart) {
          toast("No hay otro tramo disponible para explorar");
        }
        silentBit();
      },
      y: () => {
        const tt = total();
        if (tt > 10) {
          const heat = getHeat(), lo = 3, hi = 95, scores = [];
          for (let i = lo; i < hi; i++) {
            let value = 0;
            for (let j = -2; j <= 2; j++) value += (heat[i + j] || 0) * Math.exp(-(j * j) / 2);
            scores.push([value, i]);
          }
          scores.sort((a, b) => a[0] - b[0]);
          const cut = scores[Math.max(1, Math.ceil(scores.length * 0.2)) - 1][0];
          let pool = scores.filter(item => item[0] < cut);
          if (!pool.length) pool = scores.filter(item => item[0] <= cut);
          const bucket = pool[Math.floor(Math.random() * pool.length)][1];
          const x = Math.min(Math.floor(tt * (bucket + Math.random()) / 100), Math.floor(tt) - 1);
          seek(x); toast("🧭 Salto a zona poco vista: " + fmtDur(x));
        }
        silentBit();
      },
    };
    if (!acts[k] && /^[A-Z]$/.test(k) && "hcsrqwbny".includes(k.toLowerCase())) acts[k] = acts[k.toLowerCase()];
    if (/^[0-9]$/.test(k) && !/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) &&
        !e.target.isContentEditable && !$(".cmodal,.cropov")) {
      acts[k] = () => { if (!e.repeat) applyCheer(+k); };
    }
    const combo = !acts[k] && !/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) && !e.target.isContentEditable &&
      getCombos().find(cb => cb.shortcut && cb.shortcut === k.toLowerCase());
    if (combo) acts[k] = () => { if (!e.repeat) applyCombo(combo.id); };
    if (acts[k]) { e.preventDefault(); if (secondary) e.stopImmediatePropagation(); acts[k](); }
  };
}

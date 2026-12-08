export async function channelPage(name, qs, { $, HOME_CHIPS, S, api, avImg, avStyle, chipsBar, cleanups, compatibleOn, ctSel, esc, fmtViews, getSeed, hdLevel, hideBtn, homeFilterParams, hue, ico, ini, loadChannels, mountList, nextPlaylistSerial, originLabel, plural, startPlaylist, subBtn, toast, topOn, unrevOn, updateNoCheersCount, view }) {
  if (!S.channels.length) await loadChannels();
  const c = S.channels.find(x => x.name === name) || { name, count: 0, views: 0, duration: 0 };
  view.innerHTML = `<div class="chan-banner" style="background:linear-gradient(120deg,hsl(${hue(name)} 60% 28%),hsl(${(hue(name) + 70) % 360} 55% 18%))"></div>
    <div class="page"><div class="chan-head"><div class="bigav" style="${avStyle(name)}">${esc(ini(name))}${avImg(name)}</div>
    <div><h1>${esc(name)}</h1><div class="info">@${esc(name.toLowerCase().replace(/\s+/g, ""))} · ${plural(c.count, "vídeo", "vídeos")} · ${fmtViews(c.views)}${c.duration ? " · " + Math.round(c.duration / 3600) + " h de contenido" : ""}</div>
    <div class="actions">${subBtn(name)}<button class="btn" id="playAll" title="Reproducir los vídeos de este canal en orden aleatorio">${ico("play")} Reproducir todo</button>
    <button class="btn" id="bestMoments" aria-expanded="false" aria-controls="bestMomentsForm">${ico("play")} Ver mejores momentos</button>
    <button class="btn" id="addChannelPlaylist" data-playlist-channel="${esc(name)}" title="Añadir todos los vídeos actuales del canal a una lista">${ico("save")} Añadir a lista</button>${hideBtn(name)}</div>
    <form id="bestMomentsForm" hidden>
      <p>Los 50 mejores momentos del canal, en orden aleatorio, con un máximo de un momento por vídeo: su tramo más visto. Si hay menos vídeos con historial, se reproducen los disponibles. El historial divide cada vídeo en 100 tramos.</p>
      <label>Segundos por momento <input id="bestMomentSeconds" type="number" min="1" step="1" value="20" required></label>
      <button class="btn primary" type="submit">${ico("play")} Reproducir momentos</button>
    </form></div></div></div>`;
  const body = $(".page", view);
  const holder = document.createElement("div");
  const draw = k => {
    holder.innerHTML = "";
    mountList(holder, { ...homeFilterParams(k), channel: name }, { noAvatar: true });
  };
  const chips = chipsBar(HOME_CHIPS, "recent", draw);
  body.append(chips, holder);
  updateNoCheersCount(chips, name);
  document.title = name + " - LocalTube";
  let active = true;
  cleanups.push(() => { active = false; });
  const bestMoments = $("#bestMoments"), bestForm = $("#bestMomentsForm");
  bestMoments.onclick = () => {
    bestForm.hidden = !bestForm.hidden;
    bestMoments.setAttribute("aria-expanded", String(!bestForm.hidden));
    if (!bestForm.hidden) $("#bestMomentSeconds").focus();
  };
  bestForm.onsubmit = async e => {
    e.preventDefault();
    const submit = $("button", bestForm);
    if (submit.disabled || !bestForm.reportValidity()) return;
    const seconds = Number($("#bestMomentSeconds").value);
    if (!Number.isSafeInteger(seconds) || seconds < 1) {
      toast("Elige un número entero de segundos mayor que cero");
      return;
    }
    submit.disabled = true;
    const filters = JSON.stringify([topOn(), unrevOn(), hdLevel(), compatibleOn(), ctSel()]);
    try {
      const result = await api("/api/channel-best-moments?" + new URLSearchParams({
        channel: name, top: topOn() ? "1" : "0", unrev: unrevOn() ? "1" : "0",
        hd: hdLevel(), ct: ctSel().join(","),
      }));
      if (!active) return;
      if (filters !== JSON.stringify([topOn(), unrevOn(), hdLevel(), compatibleOn(), ctSel()])) {
        throw new Error("Los filtros han cambiado; vuelve a intentarlo");
      }
      if (!result.ok || !Array.isArray(result.items) ||
          result.items.some(item => typeof item.id !== "string" || !item.id ||
            !Number.isFinite(item.t) || item.t < 0)) {
        throw new Error(result.error || "Respuesta de momentos no válida");
      }
      const items = result.items.map(({ id, t }) => ({ id, t }));
      if (!items.length) { toast("No hay momentos con visionados registrados en este canal con los filtros actuales"); return; }
      for (let i = items.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [items[i], items[j]] = [items[j], items[i]];
      }
      startPlaylist(items.map(item => item.id), `Mejores momentos de ${name}`, {
        items, lim: seconds, channel: name, bestMoments: true, stopAtEnd: true,
        splitKey: `moments:${name}:${nextPlaylistSerial()}`,
      });
    } catch (error) {
      console.error("No se pudieron reproducir los mejores momentos:", error);
      if (active) toast("⚠ " + error.message);
    } finally {
      submit.disabled = false;
    }
  };
  const playAll = $("#playAll");
  playAll.onclick = async () => {
    if (playAll.disabled) return;
    playAll.disabled = true;
    const seed = getSeed();
    const filters = JSON.stringify([topOn(), unrevOn(), hdLevel(), compatibleOn(), ctSel()]);
    try {
      const ids = [], seen = new Set();
      let total = null;
      do {
        const r = await api("/api/videos?" + new URLSearchParams({
          channel: name, sort: "random", seed, limit: 10000, offset: ids.length, ids: 1
        }));
        if (!active) return;
        if (filters !== JSON.stringify([topOn(), unrevOn(), hdLevel(), compatibleOn(), ctSel()])) {
          throw new Error("Los filtros han cambiado; vuelve a intentarlo");
        }
        if (!Array.isArray(r.items) || !Number.isInteger(r.total) || r.total < 0 ||
            r.items.some(id => typeof id !== "string" || !id)) {
          throw new Error(r.error || "Respuesta de vídeos no válida");
        }
        if (total !== null && total !== r.total) throw new Error("El canal ha cambiado; vuelve a intentarlo");
        total = r.total;
        for (const id of r.items) {
          if (seen.has(id)) throw new Error("El canal ha cambiado; vuelve a intentarlo");
          seen.add(id);
          ids.push(id);
        }
        if ((!r.items.length && ids.length < total) || ids.length > total) {
          throw new Error("No se pudo cargar la lista completa del canal");
        }
      } while (ids.length < total);
      if (!ids.length) { toast("No hay vídeos en este canal con los filtros actuales"); return; }
      startPlaylist(ids, originLabel({ channel: name }), {
        channel: name, stopAtEnd: true, splitKey: `channel:${name}:${nextPlaylistSerial()}`
      });
    } catch (error) {
      console.error("No se pudo reproducir el canal:", error);
      if (active) toast("⚠ " + error.message);
    } finally {
      playAll.disabled = false;
    }
  };
  draw("recent");
}

export function channelsPage({ $, S, avImg, avStyle, chipsBar, enc, esc, fmtDur, ico, ini, loadChannels, plural, subBtn, view }) {
  view.innerHTML = "";
  const body = document.createElement("div");
  body.className = "page";
  const draw = k => {
    const list = [...S.channels];
    const cmp = {
      name: (a, b) => a.name.localeCompare(b.name),
      count: (a, b) => b.count - a.count,
      latest: (a, b) => b.latest - a.latest,
      views: (a, b) => b.views - a.views,
      hypes: (a, b) => b.hypes - a.hypes,
      wsec: (a, b) => b.wsec - a.wsec,
      cheers: (a, b) => b.cheers - a.cheers,
      likes: (a, b) => b.likes - a.likes,
      topcheer: (a, b) => b.top_cheer_count - a.top_cheer_count,
    }[k];
    list.sort(cmp);
    body.innerHTML = `<div class="h2">Canales <small>${list.length}</small></div><div class="chgrid">${list.map(c => `<a class="chcard ${c.hidden ? "is-hidden" : ""}" href="#/channel/${enc(c.name)}">${c.hidden ? `<span class="ch-hidden-badge" title="Este canal está oculto en recomendados">${ico("hide")} Oculto</span>` : ""}<div class="bigav" style="${avStyle(c.name)}">${esc(ini(c.name))}${avImg(c.name)}</div>
      <div class="n">${esc(c.name)}</div><div class="d">${plural(c.count, "vídeo", "vídeos")}</div>
      <div class="chstats" aria-label="Estadísticas del canal">
        <div class="chstat chstat-hype" title="Hypes" aria-label="Hypes: ${c.hypes || 0}"><span aria-hidden="true">${ico("hype")}</span><b>${c.hypes || 0}</b></div>
        <div class="chstat chstat-time" title="Tiempo visto" aria-label="Tiempo visto: ${fmtDur(c.wsec)}"><span aria-hidden="true">${ico("later")}</span><b>${fmtDur(c.wsec)}</b></div>
        <div class="chstat chstat-cheers" title="Cheers totales" aria-label="Cheers totales: ${c.cheers || 0}"><span aria-hidden="true">${ico("cheer")}</span><b>${c.cheers || 0}</b></div>
        <div class="chstat chstat-likes" title="Me gusta" aria-label="Me gusta: ${c.likes || 0}"><span aria-hidden="true">${ico("like")}</span><b>${c.likes || 0}</b></div>
        <div class="chstat chstat-bits" title="Bits" aria-label="Bits: ${c.bits || 0}"><span aria-hidden="true">${ico("bits")}</span><b>${c.bits || 0}</b></div>
        <div class="chstat chstat-top" title="Top 3 tipos de cheer más usados"><span aria-hidden="true">${ico("cheer")}</span>${(c.top_cheers || []).length ? `<ol>${c.top_cheers.map(t => `<li title="${esc(t.name)}: ${t.count}"><i style="background:${esc(t.color)}"></i><b>${esc(t.name)}</b><small>${t.count}</small></li>`).join("")}</ol>` : "<b>—</b>"}</div>
      </div>${subBtn(c.name)}</a>`).join("")}</div>`;
  };
  view.append(chipsBar([
    ["name", "A-Z"], ["count", "Más vídeos"], ["latest", "Actividad reciente"], ["views", "Más vistos"],
    ["hypes", "Más hypes"], ["wsec", "Más tiempo visto"], ["cheers", "Más cheers"],
    ["topcheer", "Cheer más repetido"], ["likes", "Más me gusta"],
  ], "name", draw), body);
  const go = () => loadChannels().then(() => draw($(".chip.on", view).dataset.k));
  go();
}

export function subsPage({ S, avImg, avStyle, enc, esc, ini, mountList, view }) {
  view.innerHTML = "";
  const subs = S.channels.filter(c => c.subscribed);
  const body = document.createElement("div");
  body.className = "page";
  body.innerHTML = `<div class="h2">Suscripciones</div>${subs.length ? `<div class="subrow">${subs.map(c => `<a href="#/channel/${enc(c.name)}"><div class="bigav" style="${avStyle(c.name)}">${esc(ini(c.name))}${avImg(c.name)}</div><span>${esc(c.name)}</span></a>`).join("")}</div>` : ""}<div class="h2">Novedades</div>`;
  view.append(body);
  const holder = document.createElement("div");
  body.append(holder);
  mountList(holder, { list: "subs", sort: "recent" }, { emptyTitle: "Sin suscripciones", emptyText: "Ve a «Canales» y suscríbete a los que más te gusten." });
}

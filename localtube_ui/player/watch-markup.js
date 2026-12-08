export function renderWatchMarkup({ v, chan, auto0, randomMode, randomSelection, date, rel, rsort0, RSORTS, ico, esc, enc, avStyle, ini, avImg, plural, subBtn, isTop, hideBtn, fmtViews, fmtWatch, fmtSize, relCard }) {
  return `<div class="watch-wrap"><div class="watch-main">
    <div class="watch-toolbar"><div class="cheer-quick" id="cheerQuick" aria-label="Añadir Cheer con tipo en este segundo"></div><button class="btn" id="bMulti" aria-pressed="false" title="Dos vídeos de la misma lista, con volumen independiente">${ico("theater")} Multisplit · 2 vídeos</button></div>
    <div class="watch-videos" id="watchVideos"><div class="primary-panel"><div class="player" id="player"><video id="vid" playsinline preload="auto"></video>
      <div class="ptitle">${esc(v.title)}</div><div class="flash" id="flash"></div><div class="spin" id="spin"></div><div class="endcard" id="endcard"></div>
      <div class="ctrl"><div class="bar" id="bar"><div class="track"><div class="buf" id="buf"></div><div class="played" id="played"></div></div><div class="mont" id="mont"></div><div class="ticks" id="ticks"></div><div class="knob" id="knob"></div><div class="tip" id="tip" hidden><img alt="" hidden><span></span></div></div>
        <div class="crow"><button id="bPlay" title="Reproducir (k)"></button><button id="bNext" title="Siguiente (Shift+N)">${ico("next")}</button>
          <div class="vol"><button id="bMute" title="Silenciar (m)"></button><input type="range" id="vol" min="0" max="1" step="0.02"></div><span class="time" id="time">0:00 / 0:00</span><span class="sp"></span>
          <button class="sw" id="bAuto" title="Reproducción automática"><div class="switch ${auto0 ? "on" : ""}" id="sw"></div></button>
          <button class="spd" id="bSpeed" title="Velocidad (< >)">1x</button><button id="bPip" title="Minireproductor (i)">${ico("pip")}</button>
          <button id="bTheater" title="Modo cine (t)">${ico("theater")}</button><button id="bFull" title="Pantalla completa (f)">${ico("full")}</button></div></div></div>
    <div class="below"><h1>${esc(v.title)}</h1>
      <div class="actions"><div class="chan"><a class="av" href="#/channel/${enc(v.channel)}" style="${avStyle(v.channel)}">${esc(ini(v.channel))}${avImg(v.channel)}</a>
        <div><a href="#/channel/${enc(v.channel)}"><b>${esc(v.channel)}</b></a><small>${plural(chan.count, "vídeo", "vídeos")}</small></div></div>${subBtn(v.channel)}
        <button class="btn hype" id="bHype" title="Marcar este segundo (H)">${ico("hype")}<b id="hypeN">${v.hype || ""}</b></button>
        <button class="btn bits" id="bBits" title="Dar 1 bit a este vídeo (Ñ)">${ico("bits")}<b id="bitsN">${v.bits || ""}</b></button>
        <button class="btn cheer" id="bCheer" title="Cheers en este segundo (C)" aria-label="Cheers">${ico("cheer")}<b id="cheerN"></b></button>
        <div class="pill"><button id="bLike" class="${v.liked > 0 ? "on" : ""}">${ico("like")}<span>${v.liked > 1 ? "×" + v.liked : ""}</span></button><button id="bDis" class="dn ${v.liked === -1 ? "on" : ""}" title="${v.liked > 0 ? "Quitar un me gusta" : "No me gusta"}">${ico("like")}</button></div>
        <button class="btn ${v.later ? "on" : ""}" id="bLater" title="Guardar para ver más tarde">${ico("save")}</button>
        <button class="btn" id="bPlaylist" data-playlist-video="${esc(v.id)}" title="Añadir a una lista" aria-label="Añadir a una lista">${ico("save")} Lista</button>
        <button class="btn" id="bShare" title="Copiar enlace">${ico("share")}</button>
        <button class="btn" id="bCapture" title="Selecciona una zona del fotograma y guárdala como .ico en la carpeta del vídeo (será imagen del canal)" aria-label="Capturar icono">${ico("camera")}</button>
        <button class="btn" id="bMove" title="Mover el v\u00eddeo a otra carpeta" aria-label="Mover">${ico("folder")}</button>
        <button class="btn" id="bAssociate" title="Asociar a otros canales" aria-label="Asociar a otros canales">${ico("chan")}</button>
        <button class="btn" id="bRename" title="Renombrar el v\u00eddeo" aria-label="Renombrar">${ico("edit")}</button>
        <button class="btn star" id="bTop" title="${isTop(v) ? "Quitar TOP del nombre" : "Poner TOP delante del nombre"}" aria-label="TOP">${ico("star")}</button>
        <button class="btn del" id="bDel" title="Borrar el archivo del disco" aria-label="Borrar">${ico("trash")}</button>${hideBtn(v.channel)}</div>
      ${randomMode ? `<div class="random-controls"><button class="btn ${randomMode === "pure" ? "on" : ""}" data-random-mode="pure">PURO</button><button class="btn ${randomMode === "guided" ? "on" : ""}" data-random-mode="guided" title="80 % puro; 20 % del grupo de canales con más Me gusta">GUIADO · 20 %</button>${randomMode === "guided" && ["guided", "pure"].includes(randomSelection) ? `<span class="random-source ${randomSelection === "guided" ? "is-guided" : ""}">${randomSelection === "guided" ? "★ Del 20 % guiado" : "🎲 Del 80 % puro"}</span>` : ""}</div>` : ""}
      <div class="associated-channels" id="associatedChannels"></div>
      <div class="moments" id="momRow"></div><div class="moments" id="cheerRow"></div>
      <div class="desc"><b><span id="viewsTxt">${fmtViews(v.views)}${fmtWatch(v.wsec)}</span> · ${date}</b>
        <div class="more">${v.width ? v.width + "×" + v.height + " · " : ""}${fmtSize(v.size)} · ${esc(v.ext.slice(1).toUpperCase())}<br>${esc(v.path)}</div></div></div></div>
    <section class="secondary-panel" id="secondaryPanel" aria-label="Vídeo secundario" hidden>
      <div class="secondary-head"><b>Secundario · misma lista</b><button class="btn" id="secondaryClose" aria-label="Cerrar secundario">×</button></div>
      <div id="secondaryMessage" role="status"></div>
      <div class="secondary-controls"><button class="btn" id="secondaryPrev">Anterior</button><button class="btn" id="secondaryNext">Siguiente</button></div>
      <label>Vídeo de la lista <select id="secondaryList"></select></label>
      <small>Los atajos de teclado controlan siempre el principal de la izquierda.</small>
    </section></div></div>
    <div class="watch-side"><div class="autoplay"><b style="color:var(--text)"><span id="relTitle">A continuación</span> <span id="relCount" style="font-weight:400;opacity:.7">(${rel.length + 1})</span></b>
      <select id="relSort" title="Ordenar la lista">${RSORTS.map(([k, l]) => `<option value="${k}" ${k === rsort0 ? "selected" : ""}>${l}</option>`).join("")}</select></div>
      <div id="relList">${[v, ...rel].map(relCard).join("").replace(/ src="\/thumb/g, ' data-src="/thumb')}</div></div></div>`;
}

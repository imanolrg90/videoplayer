export function createStatsPage({ $, api, curRoute, enc, esc, ico, plural, view }) {
  const fmtHours = s => { s = Math.round(s || 0); return s < 60 ? s + " s" : s < 3600 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(s < 36000 ? 1 : 0).replace(".", ",") + " h"; };
  const fmtNum = n => Number(n || 0).toLocaleString("es-ES");
  const fmtBytes = b => b >= 1e12 ? (b / 1e12).toFixed(2).replace(".", ",") + " TB" : b >= 1e9 ? (b / 1e9).toFixed(b >= 1e11 ? 0 : 1).replace(".", ",") + " GB" : Math.round(b / 1e6) + " MB";
  const MONTHS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];

  async function statsPage() {
    document.title = "Estadísticas - LocalTube";
    view.innerHTML = '<div class="page st-page"><div class="h2">Estadísticas</div><div class="st-kpis">' + '<div class="skel st-skel"></div>'.repeat(6) + "</div></div>";
    let d;
    try { d = await api("/api/stats"); } catch (e) { view.innerHTML = `<div class="empty"><b>No se pudieron cargar las estadísticas</b>${esc(e.message)}</div>`; return; }
    if (curRoute().parts[0] !== "stats") return;
    const T = d.totals, pct = (a, b) => b ? Math.round(a / b * 100) : 0;
    const kpi = (ic, label, value, sub, color) => `<div class="st-kpi" style="--c:${color}"><span class="st-kpi-ic">${ico(ic)}</span><div><small>${label}</small><b>${value}</b>${sub ? `<span>${sub}</span>` : ""}</div></div>`;
    const ring = (val, total, label, color) => {
      const p = pct(val, total), C = 2 * Math.PI * 42;
      return `<div class="st-ring" style="--c:${color}"><svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="42" class="bg"/><circle cx="50" cy="50" r="42" class="fg" stroke-dasharray="${C * p / 100} ${C}"/></svg><div><b>${p}%</b><small>${label}</small><span>${fmtNum(val)} / ${fmtNum(total)}</span></div></div>`;
    };
    const bars = (rows, fmt, href) => {
      const max = Math.max(1, ...rows.map(r => r[1]));
      return `<div class="st-bars">${rows.map(([k, v, extra]) => `<${href ? `a href="${href(k)}"` : "div"} class="st-bar"><span class="st-bar-k" title="${esc(k)}">${esc(k)}</span><span class="st-bar-t"><i style="width:${Math.max(1.5, v / max * 100)}%"></i></span><span class="st-bar-v">${fmt(v)}${extra ? `<small>${extra}</small>` : ""}</span></${href ? "a" : "div"}>`).join("")}</div>`;
    };

    // Mapa de actividad: columnas = semanas (lunes arriba)
    const act = d.activity, score = a => a.sec / 60 + a.hype * 2 + a.cheer + a.like * 2;
    const maxA = Math.max(1, ...act.map(score));
    const first = new Date(act[0].day + "T00:00"), pad = (first.getDay() + 6) % 7;
    const cells = Array(pad).fill('<i class="st-hm-x"></i>').concat(act.map(a => {
      const s = score(a), lvl = s <= 0 ? 0 : Math.min(4, 1 + Math.floor(s / maxA * 3.999));
      const dt = new Date(a.day + "T00:00");
      return `<i class="l${lvl}" title="${dt.getDate()} ${MONTHS[dt.getMonth()]}: ${fmtHours(a.sec)} vistos · ${a.like} me gusta · ${a.hype} hype · ${a.cheer} cheers"></i>`;
    }));
    const weekSec = act.slice(-7).reduce((x, a) => x + a.sec, 0), weekEv = act.slice(-7).reduce((x, a) => x + a.hype + a.cheer, 0);

    // Horas del día
    const H = d.hours, useSec = H.some(h => h.sec > 0), hv = h => useSec ? h.sec : h.events, maxH = Math.max(1, ...H.map(hv));
    const peak = H.reduce((b, h, i) => hv(h) > hv(H[b]) ? i : b, 0);
    const hoursHtml = `<div class="st-hours">${H.map((h, i) => `<div title="${String(i).padStart(2, "0")}:00 · ${useSec ? fmtHours(h.sec) + " vistos" : h.events + " marcas"}"><i style="height:${Math.max(2, hv(h) / maxH * 100)}%" class="${i === peak && hv(h) > 0 ? "pk" : ""}"></i><span>${i % 3 === 0 ? i : ""}</span></div>`).join("")}</div>`;

    // Añadidos por mes
    const maxM = Math.max(1, ...d.added.map(a => a[1]));
    const addedHtml = `<div class="st-cols">${d.added.map(([m, n]) => `<div title="${fmtNum(n)} vídeos"><b>${fmtNum(n)}</b><i style="height:${Math.max(2, n / maxM * 100)}%"></i><span>${MONTHS[+m.slice(5) - 1]}</span></div>`).join("")}</div>`;

    const topVid = d.top_videos.map(v => `<a class="st-vid" href="#/watch/${v.id}"><img loading="lazy" src="/thumb/${v.id}.jpg" alt="" onerror="this.style.opacity=0"><span><b>${esc(v.title)}</b><small>${esc(v.channel)} · ${fmtHours(v.sec)}</small></span></a>`).join("");
    const chHref = k => "#/channel/" + enc(k);

    view.innerHTML = `<div class="page st-page">
    <div class="h2">Estadísticas <small>${fmtNum(T.videos)} vídeos</small></div>
    <div class="st-kpis">
      ${kpi("play", "Biblioteca", fmtNum(T.videos) + " vídeos", `${fmtNum(T.channels)} canales · ${fmtHours(T.duration)}`, "#ff2d3d")}
      ${kpi("folder", "Almacenamiento", fmtBytes(T.size), `media ${fmtBytes(T.size / Math.max(1, T.videos))}/vídeo`, "#a855f7")}
      ${kpi("history", "Tiempo visto", fmtHours(T.wsec), `${fmtNum(T.views)} reproducciones`, "#3ea6ff")}
      ${kpi("hype", "Hype", fmtNum(T.hypes), "momentos marcados", "#ff9d3d")}
      ${kpi("cheer", "Cheers", fmtNum(T.cheers), `${fmtNum(T.bits)} bits`, "#3ddc84")}
      ${kpi("star", "TOP", fmtNum(T.top), `${fmtNum(T.liked)} con me gusta`, "#ffc53d")}
    </div>
    <div class="st-grid">
      <section class="st-card st-wide"><header><h3>Actividad</h3><span>últimas ${Math.round(act.length / 7)} semanas · esta semana ${weekSec ? fmtHours(weekSec) + " vistos y " : ""}${plural(weekEv, "marca", "marcas")}</span></header>
        <div class="st-hm">${cells.join("")}</div>
        <div class="st-legend">Menos <i class="l0"></i><i class="l1"></i><i class="l2"></i><i class="l3"></i><i class="l4"></i> Más</div>
        ${d.log_since ? "" : '<p class="st-note">El tiempo visto por día se registra a partir de ahora; hasta entonces la actividad se basa en hypes y cheers.</p>'}</section>
      <section class="st-card"><header><h3>Progreso</h3></header><div class="st-rings">
        ${ring(T.videos - T.unrev, T.videos, "Revisados", "#3ea6ff")}${ring(T.seen, T.videos, "Vistos alguna vez", "#3ddc84")}${ring(T.completed, T.videos, "Terminados", "#ff9d3d")}</div></section>
      <section class="st-card"><header><h3>Horas del día</h3><span>${hv(H[peak]) > 0 ? `pico a las ${peak}:00` : "sin datos"}${useSec ? "" : " · según marcas"}</span></header>${hoursHtml}</section>
      <section class="st-card"><header><h3>Canales más vistos</h3></header>${d.top_channels.length ? bars(d.top_channels.map(c => [c.name, c.sec, plural(c.videos, "vídeo", "vídeos")]), fmtHours, chHref) : '<p class="st-note">Aún no hay tiempo visto.</p>'}</section>
      <section class="st-card"><header><h3>Vídeos más vistos</h3></header><div class="st-vids">${topVid || '<p class="st-note">Aún no hay tiempo visto.</p>'}</div></section>
      <section class="st-card"><header><h3>Espacio por carpeta</h3></header>${bars(d.storage.map(s => [s.root, s.size, plural(s.videos, "vídeo", "vídeos")]), fmtBytes)}
        <h4>Canales que más ocupan</h4>${bars(d.big_channels.map(c => [c.name, c.size]), fmtBytes, chHref)}</section>
      <section class="st-card"><header><h3>Añadidos por mes</h3><span>último año</span></header>${addedHtml}</section>
      <section class="st-card"><header><h3>Resolución</h3></header>${bars(d.resolution, fmtNum)}</section>
      <section class="st-card"><header><h3>Duración</h3></header>${bars(d.durations, fmtNum)}</section>
      <section class="st-card st-wide" id="stLikes"></section>
      <section class="st-card st-wide" id="stCh"></section>
    </div></div>`;
    const hm = $(".st-hm"); if (hm) hm.scrollLeft = hm.scrollWidth;
    statsLikes(d);
    statsChannels(d.channels || []);
  }

  function statsLikes(d) {
    const box = $("#stLikes"); if (!box) return;
    const span = +localStorage.lt_st_likes || 30, act = d.activity.slice(-span);
    const tot = act.reduce((x, a) => x + a.like, 0), max = Math.max(1, ...act.map(a => a.like));
    const best = act.reduce((b, a) => a.like > b.like ? a : b, act[0]);
    const dl = s => { const t = new Date(s + "T00:00"); return t.getDate() + " " + MONTHS[t.getMonth()]; };
    const since = d.like_since ? act.filter(a => a.day >= d.like_since).length : 0;
    const tabs = [[30, "30 días"], [90, "90 días"], [182, "6 meses"]].map(([n, l]) => `<button data-n="${n}" class="${n === span ? "on" : ""}">${l}</button>`).join("");
    box.innerHTML = `<header><h3>Me gusta por día</h3><span>${fmtNum(tot)} en el periodo · media ${(tot / Math.max(1, since || act.length)).toFixed(1).replace(".", ",")}/día${best && best.like ? ` · récord ${best.like} (${dl(best.day)})` : ""} · ${fmtNum(d.totals.likes)} en total</span><div class="st-seg">${tabs}</div></header>
    <div class="st-cols st-likes${span > 30 ? " dense" : ""}">${act.map((a, i) => `<div data-i="${i}"><i style="height:${a.like ? Math.max(3, a.like / max * 100) : 0}%"></i><span>${span <= 30 ? (new Date(a.day + "T00:00").getDate() % 5 === 1 ? new Date(a.day + "T00:00").getDate() : "") : (a.day.slice(8) === "01" ? MONTHS[+a.day.slice(5, 7) - 1] : "")}</span></div>`).join("")}</div>
    ${d.like_since ? "" : '<p class="st-note">Los «me gusta» se registran por día a partir de ahora; los anteriores no tienen fecha.</p>'}`;
    box.querySelectorAll(".st-seg button").forEach(b => b.onclick = () => { localStorage.lt_st_likes = b.dataset.n; statsLikes(d); });
    const tip = document.createElement("div"); tip.className = "st-tip"; box.appendChild(tip);
    const cols = box.querySelector(".st-likes");
    cols.onmousemove = e => {
      const el = e.target.closest("[data-i]"); if (!el) { tip.classList.remove("on"); return; }
      const a = act[+el.dataset.i], ch = a.like_ch || [], more = ch.length - 8;
      tip.innerHTML = `<b>${dl(a.day)}</b><span class="st-tip-n">${plural(a.like, "me gusta", "me gusta")}</span>` +
        (ch.length ? `<ul>${ch.slice(0, 8).map(([n, k]) => `<li><span>${esc(n)}</span><b>${k}</b></li>`).join("")}</ul>${more > 0 ? `<small>y ${plural(more, "canal más", "canales más")}</small>` : ""}` : "");
      tip.classList.add("on"); tip.style.left = "0px";
      const r = box.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      let x = e.clientX - r.left + 14; if (x + w > r.width - 4) x = e.clientX - r.left - w - 14;
      tip.style.left = Math.max(4, x) + "px";
      tip.style.top = (e.clientY - h - 12 < 64 ? e.clientY - r.top + 16 : e.clientY - r.top - h - 12) + "px";
    };
    cols.onmouseleave = () => tip.classList.remove("on");
  }

  const ST_COLS = [
    ["name", "Canal", c => `<a href="#/channel/${enc(c.name)}">${esc(c.name)}</a>`],
    ["videos", "Vídeos", c => fmtNum(c.videos)],
    ["size", "Tamaño", c => fmtBytes(c.size)],
    ["duration", "Duración", c => fmtHours(c.duration)],
    ["views", "Vistas", c => fmtNum(c.views)],
    ["seenp", "% visto", c => c.seenp + "%"],
    ["wsec", "Tiempo visto", c => c.wsec ? fmtHours(c.wsec) : "—"],
    ["likes", "Me gusta", c => fmtNum(c.likes)],
    ["hypes", "Hype", c => fmtNum(c.hypes)],
    ["cheers", "Cheers", c => fmtNum(c.cheers)],
    ["bits", "Bits", c => fmtNum(c.bits)],
    ["unrev", "Sin revisar", c => c.unrev ? fmtNum(c.unrev) : "—"],
    ["latest", "Último", c => c.latest ? new Date(c.latest * 1000).toLocaleDateString("es-ES") : "—"],
  ];

  function statsChannels(rows) {
    const box = $("#stCh"); if (!box) return;
    rows.forEach(c => { c.seenp = c.videos ? Math.round(c.seen / c.videos * 100) : 0; });
    let [key, dir] = (localStorage.lt_st_sort || "wsec:-1").split(":"); dir = +dir || -1;
    if (!ST_COLS.some(c => c[0] === key)) key = "wsec";
    let filter = "";
    box.innerHTML = `<header><h3>Por canal</h3><span>${plural(rows.length, "canal", "canales")} · pulsa una columna para ordenar</span><input class="st-filter" type="search" placeholder="Filtrar canales…"></header><div class="st-table"><table><thead><tr></tr></thead><tbody></tbody></table></div>`;
    const draw = () => {
      box.querySelector("thead tr").innerHTML = ST_COLS.map(([k, l]) => `<th data-k="${k}" class="${k === key ? (dir > 0 ? "asc" : "desc") : ""}${k === "name" ? " l" : ""}">${l}</th>`).join("");
      const f = filter.toLowerCase();
      const list = rows.filter(c => !f || c.name.toLowerCase().includes(f)).sort((a, b) => {
        const x = a[key] ?? 0, y = b[key] ?? 0;
        return (typeof x === "string" ? x.localeCompare(y, "es", { sensitivity: "base" }) : x - y) * dir || a.name.localeCompare(b.name, "es");
      });
      box.querySelector("tbody").innerHTML = list.map(c => `<tr>${ST_COLS.map(([k, , f]) => `<td class="${k === "name" ? "l" : ""}${k === key ? " on" : ""}">${f(c)}</td>`).join("")}</tr>`).join("") || `<tr><td colspan="${ST_COLS.length}" class="l">Sin resultados</td></tr>`;
      box.querySelectorAll("th").forEach(th => th.onclick = () => {
        const k = th.dataset.k;
        if (k === key) dir = -dir; else { key = k; dir = k === "name" ? 1 : -1; }
        localStorage.lt_st_sort = key + ":" + dir; draw();
      });
    };
    box.querySelector(".st-filter").oninput = e => { filter = e.target.value.trim(); draw(); };
    draw();
  }

  return statsPage;
}

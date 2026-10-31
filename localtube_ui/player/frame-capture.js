export function mountFrameCapture({ $, pl, el, cur, post, toast, videoId }) {
  $("#bCapture").onclick = ev => {
    if (pl.querySelector(".cropov")) return;
    const b = ev.currentTarget, t = cur();
    el.pause();
    const ov = document.createElement("div"); ov.className = "cropov";
    ov.innerHTML = '<div class="crophint">Arrastra para seleccionar la zona (Esc cancela)</div><div class="cropbox" hidden></div>';
    pl.appendChild(ov);
    const box = ov.querySelector(".cropbox");
    const vr = () => {
      const r = el.getBoundingClientRect(), vw = el.videoWidth || r.width, vh = el.videoHeight || r.height;
      const sc = Math.min(r.width / vw, r.height / vh), w = vw * sc, h = vh * sc;
      return { x: r.left + (r.width - w) / 2, y: r.top + (r.height - h) / 2, w, h };
    };
    let sx = 0, sy = 0, drag = false;
    const close = () => { ov.remove(); document.removeEventListener("keydown", esc, true); };
    const esc = e => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
    document.addEventListener("keydown", esc, true);
    const clampPt = e => { const r = vr(); return [Math.min(r.x + r.w, Math.max(r.x, e.clientX)), Math.min(r.y + r.h, Math.max(r.y, e.clientY))]; };
    const draw = (x, y) => {
      const o = ov.getBoundingClientRect();
      box.hidden = false;
      box.style.left = Math.min(sx, x) - o.left + "px"; box.style.top = Math.min(sy, y) - o.top + "px";
      box.style.width = Math.abs(x - sx) + "px"; box.style.height = Math.abs(y - sy) + "px";
    };
    ov.onpointerdown = e => { e.stopPropagation(); drag = true; ov.setPointerCapture(e.pointerId); [sx, sy] = clampPt(e); draw(sx, sy); };
    ov.onpointermove = e => { if (drag) { const [x, y] = clampPt(e); draw(x, y); } };
    ov.onpointerup = async e => {
      if (!drag) return; drag = false;
      const [x, y] = clampPt(e), r = vr();
      const bx = [(Math.min(sx, x) - r.x) / r.w, (Math.min(sy, y) - r.y) / r.h, Math.abs(x - sx) / r.w, Math.abs(y - sy) / r.h];
      close();
      if (bx[2] < 0.01 || bx[3] < 0.01) { toast("Selección demasiado pequeña"); return; }
      b.disabled = true;
      let res;
      try { res = await post("/api/capture", { id: videoId, t, box: bx }); } catch (_) { res = { ok: false, error: "No se pudo contactar con el servidor" }; }
      b.disabled = false;
      toast(res.ok ? "📷 Guardado: " + res.name : "⚠ " + (res.error || "Error"));
    };
  };
}

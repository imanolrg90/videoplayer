const CT_PALETTE = [
  "#3ddc84", "#ff5252", "#448aff", "#ffd740", "#e040fb",
  "#ff9100", "#18ffff", "#ff80ab", "#b2ff59", "#9e9e9e",
];

export function openCheerEditor(cid, { state, videoId, post, toast, esc, drawMoments }) {
  const ov = document.createElement("div");
  ov.className = "cmodal";
  let editingTypes = false, draft = [];
  let pending = cid != null;
  const close = async () => {
    ov.remove();
    window.removeEventListener("keydown", kd, true);
    if (!pending) return;
    pending = false;
    const r = await post("/api/cheer_del", { id: videoId, hid: cid });
    if (r.cheers) {
      state.cheers = r.cheers;
      drawMoments();
    }
    toast("Cheer cancelado");
  };
  const sync = () => ov.querySelectorAll(".ctrow").forEach((row, i) => {
    if (!draft[i]) return;
    draft[i].name = row.querySelector("input:not(.ccol)").value;
    draft[i].color = row.querySelector(".ccol").value;
  });
  const assignType = async (cheerId, typeId, name) => {
    const r = await post("/api/cheer_type", { id: videoId, hid: cheerId, type: typeId });
    if (!r.ok) return toast("⚠ " + (r.error || "No se pudo editar el Cheer"));
    state.cheers = r.cheers;
    toast(name ? "\u{1F37B} " + name : "Cheer sin tipo");
    pending = false;
    await close();
    drawMoments();
  };
  const pick = async i => {
    const t = state.ctypes[i];
    if (!t) return;
    await assignType(cid, t.id, t.name);
  };
  const render = () => {
    if (editingTypes) {
      ov.innerHTML = `<div class="cbox"><h3>Tipos de cheers (teclas 0-9)</h3>${draft.map((t, i) => `<div class="ctrow"><kbd style="background:${t.color || CT_PALETTE[i % CT_PALETTE.length]};color:#000">${i}</kbd><input maxlength="30" value="${esc(t.name)}" placeholder="Nombre del tipo"><input type="color" class="ccol" value="${t.color || CT_PALETTE[i % CT_PALETTE.length]}" title="Color en el timeline"><button data-act="up" data-i="${i}">\u2191</button><button data-act="down" data-i="${i}">\u2193</button><button data-act="del" data-i="${i}">\u00d7</button></div>`).join("")}
          <div class="cfoot"><button class="btn" data-act="back">Volver a los Cheers</button>${draft.length < 10 ? '<button class="btn" data-act="add">+ A\u00f1adir</button>' : ""}<button class="btn primary" data-act="save">Guardar tipos</button></div></div>`;
    } else {
      ov.innerHTML = `<div class="cbox cheer-editor"><h3>\u{1F37B} Cheers de este v\u00eddeo <small>${state.cheers.length}</small></h3>
          <section class="cheer-type-picker"><b>Elige el tipo para el Cheer nuevo</b><div class="cheer-type-options">
            ${state.ctypes.map((t, i) => `<button class="ctype" data-pick-type="${t.id}" data-pick-name="${esc(t.name)}" style="border-left:4px solid ${t.color || "#3ddc84"}"><kbd style="background:${t.color || "#3ddc84"};color:#000;border-color:${t.color || "#3ddc84"}">${i}</kbd>${esc(t.name)}</button>`).join("")}
            <button class="ctype" data-pick-type=""><kbd>\u2014</kbd>Sin tipo</button>
          </div></section>
          <p class="cheer-help">Edita el segundo o el tipo de cada Cheer de la lista.</p>
          <div class="cheer-edit-list">${state.cheers.map(m => `<div class="cheer-edit-row" data-cid="${m.id}">
            <label><span>Segundo</span><input type="number" min="0" step="0.1" value="${Number(m.t).toFixed(1)}" data-time aria-label="Segundo del Cheer"></label>
            <label><span>Tipo</span><select data-type aria-label="Tipo de Cheer"><option value="">Sin tipo</option>${state.ctypes.map(t => `<option value="${t.id}" ${Number(m.type) === t.id ? "selected" : ""}>${esc(t.name)}</option>`).join("")}</select></label>
            <button class="btn primary" data-act="save-cheer">Guardar</button><button class="btn cheer-delete" data-act="delete-cheer" title="Eliminar este Cheer">\u00d7</button>
          </div>`).join("") || '<div class="ctempty">Todav\u00eda no hay Cheers en este v\u00eddeo.</div>'}</div>
          <div class="cfoot"><button class="btn" data-act="edit">\u2699 Editar tipos</button><button class="btn" data-act="close">Cerrar</button></div></div>`;
    }
  };
  ov.addEventListener("input", e => {
    if (!e.target.classList.contains("ccol")) return;
    const k = e.target.closest(".ctrow").querySelector("kbd");
    k.style.background = e.target.value;
  });
  ov.addEventListener("click", async e => {
    if (e.target === ov) return close();
    const b = e.target.closest("button");
    if (!b) return;
    if (b.hasAttribute("data-pick-type")) {
      return assignType(cid, b.dataset.pickType || null, b.dataset.pickName || "");
    }
    const row = b.closest(".cheer-edit-row");
    if (row && b.dataset.act === "save-cheer") {
      const t = Number(row.querySelector("[data-time]").value);
      if (!Number.isFinite(t) || t < 0) return toast("⚠ El segundo del Cheer no es válido");
      const type = row.querySelector("[data-type]").value;
      const r = await post("/api/cheer_edit", { id: videoId, hid: +row.dataset.cid, t, type: type || null });
      if (!r.ok) return toast("⚠ " + (r.error || "No se pudo editar el Cheer"));
      state.cheers = r.cheers;
      drawMoments();
      toast("✅ Cheer actualizado");
      return render();
    }
    if (row && b.dataset.act === "delete-cheer") {
      const r = await post("/api/cheer_del", { id: videoId, hid: +row.dataset.cid });
      if (!r.ok) return toast("⚠ " + (r.error || "No se pudo borrar el Cheer"));
      state.cheers = r.cheers;
      drawMoments();
      toast("Cheer eliminado");
      return render();
    }
    const i = +b.dataset.i, act = b.dataset.act;
    if (!act) return pick(i);
    if (act === "close") return close();
    if (act === "back") { editingTypes = false; return render(); }
    if (act === "edit") {
      editingTypes = true;
      draft = state.ctypes.map(t => ({ ...t }));
      if (!draft.length) draft.push({ name: "" });
      return render();
    }
    sync();
    if (act === "add") {
      draft.push({ name: "" });
      render();
      const ins = ov.querySelectorAll(".ctrow input:not(.ccol)");
      ins[ins.length - 1].focus();
      return;
    }
    if (act === "del") draft.splice(i, 1);
    if (act === "up" && i > 0) [draft[i - 1], draft[i]] = [draft[i], draft[i - 1]];
    if (act === "down" && i < draft.length - 1) [draft[i + 1], draft[i]] = [draft[i], draft[i + 1]];
    if (act === "save") {
      const r = await post("/api/ctypes", { types: draft });
      if (!r.ok) return toast("⚠ " + (r.error || "No se pudieron guardar los tipos"));
      state.ctypes = r.ctypes;
      editingTypes = false;
      drawMoments();
      return render();
    }
    render();
  });
  const kd = e => {
    if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); return close(); }
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    e.stopPropagation();
    e.preventDefault();
    if (!editingTypes && /^[0-9]$/.test(e.key)) pick(+e.key);
  };
  window.addEventListener("keydown", kd, true);
  render();
  document.body.append(ov);
}

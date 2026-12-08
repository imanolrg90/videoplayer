const CT_PALETTE = [
  "#3ddc84", "#ff5252", "#448aff", "#ffd740", "#e040fb",
  "#ff9100", "#18ffff", "#ff80ab", "#b2ff59", "#9e9e9e",
];

export function openCheerEditor(cid, { state, videoId, post, toast, esc, drawMoments }) {
  const ov = document.createElement("div");
  ov.className = "cmodal";
  let editingTypes = false, editingCombos = false, draft = [], comboDraft = [];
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
  const syncCombos = () => ov.querySelectorAll(".cmbrow").forEach((row, i) => {
    if (!comboDraft[i]) return;
    comboDraft[i].name = row.querySelector(".cmbname").value;
    comboDraft[i].shortcut = row.querySelector(".cmbkey").value;
    comboDraft[i].types = [...row.querySelectorAll("[data-ct]:checked")].map(x => +x.dataset.ct);
  });
  const refreshComboKeys = () => {
    ov.querySelectorAll(".cmbkey").forEach((select, i) => {
      const used = new Set(comboDraft.filter((_, j) => j !== i).map(cb => cb.shortcut).filter(Boolean));
      select.innerHTML = '<option value="">Sin tecla</option>' + state.comboKeys
        .filter(key => !used.has(key))
        .map(key => `<option value="${esc(key)}" ${comboDraft[i].shortcut === key ? "selected" : ""}>${esc(key.toUpperCase())}</option>`).join("");
    });
  };
  const typeColor = id => (state.ctypes.find(t => t.id === id) || {}).color || "#3ddc84";
  const applyCombo = async comboId => {
    const combo = state.ccombos.find(x => x.id === comboId);
    if (!combo) return;
    const r = await post("/api/cheer_combo", { id: videoId, hid: cid, combo: comboId });
    if (!r.ok) return toast("⚠ " + (r.error || "No se pudo aplicar el combo"));
    state.cheers = r.cheers;
    toast("\u{1F37B} " + combo.name);
    pending = false;
    await close();
    drawMoments();
  };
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
    if (editingCombos) {
      ov.innerHTML = `<div class="cbox combo-editor"><h3>Combos de cheers</h3>
          <p class="cheer-help">Un combo añade varios tipos en el mismo segundo. Marca al menos dos tipos. Solo aparecen teclas libres; las letras no distinguen mayúsculas.</p>
          <div class="combo-edit-list">
          ${comboDraft.map((cb, i) => `<div class="cmbrow"><input class="cmbname" maxlength="30" value="${esc(cb.name)}" placeholder="Nombre del combo">
            <select class="cmbkey" aria-label="Tecla del combo"></select>
            <div class="cmb-types">${state.ctypes.map((t, k) => `<label style="--ctc:${t.color || "#3ddc84"}"><input type="checkbox" data-ct="${t.id}" ${cb.types.includes(t.id) ? "checked" : ""}>${k} · ${esc(t.name)}</label>`).join("")}</div>
            <button data-act="cup" data-i="${i}">\u2191</button><button data-act="cdown" data-i="${i}">\u2193</button><button data-act="cdel" data-i="${i}" title="Quitar combo">\u00d7</button></div>`).join("") || '<div class="ctempty">Todavía no hay combos.</div>'}
          </div>
          <div class="cfoot"><button class="btn" data-act="back">Volver a los Cheers</button><button class="btn" data-act="cadd">+ Añadir combo</button><button class="btn primary" data-act="csave">Guardar combos</button></div></div>`;
      refreshComboKeys();
      return;
    }
    if (editingTypes) {
      ov.innerHTML = `<div class="cbox"><h3>Tipos de cheers (teclas 0-9)</h3>${draft.map((t, i) => `<div class="ctrow"><kbd style="background:${t.color || CT_PALETTE[i % CT_PALETTE.length]};color:#000">${i}</kbd><input maxlength="30" value="${esc(t.name)}" placeholder="Nombre del tipo"><input type="color" class="ccol" value="${t.color || CT_PALETTE[i % CT_PALETTE.length]}" title="Color en el timeline"><button data-act="up" data-i="${i}">\u2191</button><button data-act="down" data-i="${i}">\u2193</button><button data-act="del" data-i="${i}">\u00d7</button></div>`).join("")}
          <div class="cfoot"><button class="btn" data-act="back">Volver a los Cheers</button>${draft.length < 10 ? '<button class="btn" data-act="add">+ A\u00f1adir</button>' : ""}<button class="btn primary" data-act="save">Guardar tipos</button></div></div>`;
    } else {
      ov.innerHTML = `<div class="cbox cheer-editor"><h3>\u{1F37B} Cheers de este v\u00eddeo <small>${state.cheers.length}</small></h3>
          <section class="cheer-type-picker"><b>Elige el tipo para el Cheer nuevo</b><div class="cheer-type-options">
            ${state.ctypes.map((t, i) => `<button class="ctype" data-pick-type="${t.id}" data-pick-name="${esc(t.name)}" style="border-left:4px solid ${t.color || "#3ddc84"}"><kbd style="background:${t.color || "#3ddc84"};color:#000;border-color:${t.color || "#3ddc84"}">${i}</kbd>${esc(t.name)}</button>`).join("")}
            <button class="ctype" data-pick-type=""><kbd>\u2014</kbd>Sin tipo</button>
            ${(state.ccombos || []).map(cb => `<button class="ctype combo" data-pick-combo="${cb.id}" title="${esc(cb.types.map(id => (state.ctypes.find(t => t.id === id) || {}).name || "").join(" + "))}"><kbd>${esc((cb.shortcut || "").toUpperCase())}${cb.types.map(id => `<i style="background:${typeColor(id)}"></i>`).join("")}</kbd>${esc(cb.name)}</button>`).join("")}
          </div></section>
          <p class="cheer-help">Edita el segundo o el tipo de cada Cheer de la lista.</p>
          <div class="cheer-edit-list">${state.cheers.map(m => `<div class="cheer-edit-row" data-cid="${m.id}">
            <label><span>Segundo</span><input type="number" min="0" step="0.1" value="${Number(m.t).toFixed(1)}" data-time aria-label="Segundo del Cheer"></label>
            <label><span>Tipo</span><select data-type aria-label="Tipo de Cheer"><option value="">Sin tipo</option>${state.ctypes.map(t => `<option value="${t.id}" ${Number(m.type) === t.id ? "selected" : ""}>${esc(t.name)}</option>`).join("")}</select></label>
            <button class="btn primary" data-act="save-cheer">Guardar</button><button class="btn cheer-delete" data-act="delete-cheer" title="Eliminar este Cheer">\u00d7</button>
          </div>`).join("") || '<div class="ctempty">Todav\u00eda no hay Cheers en este v\u00eddeo.</div>'}</div>
          <div class="cfoot"><button class="btn" data-act="edit">\u2699 Editar tipos</button><button class="btn" data-act="combos">\u2795 Editar combos</button><button class="btn" data-act="close">Cerrar</button></div></div>`;
    }
  };
  ov.addEventListener("input", e => {
    if (!e.target.classList.contains("ccol")) return;
    const k = e.target.closest(".ctrow").querySelector("kbd");
    k.style.background = e.target.value;
  });
  ov.addEventListener("change", e => {
    if (!e.target.classList.contains("cmbkey")) return;
    syncCombos();
    refreshComboKeys();
  });
  ov.addEventListener("click", async e => {
    if (e.target === ov) return close();
    const b = e.target.closest("button");
    if (!b) return;
    if (b.hasAttribute("data-pick-type")) {
      return assignType(cid, b.dataset.pickType || null, b.dataset.pickName || "");
    }
    if (b.dataset.pickCombo) return applyCombo(+b.dataset.pickCombo);
    if (editingCombos) {
      const i = +b.dataset.i, act = b.dataset.act;
      syncCombos();
      if (act === "back") { editingCombos = false; return render(); }
      if (act === "cadd") comboDraft.push({ name: "", types: [] });
      if (act === "cdel") comboDraft.splice(i, 1);
      if (act === "cup" && i > 0) [comboDraft[i - 1], comboDraft[i]] = [comboDraft[i], comboDraft[i - 1]];
      if (act === "cdown" && i < comboDraft.length - 1) [comboDraft[i + 1], comboDraft[i]] = [comboDraft[i], comboDraft[i + 1]];
      if (act === "csave") {
        const bad = comboDraft.find(cb => cb.name.trim() && cb.types.length < 2);
        if (bad) return toast(`⚠ El combo «${bad.name.trim()}» necesita al menos dos tipos`);
        const r = await post("/api/ccombos", { combos: comboDraft.filter(cb => cb.name.trim()) });
        if (!r.ok) return toast("⚠ " + (r.error || "No se pudieron guardar los combos"));
        state.ccombos = r.ccombos;
        editingCombos = false;
        drawMoments();
        toast("✅ Combos guardados");
        return render();
      }
      render();
      if (act === "cadd") { const ins = ov.querySelectorAll(".cmbname"); ins[ins.length - 1].focus(); }
      return;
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
    if (act === "combos") {
      editingCombos = true;
      comboDraft = (state.ccombos || []).map(cb => ({ ...cb, types: [...cb.types] }));
      if (!comboDraft.length) comboDraft.push({ name: "", types: [] });
      return render();
    }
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
      if (state.ccombos) state.ccombos = state.ccombos
        .map(cb => ({ ...cb, types: cb.types.filter(id => r.ctypes.some(t => t.id === id)) }))
        .filter(cb => cb.types.length >= 2);
      editingTypes = false;
      drawMoments();
      return render();
    }
    render();
  });
  const kd = e => {
    if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); return close(); }
    e.stopPropagation();
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    e.preventDefault();
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    if (!editingTypes && !editingCombos && /^[0-9]$/.test(e.key)) pick(+e.key);
    if (!editingTypes && !editingCombos) {
      const combo = (state.ccombos || []).find(cb => cb.shortcut && cb.shortcut === e.key.toLowerCase());
      if (combo) applyCombo(combo.id);
    }
  };
  window.addEventListener("keydown", kd, true);
  render();
  document.body.append(ov);
}

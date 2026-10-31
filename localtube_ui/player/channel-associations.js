export function mountChannelAssociations({ $, api, cleanups, enc, esc, initialChannels, isAlive, loadChannels, post, toast, videoId }) {
  function drawAssociatedChannels(channels) {
    $("#associatedChannels").innerHTML = channels.map(channel =>
      `<a class="chip" href="#/channel/${enc(channel)}" title="Canal asociado">${esc(channel)}</a>`).join("");
  }
  drawAssociatedChannels(initialChannels);
  $("#bAssociate").onclick = async () => {
    const trigger = $("#bAssociate");
    trigger.disabled = true;
    try {
      const data = await api("/api/video-channels?id=" + enc(videoId));
      if (!data.ok) throw new Error(data.error || "No se pudieron cargar los canales");
      if (!isAlive()) return;
      const selected = new Set(data.associated);
      const ov = document.createElement("div");
      ov.className = "cmodal";
      ov.innerHTML = `<div class="cbox mvbox association-dialog" role="dialog" aria-modal="true" aria-labelledby="associateTitle">
        <h3 id="associateTitle">Asociar a otros canales</h3>
        <p class="association-note">El archivo permanece en ${esc(data.primary)}. Marca o desmarca los canales donde quieres que aparezca.</p>
        <input type="search" class="mvq" placeholder="Buscar canal…" aria-label="Buscar canal">
        <div class="mvlist">${data.channels.filter(channel => channel !== data.primary).map(channel =>
          `<label class="mvit association-option" data-n="${esc(channel.toLowerCase())}"><input type="checkbox" value="${esc(channel)}" ${selected.has(channel) ? "checked" : ""}><span>${esc(channel)}</span></label>`).join("")}</div>
        <p class="association-note" data-count></p><p class="association-error" role="alert"></p>
        <div class="cfoot"><button class="btn" data-close>Cancelar</button><button class="btn primary" data-save>Guardar asociaciones</button></div></div>`;
      const close = () => { ov.remove(); if (isAlive()) trigger.focus(); };
      const count = () => { $("[data-count]", ov).textContent = `${selected.size} canales asociados`; };
      ov.onchange = e => {
        if (!e.target.matches('input[type="checkbox"]')) return;
        if (e.target.checked) selected.add(e.target.value);
        else selected.delete(e.target.value);
        count();
      };
      $(".mvq", ov).oninput = e => {
        const q = e.target.value.trim().toLowerCase();
        ov.querySelectorAll(".mvit").forEach(item => { item.hidden = !item.dataset.n.includes(q); });
      };
      let saving = false;
      ov.onclick = async e => {
        if (saving) return;
        if (e.target === ov || e.target.closest("[data-close]")) { close(); return; }
        if (!e.target.closest("[data-save]")) return;
        saving = true;
        ov.querySelectorAll("button,input").forEach(input => { input.disabled = true; });
        try {
          const result = await post("/api/video-channels", { id: videoId, channels: [...selected] });
          if (!result.ok) throw new Error(result.error || "No se pudieron guardar las asociaciones");
          if (isAlive()) drawAssociatedChannels(result.associated);
          close();
          toast("Asociaciones guardadas; el archivo no se ha movido");
          try {
            await loadChannels();
          } catch (error) {
            toast("Asociaciones guardadas, pero no se pudo actualizar la lista de canales: " + error.message);
          }
        } catch (error) {
          $(".association-error", ov).textContent = error.message;
        } finally {
          saving = false;
          ov.querySelectorAll("button,input").forEach(input => { input.disabled = false; });
        }
      };
      ov.addEventListener("keydown", e => {
        e.stopPropagation();
        if (e.key === "Escape" && !saving) close();
        if (e.key === "Tab") {
          const focusable = [...ov.querySelectorAll("button:not(:disabled),input:not(:disabled)")]
            .filter(input => !input.closest("[hidden]"));
          const first = focusable[0], last = focusable[focusable.length - 1];
          if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
          else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
        }
      });
      document.body.appendChild(ov);
      cleanups.push(() => ov.remove());
      count();
      $(".mvq", ov).focus();
    } catch (error) {
      toast("⚠ " + error.message);
    } finally {
      trigger.disabled = false;
    }
  };
}

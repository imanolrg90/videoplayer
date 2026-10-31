"""Servicios de LocalTube: duplicate review."""

import hashlib
import os
import subprocess
import threading
import time


class DuplicateReviewService:
    def __init__(self, app):
        self.app = app

    def _deep_hashes(self, path, kind, stop=None):
        """Huellas de 256 bits (17x16) por fotograma. None si falla; False si se pidió parar."""
        app = self.app
        stop = stop or (lambda: app.status["review_stop"])
        command = [app.FFMPEG, "-v", "error", "-threads", "1", "-i", path]
        command += ["-frames:v", "1", "-vf", "scale=17:16:flags=area,format=gray"] if kind == "foto" else \
                   ["-vf", "fps=1,scale=17:16:flags=area,format=gray"]
        command += ["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
        flags = app.NOFLAGS | (getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if os.name == "nt" else 0)
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
        try:
            while True:
                if stop():
                    proc.kill()
                    proc.communicate()
                    return False
                try:
                    raw, _ = proc.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        if proc.returncode != 0 or not raw or len(raw) % 272:
            return None
        hashes = []
        for offset in range(0, len(raw), 272):
            frame = raw[offset:offset + 272]
            value = 0
            for y in range(16):
                base = y * 17
                for x in range(16):
                    value = (value << 1) | int(frame[base + x + 1] > frame[base + x])
            hashes.append(value)
        return hashes

    def _deep_compare(self, kind, hashes_a, hashes_b):
        """Devuelve (coinciden, detalle)."""
        app = self.app
        if kind == "foto":
            distance = (hashes_a[0] ^ hashes_b[0]).bit_count()
            return distance <= app.DEEP_BITS, "%d de 256 bits distintos" % distance
        short, long_ = (hashes_a, hashes_b) if len(hashes_a) <= len(hashes_b) else (hashes_b, hashes_a)
        informative_short = [p for p, v in enumerate(short) if 16 <= v.bit_count() <= 240]
        informative_long = [p for p, v in enumerate(long_) if 16 <= v.bit_count() <= 240]
        informative_long_set = set(informative_long)
        if len(informative_short) < 4 or len(informative_long) < 4:
            return False, "vídeo demasiado corto o uniforme para comparar"
        required_short = max(4, int(len(informative_short) * 0.65 + 0.999))
        required_long = max(4, int(len(informative_long) * 0.65 + 0.999))
        best_short = best_long = 0
        matched = False
        for offset in range(-len(short) + 1, len(long_)):
            aligned_short, matched_long = 0, set()
            remaining = len(informative_short)
            for p in informative_short:
                remaining -= 1
                q = p + offset
                candidates = [c for c in (q, q - 1, q + 1)
                              if c in informative_long_set and c not in matched_long
                              and (short[p] ^ long_[c]).bit_count() <= app.DEEP_BITS]
                if candidates:
                    matched_long.add(min(candidates, key=lambda c: abs(c - q)))
                    aligned_short += 1
                if (aligned_short + remaining < required_short or
                        len(matched_long) + remaining < required_long):
                    break
            best_short = max(best_short, aligned_short)
            best_long = max(best_long, len(matched_long))
            if aligned_short >= required_short and len(matched_long) >= required_long:
                matched = True
                break
        detail = "%d/%d fotogramas del corto y %d/%d del largo coinciden" % (
            best_short, len(informative_short), best_long, len(informative_long))
        return matched, detail

    def _deep_pair(self, c, id_a, id_b, cache, stop, on_step=None):
        """Compara a fondo un par. Devuelve (estado, detalle, nombre_a, nombre_b); estado: match|different|skipped."""
        app = self.app
        def fetch(file_id):
            row = c.execute("SELECT path,kind,sha256 FROM duplicate_files WHERE file_id=?", (file_id,)).fetchone()
            return row if row and os.path.isfile(row["path"]) else None

        def hashes_for(file_id, row):
            if file_id not in cache:
                if len(cache) >= 16:
                    cache.clear()
                cache[file_id] = app._deep_hashes(row["path"], row["kind"], stop)
            return cache[file_id]

        row_a, row_b = fetch(id_a), fetch(id_b)
        if not row_a or not row_b:
            return "skipped", "archivo no disponible", "", ""
        name_a, name_b = os.path.basename(row_a["path"]), os.path.basename(row_b["path"])
        if row_a["sha256"] and row_a["sha256"] == row_b["sha256"]:
            return "match", "archivos id?nticos", name_a, name_b
        if "icono" in (row_a["kind"], row_b["kind"]):
            return "different", "los iconos solo se comparan por contenido exacto", name_a, name_b
        if not app.FFMPEG:
            return "skipped", "sin FFmpeg", name_a, name_b
        if row_a["kind"] != row_b["kind"]:
            return "different", "tipos distintos", name_a, name_b
        if on_step:
            on_step("Extrayendo huellas de fotogramas")
        hashes_a = hashes_for(id_a, row_a)
        hashes_b = hashes_for(id_b, row_b) if hashes_a else None
        if stop():
            raise app._Stopped()
        if not hashes_a or not hashes_b:
            return "skipped", "no se pudieron extraer huellas", name_a, name_b
        if on_step:
            on_step("Comparando")
        match, detail = app._deep_compare(row_a["kind"], hashes_a, hashes_b)
        return ("match" if match else "different"), detail, name_a, name_b

    def _save_duplicate_review(self, c, key, state):
        if state not in ("match", "different"):
            return
        with c:
            if state == "different":
                c.execute("INSERT OR REPLACE INTO duplicate_nonmatches(key,ts) VALUES(?,?)",
                          (key, time.time()))
            c.execute("DELETE FROM duplicate_dismissed WHERE key=?", (key,))

    def _review_worker(self):
        app = self.app
        c = app.db()
        cache = {}
        stop = lambda: app.status["review_stop"]
        try:
            keys = [row[0] for row in c.execute("SELECT key FROM duplicate_dismissed ORDER BY ts")]
            app.status["review_total"] = len(keys)
            if not app.FFMPEG:
                app.status["review_error"] = "Sin FFmpeg: solo se comparan archivos id?nticos."
            for key in keys:
                if stop():
                    break
                app.status["review_done"] += 1
                id_a, _, id_b = key.partition(":")
                app.status["review_current"] = key[:8] + " ? " + key.partition(":")[2][:8]
                state, detail, name_a, name_b = app._deep_pair(
                    c, id_a, id_b, cache, stop, lambda step: app.status.update(review_step=step))
                if name_a:
                    app.status["review_current"] = "%s  ?  %s" % (name_a, name_b)
                app._save_duplicate_review(c, key, state)
                if state == "skipped":
                    app.status["review_skipped"] += 1
                elif state == "match":
                    app.status["review_found"] += 1
                    app.status["review_matches"] = (app.status["review_matches"] + [
                        "%s  ?  %s ? %s" % (name_a, name_b, detail)])[-30:]
                elif state == "different":
                    app.status["review_rejected"] += 1
                    app.status["review_nonmatches"] = (app.status["review_nonmatches"] + [
                        "%s  ?  %s ? %s" % (name_a, name_b, detail)])[-30:]
        except app._Stopped:
            pass
        except Exception as exc:
            app.status["review_error"] = "Error en la revisi?n: %s" % exc
        finally:
            if app.status["review_found"] or app.status["review_rejected"]:
                app._invalidate_duplicate_groups()
            app.status.update(review_running=False, review_current="", review_step="", review_finished=time.time())

    def duplicate_review_start(self):
        app = self.app
        with app.review_lock:
            if app.status["review_running"]:
                return {"ok": False, "error": "Ya hay una revisión en curso"}
            app.status.update(review_running=True, review_stop=False, review_total=0, review_done=0, review_found=0,
                          review_rejected=0, review_skipped=0, review_current="", review_step="Preparando",
                          review_error="", review_matches=[], review_nonmatches=[])
        threading.Thread(target=app._review_worker, daemon=True).start()
        return {"ok": True}

    def duplicate_review_stop(self):
        app = self.app
        app.status["review_stop"] = True
        return {"ok": True}

    def _pack_id(self, ids):
        return hashlib.sha1(",".join(sorted(ids)).encode()).hexdigest()[:16]

    def duplicate_dismissed_packs(self):
        """Packs descartados: componentes conexos de los pares descartados."""
        app = self.app
        c = app.db()
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        latest = {}
        for key, ts in c.execute("SELECT key, ts FROM duplicate_dismissed"):
            a, _, b = key.partition(":")
            parent[find(a)] = find(b)
            latest[a] = max(latest.get(a, 0), ts or 0)
        members = {}
        for file_id in list(parent):
            members.setdefault(find(file_id), []).append(file_id)
        packs = []
        for ids in members.values():
            files = []
            for file_id in sorted(ids):
                row = c.execute("SELECT path,kind,size FROM duplicate_files WHERE file_id=?", (file_id,)).fetchone()
                if not row:
                    files.append({"id": file_id, "name": "(archivo ya no analizado)", "path": "", "kind": "",
                                  "size": 0, "vid": "", "src": "", "missing": True})
                    continue
                video = c.execute("SELECT id,duration FROM videos WHERE path=? COLLATE NOCASE",
                                  (row["path"],)).fetchone() if row["kind"] == "video" else None
                files.append({"id": file_id, "name": os.path.basename(row["path"]), "path": row["path"],
                              "kind": row["kind"], "size": row["size"], "vid": video["id"] if video else "",
                              "duration": video["duration"] if video else None,
                              "missing": not os.path.isfile(row["path"]),
                              "src": ("/duplicate-media/" + file_id) if row["kind"] in ("foto", "icono") else
                                     ("/thumb/" + video["id"] + ".jpg" if video else "")})
            packs.append({"pack": app._pack_id(ids), "files": files, "ts": max(latest.get(i, 0) for i in ids)})
        packs.sort(key=lambda p: -p["ts"])
        return packs

    def _set_reprocess(self, pack, **fields):
        app = self.app
        current = dict(app.status["reprocess"].get(pack, {}))
        current.update(fields)
        app.status["reprocess"] = dict(app.status["reprocess"], **{pack: current})

    def _remove_missing_duplicate_files(self, c, file_ids):
        file_ids = set(file_ids)
        if not file_ids:
            return
        for table in ("duplicate_dismissed", "duplicate_nonmatches"):
            keys = [row[0] for row in c.execute("SELECT key FROM " + table)
                    if any(file_id in row[0].split(":", 1) for file_id in file_ids)]
            c.executemany("DELETE FROM " + table + " WHERE key=?", [(key,) for key in keys])
        c.executemany("DELETE FROM duplicate_files WHERE file_id=?", [(file_id,) for file_id in file_ids])

    def _reprocess_worker(self, pack, ids):
        app = self.app
        c = app.db()
        cache = {}
        stop = lambda: False
        results = []
        found = 0
        rejected = 0
        removed = set()
        try:
            idset = set(ids)
            keys = [row[0] for row in c.execute("SELECT key FROM duplicate_dismissed")
                    if row[0].partition(":")[0] in idset and row[0].partition(":")[2] in idset]
            app._set_reprocess(pack, total=len(keys))
            for number, key in enumerate(keys, 1):
                id_a, _, id_b = key.partition(":")
                app._set_reprocess(pack, done=number - 1, step="Par %d de %d" % (number, len(keys)))
                rows = {row["file_id"]: row for row in c.execute(
                    "SELECT file_id,path FROM duplicate_files WHERE file_id IN (?,?)", (id_a, id_b))}
                missing = {file_id for file_id in (id_a, id_b)
                           if file_id not in rows or not os.path.isfile(rows[file_id]["path"])}
                if missing:
                    with c:
                        app._remove_missing_duplicate_files(c, missing)
                    removed.update(missing)
                    results.append({
                        "a": os.path.basename(rows[id_a]["path"]) if id_a in rows else id_a,
                        "b": os.path.basename(rows[id_b]["path"]) if id_b in rows else id_b,
                        "state": "missing",
                        "detail": "archivo inexistente; registro eliminado",
                    })
                    app._invalidate_duplicate_groups()
                    app._set_reprocess(pack, results=list(results), removed=len(removed))
                    continue
                state, detail, name_a, name_b = app._deep_pair(
                    c, id_a, id_b, cache, stop,
                    lambda step, n=number: app._set_reprocess(pack, step="Par %d de %d · %s" % (n, len(keys), step)))
                app._save_duplicate_review(c, key, state)
                if state == "match":
                    found += 1
                elif state == "different":
                    rejected += 1
                results.append({"a": name_a, "b": name_b, "state": state, "detail": detail})
                app._set_reprocess(pack, results=list(results), found=found, rejected=rejected, removed=len(removed))
        except Exception as exc:
            app._set_reprocess(pack, error="Error al reprocesar: %s" % exc)
        finally:
            if found or rejected or removed:
                app._invalidate_duplicate_groups()
            app._set_reprocess(pack, running=False, step="", done=len(results), removed=len(removed), finished=time.time())

    def duplicate_reprocess(self, ids):
        app = self.app
        ids = sorted({str(i) for i in ids if i})
        if len(ids) < 2 or len(ids) > 200:
            return {"ok": False, "error": "Pack no válido"}
        pack = app._pack_id(ids)
        with app.review_lock:
            if app.status["reprocess"].get(pack, {}).get("running"):
                return {"ok": False, "error": "Este pack ya se está reprocesando"}
            app._set_reprocess(pack, running=True, total=0, done=0, found=0, rejected=0, step="Preparando", results=[],
                           error="", finished=0)
        threading.Thread(target=app._reprocess_worker, args=(pack, ids), daemon=True).start()
        return {"ok": True, "pack": pack}

    def list_duplicate_folders(self):
        """Carpetas con archivos ya analizados, para poder repetir una carpeta entera."""
        app = self.app
        c = app.db()
        folders = {}
        for row in c.execute("SELECT path FROM duplicate_files"):
            folder = os.path.dirname(row["path"])
            if not folder:
                continue
            entry = folders.setdefault(os.path.normcase(folder), {"path": folder, "count": 0})
            entry["count"] += 1
        return {"folders": sorted(folders.values(), key=lambda f: os.path.normcase(f["path"]))}

    def duplicate_rescan_folder(self, folder):
        """Programa un análisis inmediato de toda la carpeta y sus subcarpetas."""
        app = self.app
        folder = str(folder or "").strip()
        if not folder:
            return {"ok": False, "error": "Indica una carpeta"}
        folder = os.path.abspath(os.path.normpath(folder))
        if not os.path.isdir(folder):
            return {"ok": False, "error": "La carpeta seleccionada ya no está disponible"}
        if not any(app._path_is_within(folder, root) for root in app.ROOTS):
            return {"ok": False, "error": "La carpeta no pertenece a ninguna raíz de la biblioteca"}
        c = app.db()
        ids = [row["file_id"] for row in c.execute("SELECT file_id, path FROM duplicate_files")
               if app._path_is_within(row["path"], folder)]
        if not ids:
            return {"ok": False, "error": "No hay archivos analizados en esa carpeta"}
        with app.duplicate_folder_request_lock:
            if app.status["duplicate_folder_scan"].get("running"):
                return {"ok": False, "error": "Ya se está analizando otra carpeta"}
            c.executemany("UPDATE duplicate_files SET sha256='', dhash='', vhashes='' WHERE file_id=?",
                          [(file_id,) for file_id in ids])
            c.commit()
            app._invalidate_duplicate_groups()
            app.status["duplicate_folder_scan"] = {
                "running": True,
                "queued": app.duplicate_scan_lock.locked(),
                "folder": folder,
                "scanned": 0,
                "total": 0,
                "phase": "En cola para el análisis" if app.duplicate_scan_lock.locked() else "Iniciando análisis",
                "error": "",
                "finished": 0,
            }
            try:
                threading.Thread(target=app._duplicate_folder_scan_worker, args=(folder,), daemon=True).start()
            except RuntimeError as exc:
                app.status["duplicate_folder_scan"] = dict(
                    app.status["duplicate_folder_scan"], running=False, error=str(exc), phase="Error")
                return {"ok": False, "error": "No se pudo iniciar el análisis: %s" % exc}
        return {"ok": True, "count": len(ids), "folder": folder}

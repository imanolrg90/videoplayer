"""Servicios de LocalTube: splits."""

import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
import time
from urllib.parse import quote, unquote


class SplitService:
    def __init__(self, app):
        self.app = app

    def split_dirs(self):
        app = self.app
        out = []
        for i, root in enumerate(app.ROOTS):
            try:
                for e in os.scandir(root):
                    if e.is_dir() and e.name.lower() == app.SPLIT_CH:
                        out.append((i, e.path))
            except OSError:
                pass
        return out

    def split_dirs_by_root(self, i):
        app = self.app
        for ri, base in app.split_dirs():
            if ri == i:
                return base
        return None

    def split_folders(self):
        app = self.app
        names = set()
        for _, base in app.split_dirs():
            try:
                names.update(e.name for e in os.scandir(base) if e.is_dir() and not app.is_ico_bak(e.name))
            except OSError:
                pass
        return sorted(names, key=str.lower)

    def _split_folder_dirs(self, folders):
        app = self.app
        for ri, base in app.split_dirs():
            for f in folders:
                fdir = os.path.join(base, f)
                if app.is_ico_bak(f) or os.path.dirname(os.path.abspath(fdir)) != os.path.abspath(base) or not os.path.isdir(fdir):
                    continue
                yield ri, base, f, fdir

    def split_icons(self, folders):
        app = self.app
        icons, errors = {}, []
        for ri, _, folder, fdir in app._split_folder_dirs(folders):
            try:
                with os.scandir(fdir) as entries:
                    photo_dirs = [e.path for e in entries if e.name.lower() in ("photos", "fotos") and e.is_dir()]
            except OSError as exc:
                errors.append("%s: %s" % (fdir, exc))
                continue
            urls = []
            for photo_dir in photo_dirs:
                try:
                    with os.scandir(photo_dir) as entries:
                        for e in entries:
                            if e.name.lower().endswith(".ico") and e.is_file():
                                rel = os.path.relpath(e.path, app.ROOTS[ri]).replace("\\", "/")
                                urls.append("/icon-file/%d/%s" % (ri, quote(rel)))
                except OSError as exc:
                    errors.append("%s: %s" % (photo_dir, exc))
            if urls:
                # Coincide con el prefijo /smedia/<raíz>/<carpeta> del elemento.
                icons["/smedia/%d/%s" % (ri, quote(folder, safe=""))] = sorted(urls, key=str.lower)
        return icons, errors

    def toggle_hype_name(self, fname):
        app = self.app
        m = app.HYPE_RE.match(fname)
        if m:
            return (m.group(1) or "") + fname[m.end():]
        if fname.upper().startswith("TOP "):
            return fname[:4] + "HYPE " + fname[4:]
        return "HYPE " + fname

    def _split_forget(self, path):
        app = self.app
        with app._split_cache_lock:
            app._split_dir_cache.pop(os.path.normcase(os.path.abspath(os.path.dirname(path))), None)

    def _split_scan(self, top_dir):
        """Lista fotos/vídeos bajo top_dir reutilizando el listado de cada carpeta mientras su mtime no cambie."""
        app = self.app
        out, stack, now = [], [top_dir], time.time()
        while stack:
            d = stack.pop()
            key = os.path.normcase(os.path.abspath(d))
            try:
                mt = os.stat(d).st_mtime_ns
            except OSError:
                continue
            with app._split_cache_lock:
                hit = app._split_dir_cache.get(key)
            # Si el listado se tomó justo después de modificarse la carpeta, el reloj grueso del sistema
            # podría no reflejar cambios posteriores en el mtime: en ese caso no se reutiliza
            if not hit or hit[0] != mt or now - hit[3] > app.SPLIT_CACHE_TTL or hit[3] - mt / 1e9 < 2:
                files, subs = [], []
                try:
                    with os.scandir(d) as entries:
                        for e in entries:
                            try:
                                if e.is_dir():
                                    if not app.is_ico_bak(e.name):
                                        subs.append(e.name)
                                    continue
                                ext = os.path.splitext(e.name)[1].lower()
                                kind = "v" if ext in app.VIDEO_EXT else "i" if ext in app.IMG_EXT else None
                                if kind:
                                    st = e.stat()
                                    files.append((e.name, kind, st.st_size, st.st_mtime))
                            except OSError:
                                pass
                except OSError:
                    continue
                hit = (mt, files, subs, now)
                with app._split_cache_lock:
                    app._split_dir_cache[key] = hit
            out.extend((d,) + f for f in hit[1])
            stack.extend(os.path.join(d, s) for s in hit[2])
        return out

    def _split_durations(self, paths):
        """Duraciones de vídeos no indexados: caché en media_dur y ffprobe en paralelo solo para los nuevos."""
        app = self.app
        c = app.db()
        known = {r[0]: (r[1], r[2], r[3]) for r in c.execute("SELECT path,size,mtime,duration FROM media_dur")}
        out, todo = {}, []
        for full, size, mtime in paths:
            k = full.lower()
            hit = known.get(k)
            if hit and hit[0] == size and abs((hit[1] or 0) - mtime) < 1:
                out[k] = hit[2]
            else:
                todo.append((full, size, mtime))
        if todo:
            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(lambda p: app.probe(p[0]), todo))
            rows = []
            for (full, size, mtime), res in zip(todo, results):
                if res is None:
                    continue
                out[full.lower()] = res[0]
                rows.append((full.lower(), size, mtime, res[0]))
            if rows:
                c.executemany("INSERT OR REPLACE INTO media_dur(path,size,mtime,duration) VALUES(?,?,?,?)", rows)
                c.commit()
        return out

    def split_media(self, folders, top=False, unrev=False, durations=False, hd=False, compatible=False):
        app = self.app
        items = []
        sv = {r[0]: r[1] for r in app.db().execute("SELECT path, views FROM smviews")}
        sl = {r[0]: r[1] for r in app.db().execute("SELECT path, ts FROM smlikes")}
        video_info = {}
        resolution = app.resolution_sql(hd)
        if durations or resolution:
            query = "SELECT v.path,v.duration FROM videos v" + (" WHERE " + resolution if resolution else "")
            video_info = {os.path.abspath(r["path"]).lower(): r for r in app.db().execute(query)}
        pending = []
        for ri, base, _, fdir in app._split_folder_dirs(folders):
            for dp, fn, kind, size, mtime in app._split_scan(fdir):
                if unrev and "rwd" in fn.lower():
                    continue
                if top and not re.search(r"(?<![^\W_])top(?![^\W_])", os.path.splitext(fn)[0], re.I):
                    continue
                full = os.path.abspath(os.path.join(dp, fn))
                info = video_info.get(full.lower())
                if resolution and (kind != "v" or not info):
                    continue
                if compatible in ("1", True) and kind == "v" and \
                        os.path.splitext(fn)[1].lower() not in app.VIDEO_EXT - app.ALWAYS_TRANSCODE:
                    continue
                rel = os.path.relpath(full, base).replace("\\", "/")
                item = {"k": kind, "u": "/smedia/%d/%s" % (ri, quote(rel)), "n": sv.get(full.lower(), 0)}
                if full.lower() in sl:
                    item["like"] = sl[full.lower()]
                if durations and kind == "v":
                    duration = info["duration"] if info else None
                    if duration and duration > 0:
                        item["duration"] = duration
                    else:
                        item["duration"] = None
                        pending.append((item, full, size, mtime))
                items.append(item)
        if pending:
            found = app._split_durations([(full, size, mtime) for _, full, size, mtime in pending])
            for item, full, _, _ in pending:
                d = found.get(full.lower())
                item["duration"] = d if d and d > 0 else None
        return items

    def split_resolve(self, u):
        app = self.app
        ri, rel = u[len("/smedia/"):].split("/", 1)
        base = os.path.abspath(app.split_dirs_by_root(int(ri)))
        full = os.path.abspath(os.path.join(base, unquote(rel)))
        if os.path.commonpath([base, full]) != base or not os.path.isfile(full):
            raise ValueError("archivo no encontrado")
        return ri, base, full

    def split_file(self, body):
        app = self.app
        action = body.get("action")
        try:
            ri, base, full = app.split_resolve(body.get("u", ""))
        except (ValueError, IndexError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}
        c = app.db()
        row = c.execute("SELECT id FROM videos WHERE path=? COLLATE NOCASE", (full,)).fetchone()
        if action == "view":
            k = full.lower()
            c.execute("INSERT INTO smviews(path,views) VALUES(?,1) ON CONFLICT(path) DO UPDATE SET views=views+1", (k,))
            c.commit()
            return {"ok": True, "views": c.execute("SELECT views FROM smviews WHERE path=?", (k,)).fetchone()[0]}
        if action == "like":
            k = full.lower()
            if c.execute("DELETE FROM smlikes WHERE path=?", (k,)).rowcount:
                c.commit()
                return {"ok": True, "like": None}
            ts = time.time()
            c.execute("INSERT INTO smlikes(path,ts) VALUES(?,?)", (k, ts))
            c.commit()
            return {"ok": True, "like": ts}
        if action == "delete":
            if row:
                survivor = app._find_exact_duplicate_survivor(full)
                transfer_to = survivor["video_id"] if survivor else ""
                res = app.handle_post("/api/delete", {"id": row["id"], "transfer_to": transfer_to})
                if res.get("ok"):
                    res["transferred"] = bool(transfer_to)
            else:
                survivor = app._find_exact_duplicate_survivor(full)
                transfer_path = ""
                if survivor:
                    transferred = app._transfer_split_filename_marks(
                        full, survivor["path"], survivor["video_id"])
                    if not transferred["ok"]:
                        return transferred
                    transfer_path = transferred["path"]
                try:
                    app.to_recycle_bin(full)
                except OSError as exc:
                    return {"ok": False, "error": str(exc)}
                if transfer_path:
                    app._merge_split_path_metadata(c, full, transfer_path)
                    c.commit()
                res = {"ok": True, "deleted": True, "transferred": bool(transfer_path)}
            if res.get("ok"):
                c.execute("DELETE FROM smviews WHERE path=?", (full.lower(),))
                c.execute("DELETE FROM smlikes WHERE path=?", (full.lower(),))
                c.commit()
                app._split_forget(full)
            return res
        if action not in ("rwd", "top", "hype"):
            return {"ok": False, "error": "accion desconocida"}
        folder, fname = os.path.split(full)
        if row:
            res = app.handle_post({"rwd": "/api/reviewed", "top": "/api/top", "hype": "/api/hypename"}[action], {"id": row["id"]})
            if not res.get("ok"):
                return res
            nr = c.execute("SELECT path FROM videos WHERE id=?", (res["new_id"],)).fetchone()
            newp = nr["path"] if nr else full
        else:
            if action == "rwd":
                if "rwd" in fname.lower():
                    return {"ok": True, "changed": False, "u": body["u"]}
                stem, ext = os.path.splitext(fname)
                nn = stem + "_rwd" + ext
            elif action == "hype":
                nn = app.toggle_hype_name(fname)
            else:
                nn = fname[4:] if fname.upper().startswith("TOP ") else "TOP " + fname
            newp = os.path.join(folder, nn)
            if os.path.exists(newp):
                return {"ok": False, "error": "Ya existe un archivo con ese nombre"}
            try:
                os.rename(full, newp)
            except OSError as exc:
                return {"ok": False, "error": str(exc)}
        c.execute("DELETE FROM smviews WHERE path=? AND ?<>path", (os.path.abspath(newp).lower(), full.lower()))
        c.execute("UPDATE smviews SET path=? WHERE path=?", (os.path.abspath(newp).lower(), full.lower()))
        c.execute("DELETE FROM smlikes WHERE path=? AND ?<>path", (os.path.abspath(newp).lower(), full.lower()))
        c.execute("UPDATE smlikes SET path=? WHERE path=?", (os.path.abspath(newp).lower(), full.lower()))
        c.commit()
        app._split_forget(full)
        app._split_forget(newp)
        rel = os.path.relpath(os.path.abspath(newp), base).replace("\\", "/")
        return {"ok": True, "changed": True, "u": "/smedia/%s/%s" % (ri, quote(rel)),
                "top": os.path.basename(newp).upper().startswith("TOP "),
                "hype": bool(app.HYPE_RE.match(os.path.basename(newp)))}

    def move_dests(self):
        app = self.app
        out = []
        history = {
            (row["ri"], row["rel"]): row["moved_at"]
            for row in app.db().execute("SELECT ri, rel, moved_at FROM move_history")
        }
        for ri, root in enumerate(app.ROOTS):
            if not os.path.isdir(root):
                continue
            try:
                subs = sorted((e.name for e in os.scandir(root)
                               if e.is_dir(follow_symlinks=False) and not app.is_ico_bak(e.name)), key=str.lower)
            except OSError:
                continue
            for s in subs:
                out.append({"ri": ri, "rel": s})
        return sorted(out, key=lambda dest: (
            -history.get((dest["ri"], dest["rel"]), 0),
            dest["rel"].lower(),
            dest["ri"],
        ))

    def split_config(self):
        app = self.app
        r = app.db().execute("SELECT v FROM kv WHERE k='splits'").fetchone()
        try:
            return json.loads(r[0]) if r else None
        except ValueError:
            return None

    def capture_ico(self, vid, t, box=None):
        app = self.app
        if not app.FFMPEG:
            return {"ok": False, "error": "ffmpeg no encontrado"}
        row = app.db().execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()
        if not row or not os.path.isfile(row["path"]):
            return {"ok": False, "error": "vídeo no encontrado"}
        try:
            t = max(0.0, float(t))
        except (TypeError, ValueError):
            return {"ok": False, "error": "tiempo no válido"}
        crop = ""
        if box:
            try:
                x, y, w, h = (min(1.0, max(0.0, float(box[i]))) for i in range(4))
            except (TypeError, ValueError, IndexError):
                return {"ok": False, "error": "selección no válida"}
            w, h = min(w, 1 - x), min(h, 1 - y)
            if w < 0.01 or h < 0.01:
                return {"ok": False, "error": "selección demasiado pequeña"}
            crop = "crop=floor(iw*%.5f/2)*2:floor(ih*%.5f/2)*2:iw*%.5f:ih*%.5f," % (w, h, x, y)
        stem = os.path.splitext(row["path"])[0]
        n = 1
        while os.path.exists("%s_captura%d.ico" % (stem, n)):
            n += 1
        dest = "%s_captura%d.ico" % (stem, n)
        cmd = [app.FFMPEG, "-v", "error", "-y", "-ss", "%.3f" % t, "-i", row["path"], "-frames:v", "1", "-an",
               "-vf", crop + "scale=256:256:force_original_aspect_ratio=decrease,format=bgra,pad=256:256:(ow-iw)/2:(oh-ih)/2:color=0x00000000", dest]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=60, creationflags=app.NOFLAGS)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "error": str(exc)}
        if r.returncode != 0 or not os.path.isfile(dest) or os.path.getsize(dest) == 0:
            return {"ok": False, "error": "ffmpeg no pudo crear el .ico"}
        app._ico_cache.clear()
        return {"ok": True, "path": dest, "name": os.path.basename(dest)}

"""Servicios de LocalTube: icons."""

import json
import os
import random
import subprocess
import sys
import threading
import time
import zlib


class IconService:
    def __init__(self, app):
        self.app = app

    def channel_icos(self, name):
        """Archivos .ico de la carpeta del canal y de su «ico bak» (cache de 60 s)."""
        app = self.app
        key = name.lower()
        if app.is_ico_bak(key):
            return []
        hit = app._ico_cache.get(key)
        if hit and time.time() - hit[0] < 60:
            return hit[1]
        icos = []
        for root in app.ROOTS:
            try:
                for e in os.scandir(root):
                    if e.is_dir(follow_symlinks=False) and e.name.lower() == key:
                        for dp, dns, fns in os.walk(e.path):
                            icos += [os.path.join(dp, f) for f in fns if f.lower().endswith(".ico")]
            except OSError:
                continue
        icos.sort()
        app._ico_cache[key] = (time.time(), icos)
        return icos

    def list_icons(self):
        """Todos los .ico de las raíces (incluidas las carpetas «ico bak»), por carpeta de canal."""
        app = self.app
        items = []
        for ri, root in enumerate(app.ROOTS):
            if not os.path.isdir(root):
                continue
            base = os.path.abspath(root)
            for dp, dns, fns in os.walk(base):
                for f in fns:
                    if not f.lower().endswith(".ico"):
                        continue
                    rel = os.path.relpath(os.path.join(dp, f), base)
                    parts = rel.split(os.sep)
                    folder = parts[0] if len(parts) > 1 and not app.is_ico_bak(parts[0]) else app.NO_CHANNEL
                    try:
                        mtime = os.path.getmtime(os.path.join(dp, f))
                    except OSError:
                        continue
                    items.append({"ri": ri, "rel": rel.replace(os.sep, "/"), "name": f, "folder": folder,
                                  "bak": any(app.is_ico_bak(p) for p in parts[:-1]), "mtime": mtime})
        items.sort(key=lambda it: (it["folder"] == app.NO_CHANNEL, it["folder"].lower(), it["name"].lower(), it["rel"].lower()))
        return items

    def icon_path(self, ri, rel):
        app = self.app
        try:
            base = os.path.abspath(app.ROOTS[int(ri)])
        except (ValueError, TypeError, IndexError):
            raise ValueError("raíz no válida")
        parts = [p for p in str(rel or "").replace("\\", "/").split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            raise ValueError("ruta no válida")
        full = os.path.abspath(os.path.join(base, *parts))
        if os.path.commonpath([base, full]) != base or not full.lower().endswith(".ico") or not os.path.isfile(full):
            raise ValueError("icono no encontrado")
        return full

    def _icon_keep_rank(self, path):
        """Orden de preferencia para conservar: fuera de «ico bak», menos anidado, más antiguo."""
        app = self.app
        parts = os.path.normpath(path).split(os.sep)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0
        return (any(app.is_ico_bak(p) for p in parts[:-1]), len(parts), mtime, path.lower())

    def delete_repeated_icons(self):
        """Dentro de cada subcarpeta de canal (incluida su «ico bak»), deja una sola copia de cada .ico idéntico."""
        app = self.app
        groups = {}
        for it in app.list_icons():
            full = os.path.join(os.path.abspath(app.ROOTS[it["ri"]]), *it["rel"].split("/"))
            try:
                size = os.path.getsize(full)
            except OSError:
                continue
            groups.setdefault((it["ri"], it["folder"].lower(), size), []).append(full)
        deleted, errors, removed = 0, [], []
        for paths in groups.values():
            if len(paths) < 2:
                continue
            by_sha = {}
            for p in paths:
                try:
                    by_sha.setdefault(app._sha256_file(p, wait=False), []).append(p)
                except OSError:
                    continue
            for same in by_sha.values():
                if len(same) < 2:
                    continue
                same.sort(key=app._icon_keep_rank)
                for p in same[1:]:
                    try:
                        app.to_recycle_bin(p)
                        deleted += 1
                        removed.append(p)
                    except OSError as exc:
                        errors.append("%s: %s" % (p, exc))
        if deleted:
            app._ico_cache.clear()
        return {"ok": not errors, "deleted": deleted, "error": "; ".join(errors[:3]), "removed": removed}

    def _icon_face_image(self, path):
        from PIL import Image
        import numpy as np
        im = Image.open(path)
        if hasattr(im, "ico"):
            im = im.ico.getimage(max(im.ico.sizes()))
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return np.array(bg)[:, :, ::-1].copy()

    def _icon_face_worker(self, list_path):
        """Subproceso: imprime una línea JSON por icono con keep/score/reason/embs (huellas de las caras de mujer)."""
        app = self.app
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import warnings
        warnings.filterwarnings("ignore")
        from deepface import DeepFace
        with open(list_path, encoding="utf-8") as src:
            paths = json.load(src)

        def faces_of(img, backend):
            try:
                found = DeepFace.represent(img, model_name=app.ICON_FACE_MODEL, detector_backend=backend,
                                           enforce_detection=True)
            except ValueError:
                return []
            out = []
            h, w = img.shape[:2]
            for f in found:
                a = f["facial_area"]
                if f.get("face_confidence", 0) < app.ICON_FACE_MIN_CONF or min(a["w"], a["h"]) < app.ICON_FACE_MIN_PX:
                    continue
                mx, my = int(a["w"] * 0.2), int(a["h"] * 0.2)
                crop = img[max(0, a["y"] - my):min(h, a["y"] + a["h"] + my),
                           max(0, a["x"] - mx):min(w, a["x"] + a["w"] + mx)]
                g = DeepFace.analyze(crop, actions=["gender"], detector_backend="skip",
                                     enforce_detection=False, silent=True)
                out.append((float(g[0]["gender"].get("Woman", 0)), [round(float(x), 5) for x in f["embedding"]]))
            return out

        for path in paths:
            out = {"path": path}
            try:
                img = app._icon_face_image(path)
                faces = faces_of(img, "opencv")
                if not any(s >= app.ICON_FACE_MIN_WOMAN for s, _ in faces):
                    faces = faces_of(img, "retinaface") or faces
                score = max((s for s, _ in faces), default=None)
                out["score"] = score
                out["keep"] = score is not None and score >= app.ICON_FACE_MIN_WOMAN
                out["embs"] = [e for s, e in faces if s >= app.ICON_FACE_MIN_WOMAN]
                out["reason"] = ("sin cara detectada" if score is None else
                                 "cara de mujer %d%%" % round(score) if out["keep"] else
                                 "no parece mujer (%d%% mujer)" % round(score))
            except Exception as exc:
                out["error"] = str(exc)[:200]
            print(json.dumps(out), flush=True)

    def _icon_full(self, it):
        app = self.app
        return os.path.join(os.path.abspath(app.ROOTS[it["ri"]]), *it["rel"].split("/"))

    def _icon_rel(self, path):
        app = self.app
        full = os.path.abspath(path)
        for root in app.ROOTS:
            base = os.path.abspath(root)
            try:
                if os.path.commonpath([base, full]) == base:
                    return os.path.relpath(full, base).replace(os.sep, "/")
            except ValueError:
                continue
        return path

    def _icon_removed(self, rel, reason, counter):
        app = self.app
        app.icon_face["deleted"] += 1
        app.icon_face[counter] += 1
        app.icon_face["removed"].append({"rel": rel, "reason": reason})

    def _icon_face_medians(self):
        """Por subcarpeta: distancia mediana de cada icono con cara al resto y si la carpeta es de una sola persona."""
        app = self.app
        import numpy as np
        stored = {}
        for r in app.db().execute("SELECT path, emb FROM icon_faces WHERE emb IS NOT NULL AND emb<>''"):
            try:
                embs = [np.asarray(e, dtype=float) for e in json.loads(r["emb"])]
            except ValueError:
                continue
            embs = [e / np.linalg.norm(e) for e in embs if np.linalg.norm(e) > 0]
            if embs:
                stored[r["path"]] = np.vstack(embs)
        groups = {}
        for it in app.list_icons():
            if it["folder"] == app.NO_CHANNEL:
                continue
            full = app._icon_full(it)
            embs = stored.get(os.path.normcase(full))
            if embs is not None:
                groups.setdefault((it["ri"], it["folder"].lower()), []).append((full, it["rel"], embs))
        out = []
        for members in groups.values():
            n = len(members)
            if n < 2:
                continue
            dist = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    dist[i, j] = dist[j, i] = 1 - float((members[i][2] @ members[j][2].T).max())
            med = [float(np.median(np.delete(dist[i], i))) for i in range(n)]
            single = n >= app.ICON_FACE_MIN_GROUP and float(np.median(med)) <= app.ICON_FACE_MIXED_DIST
            out.append(([(members[i][0], members[i][1], med[i]) for i in range(n)], single))
        return out

    def _icon_other_faces(self):
        """Iconos cuya cara no coincide con la persona predominante de su subcarpeta."""
        app = self.app
        return [m for members, single in app._icon_face_medians() if single
                for m in members if m[2] > app.ICON_FACE_OTHER_DIST]

    def _icon_bak_excess(self):
        """Iconos sobrantes de cada «ico bak» con más de ICO_BAK_MAX; se quedan los más parecidos a su persona."""
        app = self.app
        med = {os.path.normcase(full): d for members, _ in app._icon_face_medians() for full, _, d in members}
        baks = {}
        for it in app.list_icons():
            if it["bak"]:
                full = app._icon_full(it)
                baks.setdefault(os.path.normcase(os.path.dirname(full)), []).append((full, it["rel"], it["mtime"]))
        out = []
        for icons in baks.values():
            if len(icons) <= app.ICO_BAK_MAX:
                continue
            icons.sort(key=lambda x: (med.get(os.path.normcase(x[0]), 9.0), -x[2]))
            out += icons[app.ICO_BAK_MAX:]
        return out

    def _icon_smart_job(self):
        app = self.app
        c = app.db()
        list_path = str(app.DATA_DIR / "icon_faces.tmp")
        proc = None
        try:
            app.icon_face["phase"] = "Borrando iconos repetidos"
            res = app.delete_repeated_icons()
            for p in res["removed"]:
                app._icon_removed(app._icon_rel(p), "repetido", "dupes")
            if res.get("error"):
                app.icon_face["error"] = res["error"]
            if app.icon_face["stop"]:
                return

            app.icon_face["phase"] = "Buscando caras de mujer"
            checked = {r["path"]: (r["size"], r["mtime"])
                       for r in c.execute("SELECT path,size,mtime FROM icon_faces WHERE emb IS NOT NULL")}
            todo, meta = [], {}
            for it in app.list_icons():
                full = app._icon_full(it)
                try:
                    size = os.path.getsize(full)
                except OSError:
                    continue
                if checked.get(os.path.normcase(full)) == (size, it["mtime"]):
                    app.icon_face["cached"] += 1
                    continue
                todo.append(full)
                meta[full] = (it["rel"], size, it["mtime"])
            app.icon_face["total"] = len(todo)
            if todo:
                with open(list_path, "w", encoding="utf-8") as dst:
                    json.dump(todo, dst)
                flags = (getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | app.NOFLAGS) if os.name == "nt" else 0
                env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", PYTHONIOENCODING="utf-8")
                app.icon_face["current"] = "Cargando el modelo de caras…"
                proc = subprocess.Popen([sys.executable, os.path.abspath(app.__file__), "--icon-face-worker", list_path],
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags,
                                        env=env, encoding="utf-8", errors="replace")
                for line in proc.stdout:
                    if app.icon_face["stop"]:
                        break
                    try:
                        res = json.loads(line)
                    except ValueError:
                        continue
                    path = res.get("path", "")
                    rel, size, mtime = meta.get(path, (path, 0, 0))
                    app.icon_face["done"] += 1
                    app.icon_face["current"] = rel
                    if res.get("error") or not os.path.isfile(path):
                        app.icon_face["skipped"] += 1
                        if res.get("error"):
                            app.icon_face["error"] = "%s: %s" % (rel, res["error"])
                        continue
                    if res.get("keep"):
                        app.icon_face["kept"] += 1
                        c.execute("INSERT OR REPLACE INTO icon_faces(path,size,mtime,score,ts,emb) VALUES(?,?,?,?,?,?)",
                                  (os.path.normcase(path), size, mtime, res.get("score"), time.time(),
                                   json.dumps(res.get("embs") or [])))
                        c.commit()
                        continue
                    try:
                        app.to_recycle_bin(path)
                    except OSError as exc:
                        app.icon_face["error"] = "%s: %s" % (rel, exc)
                        app.icon_face["skipped"] += 1
                        continue
                    app._ico_cache.clear()
                    app._icon_removed(rel, res.get("reason", ""), "nofaces")
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                if proc.returncode not in (0, None) and not app.icon_face["stop"] and app.icon_face["done"] < app.icon_face["total"]:
                    app.icon_face["error"] = app.icon_face["error"] or "El análisis de caras terminó con error (¿falta deepface?)"
                    return
            if app.icon_face["stop"]:
                return

            app.icon_face["phase"] = "Comparando caras dentro de cada carpeta"
            app.icon_face["current"] = ""
            for full, rel, dist in app._icon_other_faces():
                if app.icon_face["stop"]:
                    return
                try:
                    app.to_recycle_bin(full)
                except OSError as exc:
                    app.icon_face["error"] = "%s: %s" % (rel, exc)
                    continue
                c.execute("DELETE FROM icon_faces WHERE path=?", (os.path.normcase(full),))
                c.commit()
                app._icon_removed(rel, "otra persona (distancia %.2f)" % dist, "others")

            app.icon_face["phase"] = "Dejando como mucho %d iconos por ico bak" % app.ICO_BAK_MAX
            for full, rel, _ in app._icon_bak_excess():
                if app.icon_face["stop"]:
                    return
                try:
                    app.to_recycle_bin(full)
                except OSError as exc:
                    app.icon_face["error"] = "%s: %s" % (rel, exc)
                    continue
                c.execute("DELETE FROM icon_faces WHERE path=?", (os.path.normcase(full),))
                c.commit()
                app._icon_removed(rel, "sobra en ico bak (máx. %d)" % app.ICO_BAK_MAX, "excess")
        except Exception as exc:
            app.icon_face["error"] = str(exc)
        finally:
            if proc and proc.poll() is None:
                proc.kill()
                proc.wait()
            try:
                os.remove(list_path)
            except OSError:
                pass
            app._ico_cache.clear()
            app.icon_face["current"] = ""
            app.icon_face["phase"] = "Detenido" if app.icon_face["stop"] else "Terminado"
            app.icon_face["running"] = False
            app.icon_face["finished"] = time.time()

    def icon_smart_start(self):
        app = self.app
        with app.icon_face_lock:
            if app.icon_face["running"]:
                return {"ok": False, "error": "El borrado inteligente ya está en marcha"}
            app.icon_face.update(running=True, stop=False, phase="Preparando", total=0, done=0, deleted=0, kept=0,
                             skipped=0, cached=0, dupes=0, nofaces=0, others=0, excess=0, current="", error="",
                             finished=0, removed=[])
        threading.Thread(target=app._icon_smart_job, daemon=True).start()
        return {"ok": True}

    def delete_icon(self, body):
        app = self.app
        try:
            full = app.icon_path(body.get("ri"), body.get("rel"))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        try:
            app.to_recycle_bin(full)
        except OSError as exc:
            return {"ok": False, "error": str(exc)}
        app._ico_cache.clear()
        return {"ok": True}

    def pick_channel_ico(self, name, seed):
        app = self.app
        icos = app.channel_icos(name)
        if not icos:
            return None
        return icos[zlib.crc32((name.lower() + str(seed)).encode()) % len(icos)]

    def make_avatar(self, name):
        app = self.app
        key = "%08x" % (zlib.crc32(name.lower().encode()) & 0xFFFFFFFF)
        out = app.AVATAR_DIR / (key + ".jpg")
        if out.exists() and out.stat().st_size > 0:
            return out
        with app.avatar_cache_lock:
            if app.avatar_misses.get(key, 0) > time.time():
                return None
        if not app.FFMPEG:
            with app.avatar_cache_lock:
                app.avatar_misses[key] = time.time() + 300
            return None
        imgs = []
        for root in app.ROOTS:
            try:
                for e in os.scandir(root):
                    if e.is_dir(follow_symlinks=False) and e.name.lower() == name.lower():
                        for dp, dns, fns in os.walk(e.path):
                            dns[:] = [d for d in dns if not app.is_ico_bak(d)]
                            imgs += [os.path.join(dp, f) for f in fns if os.path.splitext(f)[1].lower() in app.IMG_EXT]
                            if len(imgs) > 3000:
                                break
            except OSError:
                continue
        if not imgs:
            with app.avatar_cache_lock:
                app.avatar_misses[key] = time.time() + 300
            return None
        random.shuffle(imgs)
        app.AVATAR_DIR.mkdir(parents=True, exist_ok=True)
        with app.thumb_sem:
            for img in imgs[:6]:
                try:
                    subprocess.run([app.FFMPEG, "-v", "error", "-y", "-i", img, "-frames:v", "1", "-vf",
                                    "scale=192:192:force_original_aspect_ratio=increase,crop=192:192", "-q:v", "4", str(out)],
                                   capture_output=True, timeout=30, creationflags=app.NOFLAGS)
                except Exception:
                    continue
                if out.exists() and out.stat().st_size > 0:
                    with app.avatar_cache_lock:
                        app.avatar_misses.pop(key, None)
                    return out
        with app.avatar_cache_lock:
            app.avatar_misses[key] = time.time() + 60
        return None

    def make_thumb(self, row):
        app = self.app
        out = app.THUMB_DIR / (row["id"] + ".jpg")
        if out.exists() and out.stat().st_size > 0:
            return out
        if not app.FFMPEG or not os.path.exists(row["path"]):
            return None
        dur = row["duration"] or 0
        seeks = [max(1.0, dur * 0.25) if dur > 4 else 1.0, 0.0]
        with app.thumb_sem:
            for ss in seeks:
                try:
                    subprocess.run(
                        [app.FFMPEG, "-v", "error", "-y", "-ss", "%.2f" % ss, "-i", row["path"], "-frames:v", "1",
                         "-vf", "scale=480:-2", "-q:v", "5", str(out)],
                        capture_output=True, timeout=40, creationflags=app.NOFLAGS)
                except Exception:
                    continue
                if out.exists() and out.stat().st_size > 0:
                    return out
        return None

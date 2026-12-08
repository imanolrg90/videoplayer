"""Servicios de LocalTube: library."""

import json
import os
import re
import sqlite3
import subprocess
import time
import zlib
from pathlib import Path


class LibraryService:
    def __init__(self, app):
        self.app = app

    def vid_id(self, path):
        return "%08x%08x" % (zlib.crc32(path.lower().encode("utf-8", "replace")),
                             zlib.adler32(path.lower().encode("utf-8", "replace")))

    def move_target_path(self, dest_dir, src):
        name = os.path.basename(src)
        target = os.path.join(dest_dir, name)
        if not os.path.exists(target):
            return target

        stem, ext = os.path.splitext(name)
        marker = re.search(r"(?i)(?<![a-z0-9])rwd(?![a-z0-9])", stem)
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        for suffix in range(1, 10000):
            tag = stamp if suffix == 1 else "%s_%d" % (stamp, suffix)
            if marker:
                renamed = stem[:marker.start()] + tag + " " + stem[marker.start():] + ext
            else:
                renamed = stem + " " + tag + ext
            target = os.path.join(dest_dir, renamed)
            if not os.path.exists(target):
                return target
        raise FileExistsError("No se pudo generar un nombre único en el destino")

    def clean_title(self, stem):
        t = re.sub(r"\s*https?\S*$", "", stem)
        t = re.sub(r"[_]+", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t or stem

    def _walk(self, path, channel, out, failed=None):
        app = self.app
        try:
            with os.scandir(path) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if not app.is_ico_bak(e.name):
                                app._walk(e.path, channel, out, failed)
                        elif os.path.splitext(e.name)[1].lower() in app.VIDEO_EXT:
                            st = e.stat()
                            out.append((e.path, channel, st.st_size, st.st_mtime))
                    except OSError:
                        continue
        except OSError:
            if failed is not None:
                failed.append(os.path.normcase(os.path.normpath(path)))

    def resolve_vid(self, vid):
        """Sigue los ids de vídeos movidos/renombrados fuera de la app mientras estaba abierta."""
        app = self.app
        seen = set()
        while vid in app.moved_ids and vid not in seen:
            seen.add(vid)
            vid = app.moved_ids[vid]
        return vid

    def _transfer_moved_video(self, c, old_id, new_id):
        app = self.app
        c.execute(
            "UPDATE videos SET duration=COALESCE(duration,(SELECT duration FROM videos WHERE id=?)) WHERE id=?",
            (old_id, new_id))
        c.execute(
            "UPDATE videos SET width=COALESCE(width,(SELECT width FROM videos WHERE id=?)), "
            "height=COALESCE(height,(SELECT height FROM videos WHERE id=?)) "
            "WHERE id=? AND size IS (SELECT size FROM videos WHERE id=?) "
            "AND mtime IS (SELECT mtime FROM videos WHERE id=?)",
            (old_id, old_id, new_id, old_id, old_id))
        app._merge_video_history(c, old_id, new_id)
        for sql in ("DELETE FROM state WHERE video_id=?", "DELETE FROM video_channels WHERE video_id=?"):
            c.execute(sql, (old_id,))
        try:
            if not (app.THUMB_DIR / (new_id + ".jpg")).exists():
                os.replace(app.THUMB_DIR / (old_id + ".jpg"), app.THUMB_DIR / (new_id + ".jpg"))
        except OSError:
            pass
        app.moved_ids[old_id] = new_id

    def _match_moved(self, stale_rows, new_rows):
        """Empareja vídeos desaparecidos con vídeos nuevos (mismo tamaño y fecha, o mismo nombre y tamaño)."""
        pairs, used_old, used_new = [], set(), set()
        keys = (
            lambda r: (r["size"], round(r["mtime"] or 0, 1)),
            lambda r: (os.path.basename(r["path"]).lower(), r["size"]),
        )
        for key in keys:
            olds, news = {}, {}
            for r in stale_rows:
                if r["id"] not in used_old and r["size"]:
                    olds.setdefault(key(r), []).append(r["id"])
            for r in new_rows:
                if r["id"] not in used_new and r["size"]:
                    news.setdefault(key(r), []).append(r["id"])
            for k, old in olds.items():
                new = news.get(k, [])
                if len(old) == 1 and len(new) == 1:
                    pairs.append((old[0], new[0]))
                    used_old.add(old[0])
                    used_new.add(new[0])
        return pairs

    def scan(self):
        """Sincroniza la base de datos con las carpetas. Devuelve True si hubo cambios."""
        app = self.app
        if not app.scan_lock.acquire(blocking=False):
            return False
        app.status["scanning"] = True
        changed = False
        try:
            found, names, available, failed = [], {}, [], []
            for root in app.ROOTS:
                if not os.path.isdir(root):
                    continue
                try:
                    entries = list(os.scandir(root))
                except OSError:
                    continue
                available.append(os.path.normcase(os.path.normpath(root)))
                for e in entries:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if app.is_ico_bak(e.name):
                                continue
                            name = names.setdefault(e.name.lower(), e.name)
                            app._walk(e.path, name, found, failed)
                        elif os.path.splitext(e.name)[1].lower() in app.VIDEO_EXT:
                            st = e.stat()
                            found.append((e.path, app.NO_CHANNEL, st.st_size, st.st_mtime))
                    except OSError:
                        continue
            c = app.db()
            existing = {r["id"]: r for r in c.execute("SELECT id, path, channel, size, mtime FROM videos")}
            seen = set()
            rows, added = [], []
            for path, channel, size, mtime in found:
                vid = app.vid_id(path)
                if vid in seen:
                    continue
                seen.add(vid)
                old = existing.get(vid)
                if old and old["path"] == path and old["channel"] == channel and \
                        old["size"] == size and old["mtime"] == mtime:
                    continue
                title = app.clean_title(Path(path).stem)
                rows.append((vid, path, channel, title, title.lower(), size, mtime))
                if not old:
                    added.append({"id": vid, "path": path, "size": size, "mtime": mtime})
            stale = []
            for vid, r in existing.items():
                if vid in seen:
                    continue
                norm = os.path.normcase(os.path.normpath(r["path"]))
                if any(norm.startswith(f + os.sep) for f in failed):
                    continue
                if any(norm.startswith(a + os.sep) for a in available):
                    stale.append(r)
            if rows or stale:
                changed = True
                c.executemany(
                    "INSERT INTO videos(id,path,channel,title,title_l,size,mtime) VALUES(?,?,?,?,?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET path=excluded.path, channel=excluded.channel, "
                    "title=excluded.title, title_l=excluded.title_l, "
                    "width=CASE WHEN videos.size IS NOT excluded.size OR videos.mtime IS NOT excluded.mtime "
                    "THEN NULL ELSE videos.width END, "
                    "height=CASE WHEN videos.size IS NOT excluded.size OR videos.mtime IS NOT excluded.mtime "
                    "THEN NULL ELSE videos.height END, size=excluded.size, mtime=excluded.mtime",
                    rows)
                moves = app._match_moved(stale, added)
                for old_id, new_id in moves:
                    app._transfer_moved_video(c, old_id, new_id)
                c.executemany("DELETE FROM videos WHERE id=?", [(r["id"],) for r in stale])
                app._touch_playlist_videos(c, [r["id"] for r in added] + [r["id"] for r in stale])
                c.commit()
                app._invalidate_duplicate_groups()
                app.update_recency()
                app.status["library_version"] = app.status.get("library_version", 0) + 1
                app.status["last_changes"] = {"added": len(added) - len(moves), "moved": len(moves),
                                          "removed": len(stale) - len(moves), "at": time.time()}
                app._best_cache["at"] = 0
            app.status["last_scan"] = time.time()
        finally:
            app.status["scanning"] = False
            app.scan_lock.release()
        return changed

    def import_legacy(self):
        """Importa visualizaciones/favoritos del gestor antiguo (videos.db), solo una vez."""
        app = self.app
        c = app.db()
        done = c.execute("SELECT v FROM meta WHERE k='legacy_import'").fetchone()
        if done or not app.LEGACY_DB.exists():
            return
        try:
            src = sqlite3.connect("file:%s?mode=ro" % app.LEGACY_DB.as_posix(), uri=True, timeout=10)
            rows = src.execute(
                "SELECT ruta, reproducciones, es_favorito FROM video_stats "
                "WHERE reproducciones>0 OR es_favorito=1").fetchall()
            src.close()
        except Exception:
            return
        index = {}
        for r in c.execute("SELECT id, path FROM videos"):
            index[os.path.normcase(os.path.normpath(r["path"]))] = r["id"]
        n = 0
        for ruta, reps, fav in rows:
            vid = index.get(os.path.normcase(os.path.normpath(ruta or "")))
            if not vid:
                continue
            c.execute("INSERT OR IGNORE INTO state(video_id) VALUES(?)", (vid,))
            c.execute("UPDATE state SET views=MAX(views,?), liked=CASE WHEN ?=1 AND liked=0 THEN 1 ELSE liked END "
                      "WHERE video_id=?", (reps or 0, fav or 0, vid))
            n += 1
        c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('legacy_import', ?)", (str(n),))
        c.commit()
        app.status["legacy"] = n

    def probe(self, path):
        app = self.app
        if not app.FFPROBE:
            return None
        try:
            out = subprocess.run(
                [app.FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height:format=duration", "-of", "json", path],
                capture_output=True, timeout=40, creationflags=app.NOFLAGS)
            data = json.loads(out.stdout.decode("utf-8", "replace") or "{}")
            st = (data.get("streams") or [{}])[0]
            dur = float((data.get("format") or {}).get("duration") or 0)
            return dur, int(st.get("width") or 0), int(st.get("height") or 0)
        except Exception:
            return None

    def meta_worker(self):
        app = self.app
        offset, retry_after = 0, {}
        while True:
            try:
                rows = app.db().execute(
                    "SELECT id, path, size, mtime, duration, width, height FROM videos "
                    "WHERE duration IS NULL OR width IS NULL OR height IS NULL "
                    "ORDER BY mtime DESC LIMIT 25 OFFSET ?", (offset,)).fetchall()
            except sqlite3.Error:
                rows = []
            if not rows or not app.FFPROBE:
                offset = 0
                time.sleep(8)
                continue
            for r in rows:
                retry = retry_after.get(r["id"])
                if retry and retry[:2] == (r["size"], r["mtime"]) and retry[2] > time.monotonic():
                    offset += 1
                    continue
                res = app.probe(r["path"]) if os.path.exists(r["path"]) else None
                if r["duration"] is not None and (not res or not res[1] or not res[2]):
                    # Saltar temporalmente los fallos sin impedir que se procesen otros vídeos.
                    retry_after[r["id"]] = (r["size"], r["mtime"], time.monotonic() + 300)
                    offset += 1
                    continue
                retry_after.pop(r["id"], None)
                dur, w, h = res if res else (0, 0, 0)
                dur, w, h = dur or r["duration"] or 0, w or r["width"] or 0, h or r["height"] or 0
                app.db().execute(
                    "UPDATE videos SET duration=?, width=?, height=? "
                    "WHERE id=? AND path=? AND size IS ? AND mtime IS ? "
                    "AND duration IS ? AND width IS ? AND height IS ?",
                    (dur, w, h, r["id"], r["path"], r["size"], r["mtime"],
                     r["duration"], r["width"], r["height"]))
                app.db().commit()

    def thumb_worker(self):
        # Pre-genera miniaturas en segundo plano (1 hilo) para que no se generen al pulsar un video
        app = self.app
        time.sleep(10)
        while True:
            try:
                rows = app.db().execute("SELECT * FROM videos ORDER BY mtime DESC").fetchall()
            except sqlite3.Error:
                rows = []
            for r in rows:
                if not (app.THUMB_DIR / (r["id"] + ".jpg")).exists():
                    app.make_thumb(r)
            time.sleep(60)

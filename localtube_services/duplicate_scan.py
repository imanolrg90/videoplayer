"""Servicios de LocalTube: duplicate scan."""

import hashlib
import json
import os
import sqlite3
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait, FIRST_COMPLETED
import time


class DuplicateScanService:
    def __init__(self, app):
        self.app = app

    def _duplicate_file_id(self, path):
        key = os.path.normcase(os.path.abspath(path)).encode("utf-8", "replace")
        return hashlib.sha256(key).hexdigest()

    def _duplicate_kind(self, path):
        app = self.app
        ext = os.path.splitext(path)[1].lower()
        return "video" if ext in app.VIDEO_EXT else "icono" if ext == app.ICO_EXT else "foto"

    def _walk_duplicate_media(self, path, icons_only=False):
        """Vídeos, fotos e iconos; dentro de «ico bak» solo se tienen en cuenta los .ico."""
        app = self.app
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            yield from app._walk_duplicate_media(entry.path, icons_only or app.is_ico_bak(entry.name))
                        else:
                            ext = os.path.splitext(entry.name)[1].lower()
                            if ext == app.ICO_EXT or (not icons_only and ext in app.VIDEO_EXT | app.IMG_EXT):
                                yield entry.path
                    except OSError as exc:
                        app.status["duplicate_error"] = str(exc)
        except OSError as exc:
            app.status["duplicate_error"] = str(exc)

    def _sha256_file(self, path, on_progress=None, wait=True):
        app = self.app
        digest = hashlib.sha256()
        total = os.path.getsize(path)
        read = 0
        with open(path, "rb") as media:
            while True:
                if wait:
                    app._wait_until_idle()
                chunk = media.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                read += len(chunk)
                if on_progress:
                    on_progress(read, total)
        return digest.hexdigest()

    def _image_dhash(self, path):
        app = self.app
        if not app.FFMPEG:
            return None
        command = [app.FFMPEG, "-v", "error", "-threads", "1", "-i", path, "-frames:v", "1",
                   "-vf", "scale=9:8:flags=area,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=app.NOFLAGS)
        try:
            while True:
                if app.is_video_playing():
                    proc.terminate()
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
        if proc.returncode != 0 or len(raw) != 72:
            return None
        value = 0
        for y in range(8):
            for x in range(8):
                value = (value << 1) | int(raw[y * 9 + x + 1] > raw[y * 9 + x])
        if value.bit_count() < 3 or value.bit_count() > 61:
            return None
        return "%016x" % value

    def _video_frame_hashes(self, path):
        app = self.app
        if not app.FFMPEG:
            return None
        command = [app.FFMPEG, "-v", "error", "-threads", "1", "-i", path, "-vf",
                   "fps=1,scale=9:8:flags=area,format=gray", "-f", "rawvideo",
                   "-pix_fmt", "gray", "pipe:1"]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=app.NOFLAGS)
        try:
            while True:
                if app.is_video_playing():
                    proc.terminate()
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
        if proc.returncode != 0 or len(raw) % 72:
            return None
        hashes = []
        for offset in range(0, len(raw), 72):
            frame = raw[offset:offset + 72]
            value = 0
            for y in range(8):
                for x in range(8):
                    value = (value << 1) | int(frame[y * 9 + x + 1] > frame[y * 9 + x])
            hashes.append("%016x" % value)
        return hashes

    def _path_is_within(self, path, folder):
        path = os.path.normcase(os.path.abspath(path))
        folder = os.path.normcase(os.path.abspath(folder))
        try:
            return os.path.commonpath((path, folder)) == folder
        except ValueError:
            return False

    def scan_duplicate_pass(self, folder=None):
        app = self.app
        roots = [folder] if folder else app.ROOTS
        if not any(os.path.isdir(root) for root in roots):
            app.status["duplicate_error"] = "No hay ninguna carpeta accesible para buscar."
            return False

        if folder:
            app.status["duplicate_folder_scan"] = dict(
                app.status["duplicate_folder_scan"], queued=False, phase="Localizando archivos", error="")
        app.status["duplicate_phase"] = "Preparando la búsqueda"
        app.status["duplicate_current_file"] = ""
        app.status["duplicate_current_kind"] = ""
        app.status["duplicate_current_step"] = ""
        app.status["duplicate_current_percent"] = None
        c = app.db()
        if folder is None:
            app._auto_delete_identical_icons(c)
        cached = {
            os.path.normcase(os.path.abspath(row["path"])): (
                row["size"], row["mtime"], row["sha256"], row["dhash"], row["vhashes"])
            for row in c.execute("SELECT path, size, mtime, sha256, dhash, vhashes FROM duplicate_files")
        }
        seen = set()
        app.status["duplicate_error"] = ""
        app.status["duplicate_phase"] = "Buscando archivos de vídeo y foto"
        paths = []
        size_counts = {}
        for root in roots:
            if not os.path.isdir(root):
                continue
            app.status["duplicate_current_file"] = root
            app.status["duplicate_current_step"] = "Localizando archivos en esta carpeta"
            for path in app._walk_duplicate_media(root):
                try:
                    path_stat = os.stat(path)
                except OSError as exc:
                    app.status["duplicate_error"] = str(exc)
                    continue
                paths.append((path, path_stat.st_size, path_stat.st_mtime))
                size_counts[path_stat.st_size] = size_counts.get(path_stat.st_size, 0) + 1
                app.status["duplicate_total"] = len(paths)
                if folder:
                    app.status["duplicate_folder_scan"] = dict(
                        app.status["duplicate_folder_scan"], total=len(paths))
        duplicate_sizes = {size for size, count in size_counts.items() if count > 1}
        total = len(paths)
        app.status["duplicate_total"] = total
        app.status["duplicate_scanned"] = 0
        app.status["duplicate_phase"] = "Analizando archivos"
        if folder:
            app.status["duplicate_folder_scan"] = dict(
                app.status["duplicate_folder_scan"], phase="Analizando archivos", total=total, scanned=0)
        counter = {"scanned": 0}
        lock = threading.Lock()
        active = {}

        def publish():
            items = list(active.values())
            app.status["duplicate_active"] = items
            if items:
                last = items[-1]
                app.status["duplicate_current_file"] = last["path"]
                app.status["duplicate_current_kind"] = last["kind"]
                app.status["duplicate_current_step"] = last["step"] + (
                    " (%d archivos en paralelo)" % len(items) if len(items) > 1 else "")
                app.status["duplicate_current_percent"] = last["percent"]

        def analyze(path, listed_size, listed_mtime):
            app._wait_until_idle()
            file_id = app._duplicate_file_id(path)
            key = os.path.normcase(os.path.abspath(path))
            kind = app._duplicate_kind(path)
            info = {"path": path, "kind": kind, "step": "Comprobando cambios", "percent": None}
            slot = threading.get_ident()
            with lock:
                active[slot] = info
                publish()
            try:
                stat = os.stat(path)
                old = cached.get(key)
                unchanged = bool(old and old[0] == stat.st_size and old[1] == stat.st_mtime)
                exact_candidate = folder is not None or stat.st_size in duplicate_sizes or (
                    stat.st_size != listed_size or stat.st_mtime != listed_mtime)
                has_media_hash = bool(old and (
                    kind == "icono" or
                    (kind == "foto" and (not app.FFMPEG or old[3] != "")) or
                    (kind == "video" and (not app.FFMPEG or old[4] != ""))
                ))
                has_exact_hash = bool(old and old[2])
                if unchanged and has_media_hash and not (exact_candidate and not has_exact_hash):
                    return file_id, None, True
                sha = old[2] if unchanged and has_exact_hash else ""
                if exact_candidate and not sha:
                    info["step"] = "Calculando huella exacta"

                    def hash_progress(read, size):
                        info["percent"] = min(100, int(read * 100 / max(size, 1)))
                        app.status["duplicate_current_percent"] = info["percent"]

                    sha = app._sha256_file(path, hash_progress)
                info["percent"] = None
                info["step"] = (
                    "Comparando fotogramas del vídeo" if kind == "video" else
                    "Comparando similitud visual" if kind == "foto" else "Guardando huella")
                dhash = app._image_dhash(path) if kind == "foto" else None
                vhashes = app._video_frame_hashes(path) if kind == "video" else None
                if dhash is False or vhashes is False or app.is_video_playing():
                    return file_id, None, False
                after_hash = os.stat(path)
                if after_hash.st_size != stat.st_size or after_hash.st_mtime != stat.st_mtime:
                    return file_id, None, False
                row = (file_id, path, kind, stat.st_size, stat.st_mtime, sha,
                       (dhash if dhash is not None else "!"), time.time(), json.dumps(vhashes or []))
                return file_id, (key, row), True
            except OSError as exc:
                app.status["duplicate_error"] = str(exc)
                return file_id, None, False
            finally:
                with lock:
                    active.pop(slot, None)
                    publish()

        def store(result):
            file_id, saved, ok = result
            seen.add(file_id)
            if saved:
                key, row = saved
                c.execute(
                    "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,dhash,checked_at,vhashes) "
                    "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(file_id) DO UPDATE SET path=excluded.path, "
                    "kind=excluded.kind,size=excluded.size,mtime=excluded.mtime,sha256=excluded.sha256, "
                    "dhash=excluded.dhash,checked_at=excluded.checked_at,vhashes=excluded.vhashes", row)
                c.commit()
                cached[key] = (row[3], row[4], row[5], row[6], row[8])
                app._invalidate_duplicate_groups()
                if row[2] == "icono" and folder is None:
                    app._auto_delete_identical_icons(c)
            if ok:
                counter["scanned"] += 1
                app.status["duplicate_scanned"] = counter["scanned"]
                if folder:
                    app.status["duplicate_folder_scan"] = dict(
                        app.status["duplicate_folder_scan"], scanned=counter["scanned"])

        with ThreadPoolExecutor(max_workers=app.DUPLICATE_WORKERS) as pool:
            pending = set()
            for path, size, mtime in paths:
                pending.add(pool.submit(analyze, path, size, mtime))
                if len(pending) >= app.DUPLICATE_WORKERS * 2:
                    done, pending = futures_wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        store(future.result())
            for future in futures_wait(pending)[0]:
                store(future.result())
        app.status["duplicate_active"] = []
        app.status["duplicate_current_percent"] = None
        if app.is_video_playing() or app.status["duplicate_error"]:
            return False
        app.status["duplicate_phase"] = "Actualizando grupos de repetidos"
        if folder:
            app.status["duplicate_folder_scan"] = dict(
                app.status["duplicate_folder_scan"], phase="Actualizando grupos de repetidos")
        stale = [(row["file_id"],) for row in c.execute("SELECT file_id,path FROM duplicate_files")
                 if row["file_id"] not in seen and (folder is None or app._path_is_within(row["path"], folder))]
        c.executemany("DELETE FROM duplicate_files WHERE file_id=?", stale)
        c.commit()
        if stale:
            app._invalidate_duplicate_groups()
        app.status["duplicate_scanned"] = total
        app.status["duplicate_total"] = total
        app.status["duplicate_last_scan"] = time.time()
        app.status["duplicate_phase"] = "Búsqueda completada"
        app.status["duplicate_current_file"] = ""
        app.status["duplicate_current_kind"] = ""
        app.status["duplicate_current_step"] = ""
        app.status["duplicate_current_percent"] = None
        if folder:
            app.status["duplicate_folder_scan"] = dict(
                app.status["duplicate_folder_scan"], phase="Análisis completado", scanned=total, finished=time.time())
        return True

    def _duplicate_folder_scan_worker(self, folder):
        app = self.app
        was_paused = None
        acquired = False
        try:
            app.duplicate_scan_lock.acquire()
            acquired = True
            was_paused = app.status["duplicate_paused"]
            app.status["duplicate_paused"] = False
            app.status["duplicate_scanning"] = True
            app.status["duplicate_folder_scan"] = dict(
                app.status["duplicate_folder_scan"], queued=False, phase="Iniciando análisis")
            completed = app.scan_duplicate_pass(folder)
            if not completed:
                error = app.status["duplicate_error"] or "El análisis se interrumpió antes de terminar."
                app.status["duplicate_folder_scan"] = dict(
                    app.status["duplicate_folder_scan"], error=error, phase="Análisis interrumpido")
        except Exception as exc:
            error = "Error al analizar la carpeta: %s" % exc
            app.status["duplicate_error"] = error
            app.status["duplicate_folder_scan"] = dict(
                app.status["duplicate_folder_scan"], error=error, phase="Error")
        finally:
            if was_paused and not app.status["duplicate_paused"]:
                app.status["duplicate_paused"] = True
            app.status["duplicate_scanning"] = False
            app.status["duplicate_folder_scan"] = dict(
                app.status["duplicate_folder_scan"], running=False, queued=False,
                finished=app.status["duplicate_folder_scan"].get("finished") or time.time())
            if acquired:
                app.duplicate_scan_lock.release()

    def _auto_delete_identical_icons(self, c):
        """Deja una sola copia de cada .ico idéntico y manda el resto a la papelera, sin preguntar.
        Se conserva preferentemente la que no está en «ico bak», luego la de ruta menos profunda y más antigua."""
        app = self.app
        groups = {}
        for row in c.execute("SELECT file_id, path, mtime, sha256 FROM duplicate_files "
                             "WHERE kind='icono' AND sha256<>''"):
            groups.setdefault(row["sha256"], []).append(row)
        deleted = 0
        for sha, rows in groups.items():
            rows = [r for r in rows if os.path.isfile(r["path"]) and app._path_in_roots(r["path"])]
            if len(rows) < 2:
                continue
            rows.sort(key=lambda r: (
                any(app.is_ico_bak(p) for p in os.path.normpath(r["path"]).split(os.sep)[:-1]),
                os.path.normpath(r["path"]).count(os.sep), r["mtime"], r["path"].lower()))
            try:
                if app._sha256_file(rows[0]["path"], wait=False) != sha:
                    continue
            except OSError:
                continue
            for r in rows[1:]:
                try:
                    if app._sha256_file(r["path"], wait=False) != sha:
                        continue
                    app.to_recycle_bin(r["path"])
                except OSError as exc:
                    app.status["duplicate_error"] = "No se pudo borrar el icono repetido %s: %s" % (r["path"], exc)
                    continue
                c.execute("DELETE FROM duplicate_files WHERE file_id=?", (r["file_id"],))
                deleted += 1
        if deleted:
            c.commit()
            app._ico_cache.clear()
            app._invalidate_duplicate_groups()
            app.status["duplicate_icons_deleted"] = app.status.get("duplicate_icons_deleted", 0) + deleted
        return deleted

    def duplicate_worker(self):
        app = self.app
        while True:
            if app.status["duplicate_paused"]:
                app.status["duplicate_phase"] = "Pausado por ti"
                time.sleep(1)
                continue
            if app.is_video_playing():
                time.sleep(2)
                continue
            if not app.duplicate_scan_lock.acquire(False):
                time.sleep(1)
                continue
            app.status["duplicate_scanning"] = True
            try:
                app.scan_duplicate_pass()
            except sqlite3.Error as exc:
                app.status["duplicate_error"] = str(exc)
            finally:
                app.status["duplicate_scanning"] = False
                app.status["duplicate_current_percent"] = None
                app.duplicate_scan_lock.release()
            time.sleep(15)

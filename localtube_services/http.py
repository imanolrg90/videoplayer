"""Servidor HTTP de LocalTube."""

from email.utils import formatdate
import gzip
import json
import mimetypes
import os
import re
import subprocess
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


class LocalTubeHandler(BaseHTTPRequestHandler):
    app = None
    protocol_version = "HTTP/1.1"
    server_version = "LocalTube"

    def log_message(self, *args):
        pass

    def send_bytes(self, data, ctype, status_code=200, extra=None):
        self.send_response(status_code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, obj, status_code=200):
        self.send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status_code,
                        {"Cache-Control": "no-store"})

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        app = self.app
        try:
            self._get()
        except app.CLIENT_GONE:
            pass
        except Exception as exc:
            try:
                self.send_json({"error": str(exc)}, 500)
            except Exception:
                pass

    def do_POST(self):
        app = self.app
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except ValueError:
                body = {}
            res = app.handle_post(urlparse(self.path).path, body)
            self.send_json(res if res is not None else {"error": "ruta desconocida"}, 200 if res is not None else 404)
        except app.CLIENT_GONE:
            pass
        except Exception as exc:
            try:
                self.send_json({"error": str(exc)}, 500)
            except Exception:
                pass

    def _get(self):
        app = self.app
        url = urlparse(self.path)
        path = unquote(url.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if path.startswith("/api/"):
            return self._api(path, q)
        if path.startswith("/duplicate-media/"):
            file_id = path[len("/duplicate-media/"):]
            row = app.db().execute("SELECT path FROM duplicate_files WHERE file_id=?", (file_id,)).fetchone()
            if not row or not os.path.isfile(row["path"]) or not app._path_in_roots(row["path"]):
                return self.send_bytes(b"Not found", "text/plain", 404)
            return self._send_file(row["path"])
        if path.startswith("/stream/"):
            return self._stream(path[8:])
        if path.startswith("/smedia/"):
            try:
                ri, rel = path[8:].split("/", 1)
                base = os.path.abspath(app.split_dirs_by_root(int(ri)))
                full = os.path.abspath(os.path.join(base, rel))
                if os.path.commonpath([base, full]) != base or not os.path.isfile(full):
                    raise ValueError
            except (ValueError, IndexError, TypeError):
                return self.send_bytes(b"Not found", "text/plain", 404)
            return self._send_file(full)
        if path.startswith("/icon-file/"):
            try:
                ri, rel = path[len("/icon-file/"):].split("/", 1)
                full = app.icon_path(ri, rel)
            except ValueError:
                return self.send_bytes(b"Not found", "text/plain", 404)
            return self.send_bytes(Path(full).read_bytes(), "image/x-icon", extra={"Cache-Control": "no-cache"})
        if path.startswith("/transcode/"):
            return self._transcode(path[11:], q)
        if path.startswith("/avatar/"):
            nm = path[8:]
            ico = app.pick_channel_ico(nm[:-4] if nm.endswith(".jpg") else nm, q.get("s", ""))
            if ico:
                try:
                    return self.send_bytes(Path(ico).read_bytes(), "image/x-icon",
                                           extra={"Cache-Control": "public, max-age=604800"})
                except OSError:
                    pass
            out = app.make_avatar(nm[:-4] if nm.endswith(".jpg") else nm)
            if not out:
                return self.send_bytes(b"", "image/jpeg", 404, extra={"Cache-Control": "max-age=300"})
            return self.send_bytes(out.read_bytes(), "image/jpeg", extra={"Cache-Control": "public, max-age=604800"})
        if path.startswith("/thumb/"):
            return self._thumb(path[7:].split(".")[0])
        if path.startswith("/timeline-frame/"):
            return self._timeline_frame(path[len("/timeline-frame/"):], q.get("t", ""))
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (app.UI_DIR / name).resolve()
        if app.UI_DIR not in f.parents or not f.is_file():
            return self.send_bytes(b"Not found", "text/plain", 404)
        return self._send_static(f)

    def _send_static(self, path):
        app = self.app
        stat = path.stat()
        ctype = app.STATIC_TYPES.get(path.suffix, "application/octet-stream")
        compressible = path.suffix in (".html", ".css", ".js", ".svg", ".webmanifest")
        accepts_gzip = compressible and "gzip" in self.headers.get("Accept-Encoding", "").lower()
        etag = '"%x-%x%s"' % (stat.st_mtime_ns, stat.st_size, "-gzip" if accepts_gzip else "")
        cache_control = "no-cache"
        common_headers = {
            "ETag": etag,
            "Last-Modified": formatdate(stat.st_mtime, usegmt=True),
            "Cache-Control": cache_control,
            "Vary": "Accept-Encoding",
        }
        client_etags = [tag.strip() for tag in self.headers.get("If-None-Match", "").split(",")]
        if etag in client_etags or "*" in client_etags:
            self.send_response(304)
            for key, value in common_headers.items():
                self.send_header(key, value)
            self.end_headers()
            return
        data = path.read_bytes()
        if accepts_gzip:
            data = gzip.compress(data, compresslevel=6, mtime=0)
            common_headers["Content-Encoding"] = "gzip"
        self.send_bytes(data, ctype, extra=dict(common_headers))

    def _api(self, path, q):
        app = self.app
        if path == "/api/duplicates":
            groups, hidden = app.duplicate_groups_view()
            return self.send_json({"groups": groups, "dismissed": hidden, "status": dict(app.status),
                                   "fragments_computing": bool(app.status.get("duplicate_fragments_computing")),
                                   "similar_photos": bool(app.FFMPEG), "video_fragments": bool(app.FFMPEG),
                                   "playing": app.is_video_playing()})
        if path == "/api/duplicate-dismissed":
            return self.send_json({"packs": app.duplicate_dismissed_packs()})
        if path == "/api/duplicate-files":
            return self.send_json(app.list_duplicate_files(q))
        if path == "/api/duplicate-folders":
            return self.send_json(app.list_duplicate_folders())
        if path == "/api/duplicate-status":
            return self.send_json({"status": dict(app.status), "playing": app.is_video_playing(),
                                   "workers": app.duplicate_workers()})
        if path == "/api/playlists":
            return self.send_json(app.saved_playlists())
        if path == "/api/playlist":
            result = app.saved_playlist(q)
            return self.send_json(result, 200 if result["ok"] else 404)
        if path == "/api/videos":
            return self.send_json(app.list_videos(q))
        if path == "/api/random-video":
            return self.send_json(app.random_video(q))
        if path == "/api/channels":
            return self.send_json({"channels": app.channels_info()})
        if path == "/api/channel-best-moments":
            result = app.channel_best_moments(q)
            return self.send_json(result, 200 if result["ok"] else 400)
        if path == "/api/suggest":
            return self.send_json({"items": app.suggest(q.get("q", ""))})
        if path == "/api/moments":
            return self.send_json({"items": app.get_moments(int(q.get("limit", 100)), top=q.get("top") == "1",
                                                           unrev=q.get("unrev") == "1", hd=q.get("hd"),
                                                           compatible=q.get("compatible"))})
        if path == "/api/ctstats":
            return self.send_json(app.cheer_stats(q))
        if path == "/api/cheer-distribution":
            return self.send_json(app.cheer_distribution(q.get("id", "")))
        if path == "/api/cheerpick":
            return self.send_json(app.cheer_pick(q))
        if path == "/api/ctypes":
            return self.send_json({"ctypes": app.ctype_list()})
        if path == "/api/movedests":
            return self.send_json({"dests": app.move_dests(), "roots": app.ROOTS})
        if path == "/api/icons":
            return self.send_json({"items": app.list_icons()})
        if path == "/api/icon-smart-status":
            return self.send_json(dict(app.icon_face))
        if path == "/api/video-channels":
            result = app.video_channel_associations(q.get("id"))
            return self.send_json(result, 200 if result["ok"] else 404)
        if path == "/api/splits":
            return self.send_json({"folders": app.split_folders(), "config": app.split_config()})
        if path == "/api/splitmedia":
            fl = [x for x in q.get("f", "").split("|") if x]
            items = app.split_media(fl, q.get("top") == "1", q.get("unrev") == "1",
                                    q.get("durations") == "1", hd=q.get("hd"), compatible=q.get("compatible"))
            icons, icon_errors = app.split_icons(fl)
            return self.send_json({"items": items, "icons": icons, "icon_errors": icon_errors})
        if path == "/api/stats":
            return self.send_json(app.stats_overview(int(q.get("days", 182) or 182)))
        if path == "/api/status":
            return self.send_json(dict(app.status, roots=app.ROOTS, ffmpeg=bool(app.FFMPEG)))
        if path.startswith("/api/video/"):
            d = app.video_detail(path[11:], q.get("seed", "0"), q.get("top") == "1",
                                 q.get("rsort", ""), q.get("unrev") == "1", q.get("ct", ""),
                                 hd=q.get("hd"), compatible=q.get("compatible"),
                                 include_related=q.get("related") != "0",
                                 include_score=q.get("score") != "0")
            return self.send_json(d if d else {"error": "no encontrado"}, 200 if d else 404)
        self.send_json({"error": "ruta desconocida"}, 404)

    def _row(self, vid):
        app = self.app
        return app.db().execute("SELECT id, path, duration FROM videos WHERE id=?", (app.resolve_vid(vid),)).fetchone()

    def _thumb(self, vid):
        app = self.app
        row = self._row(vid)
        out = app.make_thumb(row) if row else None
        if not out:
            return self.send_bytes(b"", "image/jpeg", 404)
        self.send_bytes(out.read_bytes(), "image/jpeg", extra={"Cache-Control": "public, max-age=604800"})

    def _timeline_frame(self, vid, timestamp):
        app = self.app
        if not re.fullmatch(r"[0-9]{1,9}", timestamp):
            return self.send_json({"error": "Segundo de la miniatura no válido"}, 400)
        row = self._row(vid)
        if not row or not os.path.isfile(row["path"]):
            return self.send_json({"error": "Vídeo no disponible"}, 404)
        if not app.FFMPEG:
            return self.send_json({"error": "FFmpeg no está disponible"}, 503)
        if not app.preview_sem.acquire(blocking=False):
            return self.send_json({"error": "Previsualizaciones ocupadas"}, 429)
        try:
            result = subprocess.run(
                [app.FFMPEG, "-v", "error", "-nostdin", "-threads", "1",
                 "-ss", timestamp, "-i", row["path"], "-map", "0:V:0", "-frames:v", "1",
                 "-vf", "scale=240:136:force_original_aspect_ratio=decrease:force_divisible_by=2",
                 "-c:v", "mjpeg", "-threads", "1", "-q:v", "5", "-f", "image2pipe", "pipe:1"],
                capture_output=True, timeout=5, creationflags=app.NOFLAGS)
        except subprocess.TimeoutExpired:
            return self.send_json({"error": "La miniatura tardó demasiado"}, 504)
        except OSError:
            return self.send_json({"error": "No se pudo iniciar FFmpeg"}, 503)
        finally:
            app.preview_sem.release()
        if result.returncode or not result.stdout:
            return self.send_json({"error": "No hay un fotograma disponible en ese segundo"}, 404)
        self.send_bytes(result.stdout, "image/jpeg", extra={"Cache-Control": "private, max-age=60"})

    def _stream(self, vid):
        row = self._row(vid)
        if not row or not os.path.isfile(row["path"]):
            return self.send_bytes(b"Not found", "text/plain", 404)
        self._send_file(row["path"])

    def _send_file(self, path):
        size = os.path.getsize(path)
        ctype = mimetypes.guess_type(path)[0] or "video/mp4"
        start, end, code = 0, size - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        if m:
            s, e = m.groups()
            if s == "" and e != "":
                start = max(0, size - int(e))
            elif s != "":
                start = int(s)
                end = min(int(e), size - 1) if e else size - 1
            if start > end or start >= size:
                return self.send_bytes(b"", ctype, 416, {"Content-Range": "bytes */%d" % size})
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _transcode(self, vid, q):
        app = self.app
        row = self._row(vid)
        if not row or not app.FFMPEG or not os.path.isfile(row["path"]):
            return self.send_bytes(b"No disponible", "text/plain", 404)
        start = max(0.0, float(q.get("t") or 0))
        preview = q.get("pv") == "1"
        preview_acquired = False
        if preview and self.command != "HEAD":
            preview_acquired = app.preview_sem.acquire(blocking=False)
            if not preview_acquired:
                return self.send_bytes(b"Previsualizaciones ocupadas", "text/plain", 429,
                                       {"Retry-After": "2"})
        if preview:
            cmd = [app.FFMPEG, "-v", "error", "-ss", "%.2f" % start, "-i", row["path"], "-t", "8", "-map", "0:v:0", "-an",
                   "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p",
                   "-vf", "scale='min(480,iw)':-2", "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                   "-f", "mp4", "pipe:1"]
        else:
            cmd = [app.FFMPEG, "-v", "error", "-ss", "%.2f" % start, "-i", row["path"], "-map", "0:v:0", "-map", "0:a:0?",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-vf", "scale='min(1280,iw)':-2", "-c:a", "aac", "-b:a", "128k",
                   "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"]
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command == "HEAD":
            return
        proc = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=app.NOFLAGS)
            while True:
                chunk = proc.stdout.read(1 << 16)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except app.CLIENT_GONE:
            pass
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            if preview_acquired:
                app.preview_sem.release()

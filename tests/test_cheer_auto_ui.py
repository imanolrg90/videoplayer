import base64
import html
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import localtube


def browser_executable():
    for name in ("chromium", "chromium-browser", "google-chrome", "msedge", "chrome"):
        path = shutil.which(name)
        if path:
            return path
    for base in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)")):
        if base:
            for relative in (r"Google\Chrome\Application\chrome.exe",
                             r"Microsoft\Edge\Application\msedge.exe"):
                path = Path(base) / relative
                if path.is_file():
                    return str(path)
    return None


MOCK_MEDIA = r"""
(() => {
  const states = new WeakMap();
  const state = el => {
    if (!states.has(el)) states.set(el, { paused: true, time: 0, src: "" });
    return states.get(el);
  };
  const proto = HTMLMediaElement.prototype;
  Object.defineProperties(proto, {
    paused: { configurable: true, get() { return state(this).paused; } },
    ended: { configurable: true, get() { return false; } },
    currentTime: { configurable: true, get() { return state(this).time; }, set(t) { state(this).time = t; } },
    duration: { configurable: true, get() { return 120; } },
    src: { configurable: true, get() { return state(this).src; }, set(src) { state(this).src = src; } },
  });
  proto.load = function() {};
  proto.play = function() {
    state(this).paused = false;
    this.dispatchEvent(new Event("play"));
    this.dispatchEvent(new Event("playing"));
    return Promise.resolve();
  };
  proto.pause = function() {
    if (!state(this).paused) {
      state(this).paused = true;
      this.dispatchEvent(new Event("pause"));
    }
  };
})();
"""


@unittest.skipUnless(browser_executable(), "Se requiere Chrome, Chromium o Edge para la prueba de interfaz")
class CheerAutoBrowserTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        media = self.root / "media"
        (media / "visible").mkdir(parents=True)
        (media / "outside").mkdir()
        patches = [
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube, "FRAGMENT_FILE", self.root / "fragments.json"),
            patch.object(localtube, "ROOTS", [str(media)]),
            patch.object(localtube._local, "conn", None, create=True),
            patch.dict(localtube._best_cache, at=0, scores={}, parts={}),
            patch.dict(localtube.moved_ids, clear=True),
            patch.dict(localtube.recency),
            patch.dict(localtube.status),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        conn = localtube.db()
        self.addCleanup(conn.close)
        for vid in ("a", "b", "c", "d", "u", "w", "z"):
            channel = "outside" if vid in ("w", "z") else "visible"
            name = vid + ("" if vid == "u" else "_rwd") + ".mp4"
            path = media / channel / name
            path.write_bytes(b"fixture")
            title = path.stem
            conn.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
                "VALUES(?,?,?,?,?,7,1,120,64,64)",
                (vid, str(path), channel, title, title.lower()),
            )
        conn.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'Test',0)")
        conn.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,?,1)", [("b", 20), ("z", 60)])
        conn.execute("INSERT INTO video_channels(video_id,channel) VALUES('w','visible')")
        conn.execute("INSERT INTO video_channels(video_id,channel) VALUES('z','Canal & +/Ñ')")
        conn.commit()

    def test_automatic_selection_uses_active_list_and_coordinates_multisplit(self):
        self.run_browser("cheer_auto_browser.html")

    def test_play_all_stays_within_the_channel(self):
        self.run_browser("channel_play_all_browser.html")

    def test_channel_best_moments_play_fragments_and_stop(self):
        conn = localtube.db()
        conn.executemany("INSERT INTO heat(video_id,b,n) VALUES(?,?,?)", [
            ("b", 0, 20), ("b", 50, 20), ("w", 99, 20), ("a", 30, 2), ("z", 10, 100),
        ])
        conn.commit()
        self.run_browser("channel_best_moments_browser.html", report_result=True)

    def test_resolution_filter_across_the_interface(self):
        conn = localtube.db()
        conn.executemany("UPDATE videos SET width=?,height=? WHERE id=?", [
            (1280, 720, "a"), (1920, 1080, "b"), (3840, 2160, "c"),
            (2160, 3840, "d"), (None, None, "u"), (1280, 720, "w"), (0, 0, "z"),
        ])
        conn.execute("UPDATE videos SET title='TOP b rwd',title_l='top b rwd' WHERE id='b'")
        conn.execute("INSERT INTO cheers(video_id,t,type) VALUES('c',30,1)")
        playlist_id = localtube.create_saved_playlist("Resolución")["id"]
        for vid in ("a", "b", "u", "c"):
            self.assertTrue(localtube.add_saved_playlist_video(playlist_id, vid)["ok"])
        hd_playlist_id = localtube.create_saved_playlist("Solo 1080p")["id"]
        self.assertTrue(localtube.add_saved_playlist_video(hd_playlist_id, "b")["ok"])
        conn.execute("INSERT INTO playlist_items(playlist_id,video_id,position) VALUES(?, 'missing', 4)",
                     (playlist_id,))
        folder = self.root / "media" / "tnsnames" / "demo"
        folder.mkdir(parents=True)
        for vid, width, height in (("split-hd", 3840, 2160), ("split-sd", 1280, 720)):
            path = folder / (vid + "_rwd.mp4")
            path.write_bytes(b"fixture")
            conn.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
                "VALUES(?,?,'tnsnames',?,?,7,1,120,?,?)",
                (vid, str(path), vid, vid, width, height),
            )
        (folder / "photo.jpg").write_bytes(b"fixture")
        conn.commit()
        localtube.handle_post("/api/splits_cfg", {
            "n": 1, "dur": 120, "sort": "most", "cells": [["demo"]],
        })
        self.run_browser("resolution_filter_browser.html", report_result=True)

    def test_create_edit_and_play_saved_playlists(self):
        self.run_browser("saved_playlists_browser.html", timeout=120)

    @unittest.skipUnless(localtube.FFMPEG, "Se requiere FFmpeg para extraer fotogramas")
    def test_timeline_hover_shows_the_frame_without_seeking(self):
        conn = localtube.db()
        path = conn.execute("SELECT path FROM videos WHERE id='b'").fetchone()[0]
        subprocess.run(
            [localtube.FFMPEG, "-y", "-v", "error",
             "-f", "lavfi", "-i", "color=red:s=64x64:d=2",
             "-f", "lavfi", "-i", "color=blue:s=64x64:d=2",
             "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "mpeg4", path],
            check=True, capture_output=True, timeout=15, creationflags=localtube.NOFLAGS)
        conn.execute("UPDATE videos SET duration=4 WHERE id='b'")
        conn.commit()
        self.run_browser("timeline_preview_browser.html", report_result=True)

    def test_player_preferences_and_smart_seek_apply_without_reloading_player(self):
        conn = localtube.db()
        conn.execute("INSERT INTO hype(video_id,t) VALUES('b',50)")
        conn.executemany("INSERT INTO heat(video_id,b,n) VALUES('b',?,?)", [
            (bucket, 1 if bucket == 40 else 20) for bucket in range(100) if bucket not in (15, 65)
        ])
        conn.commit()
        self.run_browser("theme_browser.html", report_result=True)

    def test_compatible_filter_in_catalog_and_saved_playlist(self):
        conn = localtube.db()
        old = Path(conn.execute("SELECT path FROM videos WHERE id='a'").fetchone()[0])
        new = old.with_suffix(".mkv")
        old.rename(new)
        conn.execute("UPDATE videos SET path=? WHERE id='a'", (str(new),))
        playlist_id = localtube.create_saved_playlist("Compatibilidad")["id"]
        for vid in ("a", "b"):
            self.assertTrue(localtube.add_saved_playlist_video(playlist_id, vid)["ok"])
        conn.commit()
        self.run_browser("compatible_filter_browser.html", report_result=True)

    def test_smart_seek_cheer_distribution_uses_other_video_percentages(self):
        conn = localtube.db()
        conn.execute("UPDATE videos SET duration=200 WHERE id='a'")
        conn.execute("UPDATE videos SET duration=0 WHERE id='c'")
        conn.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,?,1)", [
            ("a", 66), ("a", 128), ("z", 108), ("b", 20),
            ("a", -1), ("a", 200), ("c", 1), ("missing", 10),
        ])
        conn.commit()
        bins = localtube.cheer_distribution("b")["bins"]
        self.assertEqual(len(bins), 100)
        self.assertEqual([(i, n) for i, n in enumerate(bins) if n],
                         [(33, 1), (50, 1), (64, 1), (90, 1)])

    def test_feature_pages_and_player_controls(self):
        icon = self.root / "media" / "visible" / "fixture.ico"
        icon.write_bytes(b"fixture icon")
        (self.root / "media" / "tnsnames" / "demo").mkdir(parents=True)
        stat = icon.stat()
        conn = localtube.db()
        conn.execute(
            "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,checked_at) "
            "VALUES(?,?,?,?,?,?,?)",
            ("fixture-icon", str(icon), "icono", stat.st_size, stat.st_mtime, "fixture", 1),
        )
        conn.commit()
        with patch.object(localtube, "FFMPEG", None), patch.object(localtube, "DUPLICATE_WORKERS", 4), \
                patch.dict(localtube.playback_clients, clear=True):
            self.run_browser("feature_pages_browser.html")

    def test_duplicate_trash_hides_file_before_recycle_finishes(self):
        conn = localtube.db()
        for video_id in ("a", "b"):
            path = self.root / "media" / "visible" / (video_id + "_rwd.mp4")
            stat = path.stat()
            conn.execute(
                "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,checked_at) "
                "VALUES(?,?, 'video',?,?, 'same-hash',1)",
                (localtube._duplicate_file_id(str(path)), str(path), stat.st_size, stat.st_mtime),
            )
        conn.commit()

        def delayed_recycle(path):
            time.sleep(1.5)
            Path(path).unlink()

        with patch.object(localtube, "FFMPEG", ""), \
                patch.object(localtube, "to_recycle_bin", side_effect=delayed_recycle):
            self.run_browser("duplicate_delete_browser.html")

    def test_combo_shortcuts_and_editor_conflicts(self):
        conn = localtube.db()
        conn.execute("INSERT INTO cheer_types(id,name,pos) VALUES(2,'Otro',1)")
        conn.commit()
        self.run_browser("combo_shortcuts_browser.html")

    def test_timeline_groups_close_cheers_with_saved_or_generated_names(self):
        conn = localtube.db()
        conn.execute("INSERT INTO cheer_types(id,name,color,pos) VALUES(2,'Otro','#f05',1)")
        conn.execute("INSERT INTO cheer_types(id,name,pos) VALUES(3,'Suelto',2)")
        conn.executemany("INSERT INTO cheer_types(id,name,color,pos) VALUES(?,?,?,?)", [
            (4, "per", "#cc3311", 3), (5, "mam", "#0077bb", 4), (6, "ana", "#228833", 5),
        ])
        conn.execute("INSERT INTO cheer_combos(name,types,pos,shortcut) VALUES('Dueto','1,2',0,'')")
        conn.execute("INSERT INTO cheer_combos(name,types,pos,shortcut) VALUES('Pareja','4,5',1,'')")
        conn.executemany("INSERT INTO cheers(video_id,t,type) VALUES('b',?,?)", [
            (19, 2), (21.5, 3), (33, 3), (62, 6), (60, 4), (61, 5), (62.5, 6),
        ])
        conn.commit()
        self.run_browser("cheer_combo_timeline_browser.html", report_result=True)

    def test_splits_delete_with_button_and_keyboard(self):
        for n in (1, 2):
            with self.subTest(splits=n):
                self.check_splits_delete(n)

    def test_splits_show_random_icons_for_the_current_folder(self):
        base = self.root / "media" / "tnsnames"
        first = base / "uno & ñ"
        second = base / "dos"
        third = base / "tres"
        other_root = self.root / "other-media"
        other = other_root / "tnsnames" / "uno & ñ"
        (first / "photos").mkdir(parents=True)
        (second / "Fotos").mkdir(parents=True)
        third.mkdir(parents=True)
        (other / "photos").mkdir(parents=True)
        localtube.ROOTS.append(str(other_root))

        def icon_bytes(red):
            width = height = 16
            pixels = bytes((0, 0, red, 255)) * (width * height)
            mask = b"\0" * (4 * height)
            dib = struct.pack("<IiiHHIIiiII", 40, width, height * 2, 1, 32, 0,
                              len(pixels), 0, 0, 0, 0) + pixels + mask
            header = struct.pack("<HHHBBBBHHII", 0, 1, 1, width, height, 0, 0,
                                 1, 32, len(dib), 22)
            return header + dib

        (first / "photos" / "a.ico").write_bytes(icon_bytes(255))
        (first / "photos" / "b.ICO").write_bytes(icon_bytes(100))
        (other / "photos" / "c.ico").write_bytes(icon_bytes(150))
        (second / "Fotos" / "a-roto.ico").write_bytes(b"not an icon")
        (second / "Fotos" / "b-valido.ico").write_bytes(icon_bytes(200))
        video = first / "clip_rwd.mp4"
        video.write_bytes(b"fixture video")
        image = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=")
        photo = second / "foto_rwd.png"
        missing = third / "sin_rwd.png"
        other_photo = other / "otra_rwd.png"
        photo.write_bytes(image)
        missing.write_bytes(image)
        other_photo.write_bytes(image)
        conn = localtube.db()
        conn.executemany("INSERT INTO smviews(path,views) VALUES(?,?)", [
            (str(video).lower(), 30), (str(photo).lower(), 20), (str(missing).lower(), 10),
            (str(other_photo).lower(), 5),
        ])
        conn.commit()
        localtube.handle_post("/api/splits_cfg", {
            "n": 3, "dur": 120, "sort": "most", "cells": [["uno & ñ"], ["dos"], ["tres"]],
        })
        with patch.object(localtube, "to_recycle_bin", side_effect=lambda path: Path(path).unlink()):
            self.run_browser("splits_icons_browser.html", report_result=True)
        self.assertFalse(video.exists())
        self.assertFalse(other_photo.exists())

    def check_splits_delete(self, n):
        folder = self.root / "media" / "tnsnames" / "demo"
        folder.mkdir(parents=True, exist_ok=True)
        video = folder / "video.mp4"
        video.write_bytes(b"fixture video")
        (folder / "photo.png").write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="))
        conn = localtube.db()
        conn.execute("INSERT INTO smviews(path,views) VALUES(?,10)", (str(video).lower(),))
        conn.commit()
        localtube.handle_post("/api/splits_cfg", {
            "n": n, "dur": 120, "sort": "most", "cells": [["demo"]] + [[]] * (n - 1),
        })
        with patch.object(localtube, "to_recycle_bin", side_effect=lambda path: Path(path).unlink()):
            self.run_browser("splits_delete_browser.html")
        self.assertFalse(list(folder.iterdir()))

    def run_browser(self, fixture_name, report_result=False, timeout=60):
        test_html = Path(__file__).with_name(fixture_name).read_bytes()
        index_html = (localtube.UI_DIR / "index.html").read_bytes()
        marker = b'<script type="module" src="/app.js"></script>'
        self.assertIn(marker, index_html)
        index_html = index_html.replace(marker, b'<script src="/__mock_media.js"></script>' + marker)
        reported = []
        report_ready = threading.Event()

        class FixtureHandler(localtube.Handler):
            def handle(self):
                try:
                    super().handle()
                except localtube.CLIENT_GONE:
                    pass

            def _get(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/__browser_result":
                    query = parse_qs(parsed.query)
                    reported.append((query.get("status", [""])[0], query.get("message", [""])[0]))
                    try:
                        return self.send_bytes(b"ok", "text/plain")
                    finally:
                        report_ready.set()
                if path == "/__cheer_test":
                    return self.send_bytes(test_html, "text/html; charset=utf-8")
                if path == "/__mock_media.js":
                    return self.send_bytes(MOCK_MEDIA.encode("utf-8"), "application/javascript; charset=utf-8")
                if path == "/":
                    return self.send_bytes(index_html, "text/html; charset=utf-8")
                if path.startswith(("/thumb/", "/avatar/")):
                    return self.send_bytes(b"", "image/jpeg", 404)
                return super()._get()

            def finish(self):
                try:
                    super().finish()
                finally:
                    conn = getattr(localtube._local, "conn", None)
                    if conn is not None:
                        conn.close()
                        localtube._local.conn = None

        server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        server.daemon_threads = False
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:%d/__cheer_test" % server.server_address[1]
        command = [
            browser_executable(), "--headless=new", "--disable-gpu", "--disable-extensions",
            "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
            "--user-data-dir=" + str(self.root / "browser-profile"),
        ]
        if report_result:
            command.extend(["--allow-scripts-to-close-windows", url])
        else:
            command.extend(["--virtual-time-budget=95000", "--dump-dom", url])
        if report_result:
            terminated = False
            with (self.root / "browser.log").open("w+", encoding="utf-8", errors="replace") as log:
                browser = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    received = report_ready.wait(20)
                    if received:
                        try:
                            browser.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    if browser.poll() is None:
                        # Chrome puede dejar el proceso abierto aunque la pestaña ya haya informado el resultado.
                        terminated = True
                        browser.terminate()
                        try:
                            browser.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            browser.kill()
                            browser.wait(timeout=5)
                log.seek(0)
                details = log.read()[-2000:]
            self.assertTrue(received and reported, "El navegador no informó del resultado.\n" + details)
            if not terminated:
                self.assertEqual(browser.returncode, 0, details)
            status, message = reported[-1]
            self.assertEqual(status, "passed", message + "\n" + details)
            return
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout)
        self.assertEqual(result.returncode, 0, result.stderr)
        outcome = re.search(r'<output id="result" data-status="([^"]+)">(.*?)</output>', result.stdout, re.DOTALL)
        self.assertIsNotNone(outcome, result.stdout[:2000] + "\n" + result.stderr[-2000:])
        self.assertEqual(outcome.group(1), "passed", html.unescape(outcome.group(2)) + "\n" + result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()

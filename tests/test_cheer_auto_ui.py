import html
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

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
        with patch.object(localtube, "FFMPEG", None), patch.dict(localtube.playback_clients, clear=True):
            self.run_browser("feature_pages_browser.html")

    def run_browser(self, fixture_name):
        test_html = Path(__file__).with_name(fixture_name).read_bytes()
        index_html = (localtube.UI_DIR / "index.html").read_bytes()
        marker = b'<script type="module" src="/app.js"></script>'
        self.assertIn(marker, index_html)
        index_html = index_html.replace(marker, b'<script src="/__mock_media.js"></script>' + marker)

        class FixtureHandler(localtube.Handler):
            def _get(self):
                path = urlparse(self.path).path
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
            "--virtual-time-budget=95000", "--dump-dom", url,
        ]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        outcome = re.search(r'<output id="result" data-status="([^"]+)">(.*?)</output>', result.stdout, re.DOTALL)
        self.assertIsNotNone(outcome, result.stdout[:2000] + "\n" + result.stderr[-2000:])
        self.assertEqual(outcome.group(1), "passed", html.unescape(outcome.group(2)) + "\n" + result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()

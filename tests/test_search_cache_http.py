import gzip
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import localtube


class SearchAndHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.object(localtube, "UI_DIR", self.root / "ui"),
            patch.object(localtube._local, "conn", None, create=True),
            patch.dict(localtube.status),
            patch.dict(localtube.recency),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.conn = localtube.db()
        self.addCleanup(self.conn.close)

    def test_search_uses_substring_index_and_tracks_channel_aliases(self):
        self.conn.execute(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime) "
            "VALUES('video-1','C:/media/a.mp4','Primary','Lovely fragments','lovely fragments',1,1)")
        self.conn.execute(
            "INSERT INTO video_channels(video_id,channel) VALUES('video-1','Alias Channel')")
        self.conn.commit()

        self.assertEqual(localtube.list_videos({"q": "gments"})["items"][0]["id"], "video-1")
        self.assertEqual(localtube.list_videos({"q": "alias"})["items"][0]["id"], "video-1")
        self.assertEqual(localtube.suggest("gments")[-1], "Lovely fragments")
        self.assertEqual(localtube.list_videos({"q": "lovely", "ids": "1"})["items"], ["video-1"])

        self.conn.execute("UPDATE videos SET title='New recording', title_l='new recording' WHERE id='video-1'")
        self.conn.commit()
        self.assertEqual(localtube.list_videos({"q": "gments"})["total"], 0)
        self.assertEqual(localtube.list_videos({"q": "cording"})["total"], 1)

    def test_schema_migrations_are_versioned_and_repeatable(self):
        self.assertEqual(self.conn.execute("PRAGMA user_version").fetchone()[0], 5)
        localtube.init_db()
        self.assertEqual(self.conn.execute("PRAGMA user_version").fetchone()[0], 5)

    def test_duplicate_view_is_cached_and_invalidated_after_dismissal(self):
        first_path = self.root / "one.jpg"
        second_path = self.root / "two.jpg"
        first_path.write_bytes(b"one")
        second_path.write_bytes(b"two")
        groups = [{
            "match": "fotos idénticas",
            "size": 6,
            "files": [
                {"id": "one", "path": str(first_path), "size": 3, "vid": ""},
                {"id": "two", "path": str(second_path), "size": 3, "vid": ""},
            ],
        }]
        with patch.dict(localtube.duplicate_view_cache, {"at": 0, "version": -1, "value": None}), \
                patch.object(localtube, "duplicate_groups", return_value=groups) as duplicate_groups:
            first = localtube.duplicate_groups_view()
            second = localtube.duplicate_groups_view()
            self.assertIs(first, second)
            self.assertEqual(duplicate_groups.call_count, 1)

            localtube.duplicate_dismiss(["one", "two"])
            dismissed = localtube.duplicate_groups_view()
            self.assertEqual(duplicate_groups.call_count, 2)
            self.assertEqual(dismissed[1], 1)
            self.assertEqual(dismissed[0], [])

    def test_static_assets_support_gzip_and_conditional_requests(self):
        ui = self.root / "ui"
        ui.mkdir()
        (ui / "app.js").write_text("const app = 'LocalTube';", encoding="utf-8")
        (ui / "pages").mkdir()
        (ui / "pages" / "example.js").write_text("export const ready = true;", encoding="utf-8")
        (ui / "styles").mkdir()
        (ui / "styles" / "theme.css").write_text("body { color: red; }", encoding="utf-8")
        server = ThreadingHTTPServer(("127.0.0.1", 0), localtube.Handler)
        server.daemon_threads = True
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)

        url = "http://127.0.0.1:%d/app.js" % server.server_address[1]
        request = Request(url, headers={"Accept-Encoding": "gzip"})
        with urlopen(request) as response:
            self.assertEqual(response.headers["Content-Encoding"], "gzip")
            self.assertEqual(gzip.decompress(response.read()), b"const app = 'LocalTube';")
            etag = response.headers["ETag"]

        conditional = Request(url, headers={"Accept-Encoding": "gzip", "If-None-Match": etag})
        with self.assertRaises(HTTPError) as error:
            urlopen(conditional)
        self.assertEqual(error.exception.code, 304)
        error.exception.close()

        base = "http://127.0.0.1:%d" % server.server_address[1]
        for path, ctype, expected in (
            ("/pages/example.js", "application/javascript", b"export const ready = true;"),
            ("/styles/theme.css", "text/css", b"body { color: red; }"),
        ):
            with self.subTest(path=path), urlopen(base + path) as response:
                self.assertTrue(response.headers["Content-Type"].startswith(ctype))
                self.assertEqual(response.read(), expected)

    def test_stats_overview_aggregates_library_and_logs_watch_time(self):
        root = str(self.root / "media")
        self.conn.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            [("v1", root + "/a/TOP clip rwd.mp4", "Alpha", "TOP clip rwd", "top clip rwd", 1000, 1, 30, 1920, 1080),
             ("v2", root + "/b/other.mp4", "Beta", "other", "other", 3000, 1, 600, 1280, 720)])
        self.conn.execute("INSERT INTO hype(video_id,t,ts) VALUES('v1',3,strftime('%s','now'))")
        self.conn.commit()
        with patch.object(localtube, "ROOTS", [root]):
            localtube.handle_post("/api/heat", {"id": "v2", "b": 4})
            localtube.handle_post("/api/heat", {"id": "v2", "b": 5})
            stats = localtube.stats_overview(7)

        totals = stats["totals"]
        self.assertEqual((totals["videos"], totals["size"], totals["unrev"], totals["top"]), (2, 4000, 1, 1))
        self.assertEqual(totals["wsec"], 4)
        self.assertEqual(len(stats["activity"]), 7)
        self.assertEqual(stats["activity"][-1]["sec"], 4)
        self.assertEqual(stats["activity"][-1]["hype"], 1)
        self.assertEqual(sum(h["sec"] for h in stats["hours"]), 4)
        self.assertEqual(stats["top_channels"][0]["name"], "Beta")
        self.assertEqual(stats["storage"], [{"root": root, "size": 4000, "videos": 2}])
        self.assertEqual(dict(stats["resolution"]), {"1080p": 1, "720p": 1})

    def test_stats_logs_likes_per_day_and_channel_table(self):
        self.conn.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            [("v1", "/m/a/x.mp4", "Alpha", "x", "x", 1000, 1, 30, 0, 0),
             ("v2", "/m/b/y.mp4", "Beta", "y", "y", 3000, 1, 600, 0, 0)])
        self.conn.commit()
        localtube.handle_post("/api/like", {"id": "v1", "v": 1})
        localtube.handle_post("/api/like", {"id": "v1", "v": 1})
        localtube.handle_post("/api/like", {"id": "v2", "v": 1})
        localtube.handle_post("/api/like", {"id": "v2", "v": -1})
        localtube.handle_post("/api/like", {"id": "v2", "v": -1})  # dislike: no cambia los likes
        stats = localtube.stats_overview(7)

        self.assertEqual(stats["activity"][-1]["like"], 2)
        self.assertEqual(stats["activity"][-1]["like_ch"], [["Alpha", 2]])
        self.assertEqual(stats["totals"]["likes"], 2)
        self.assertIsNotNone(stats["like_since"])
        ch = {c["name"]: c for c in stats["channels"]}
        self.assertEqual((ch["Alpha"]["likes"], ch["Alpha"]["size"], ch["Alpha"]["videos"]), (2, 1000, 1))
        self.assertEqual((ch["Beta"]["likes"], ch["Beta"]["size"]), (0, 3000))


if __name__ == "__main__":
    unittest.main()

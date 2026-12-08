import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.request import Request, urlopen

import localtube
import test_channel_associations


class SavedPlaylistTests(test_channel_associations.ChannelAssociationsTests):
    def create_playlist(self, name="Mi lista"):
        result = localtube.handle_post("/api/playlists/create", {"name": name})
        self.assertTrue(result["ok"], result)
        return result["id"]

    def detail(self, playlist_id, **query):
        return localtube.saved_playlist({"id": str(playlist_id), **query})

    def add_video(self, playlist_id, video_id):
        return localtube.handle_post("/api/playlists/add-video", {
            "playlist_id": playlist_id, "video_id": video_id,
        })

    def test_create_rename_delete_validation_and_persistence(self):
        for name in (None, 42, "", "  ", "x" * 121, "a\nb"):
            self.assertFalse(localtube.handle_post("/api/playlists/create", {"name": name})["ok"])
        playlist_id = self.create_playlist("  Mi lista  ")
        self.assertEqual(self.detail(playlist_id)["playlist"]["name"], "Mi lista")
        for invalid in (None, True, 0, -1, "x", "9" * 50):
            self.assertFalse(self.detail(invalid)["ok"])
        for query in ({"offset": "-1"}, {"limit": "0"}, {"limit": "101"}, {"limit": "abc"}):
            self.assertFalse(self.detail(playlist_id, **query)["ok"])
        self.assertFalse(localtube.handle_post("/api/playlists/rename", {
            "playlist_id": playlist_id, "name": " ",
        })["ok"])
        result = localtube.handle_post("/api/playlists/rename", {
            "playlist_id": playlist_id, "name": "Renombrada",
        })
        self.assertTrue(result["ok"], result)
        self.c.close()
        localtube._local.conn = None
        self.c = localtube.db()
        self.addCleanup(self.c.close)
        self.assertEqual(localtube.saved_playlists()["items"][0]["name"], "Renombrada")
        self.assertEqual(self.detail(playlist_id)["items"], [])
        self.add_video(playlist_id, self.ids["2jun"])
        self.assertTrue(localtube.handle_post("/api/playlists/delete", {"playlist_id": playlist_id})["ok"])
        self.assertFalse(self.detail(playlist_id)["ok"])
        self.assertIsNotNone(self.c.execute("SELECT id FROM videos WHERE id=?", (self.ids["2jun"],)).fetchone())
        self.assertTrue((self.root / "2jun" / "clip_rwd.mp4").is_file())
        self.assertFalse(localtube.handle_post("/api/playlists/delete", {"playlist_id": playlist_id})["ok"])

    def test_add_remove_and_reorder_preserve_unique_order(self):
        playlist_id = self.create_playlist()
        ids = [self.ids["third"], self.ids["2jun"], self.ids["4mrna"]]
        for video_id in ids:
            self.assertEqual(self.add_video(playlist_id, video_id)["added"], 1)
        self.assertEqual(self.add_video(playlist_id, ids[1])["added"], 0)
        self.assertFalse(self.add_video(playlist_id, "missing")["ok"])
        self.assertFalse(self.add_video(9999, ids[0])["ok"])
        move = lambda video_id, direction: localtube.handle_post("/api/playlists/move", {
            "playlist_id": playlist_id, "video_id": video_id, "direction": direction,
        })
        self.assertFalse(move(ids[0], -1)["ok"])
        self.assertFalse(move(ids[0], -1.0)["ok"])
        self.assertFalse(move("missing", 1)["ok"])
        self.assertTrue(move(ids[2], -1)["ok"])
        expected = [ids[0], ids[2], ids[1]]
        result = self.detail(playlist_id)
        self.assertEqual([item["id"] for item in result["items"]], expected)
        self.assertEqual([item["video"]["id"] for item in result["items"]], expected)
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], expected)
        self.assertTrue(localtube.handle_post("/api/playlists/remove", {
            "playlist_id": playlist_id, "video_id": ids[2],
        })["ok"])
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], [ids[0], ids[1]])
        self.assertFalse(localtube.handle_post("/api/playlists/remove", {
            "playlist_id": playlist_id, "video_id": ids[2],
        })["ok"])

    def test_channel_snapshot_includes_associations_and_deduplicates(self):
        self.associate(["4mrna"])
        playlist_id = self.create_playlist()
        self.add_video(playlist_id, self.ids["2jun"])
        result = localtube.handle_post("/api/playlists/add-channel", {
            "playlist_id": playlist_id, "channel": "4mrna",
        })
        self.assertEqual((result["ok"], result["added"], result["total"]), (True, 1, 2))
        self.assertEqual(self.detail(playlist_id, ids="1")["items"],
                         [self.ids["2jun"], self.ids["4mrna"]])
        self.assertEqual(localtube.handle_post("/api/playlists/add-channel", {
            "playlist_id": playlist_id, "channel": "4mrna",
        })["added"], 0)
        self.assertFalse(localtube.handle_post("/api/playlists/add-channel", {
            "playlist_id": playlist_id, "channel": "missing",
        })["ok"])
        self.c.execute(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime) VALUES(?,?,?,?,?,1,1)",
            ("future", str(self.root / "4mrna" / "future.mp4"), "4mrna", "future", "future"),
        )
        self.c.commit()
        self.assertNotIn("future", self.detail(playlist_id, ids="1")["items"])
        self.assertEqual(localtube.handle_post("/api/playlists/add-channel", {
            "playlist_id": playlist_id, "channel": "4mrna",
        })["added"], 1)

    def test_large_channel_and_pagination_are_complete(self):
        self.associate(["4mrna"])
        self.c.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime) VALUES(?,?,?,?,?,1,1)",
            (("bulk-%05d" % i, str(self.root / ("bulk-%05d.mp4" % i)), "4mrna", "clip", "clip")
             for i in range(10003)),
        )
        self.c.commit()
        playlist_id = self.create_playlist()
        result = localtube.handle_post("/api/playlists/add-channel", {
            "playlist_id": playlist_id, "channel": "4mrna",
        })
        self.assertEqual((result["added"], result["total"]), (10005, 10005))
        first = self.detail(playlist_id, ids="1", limit="10000")
        second = self.detail(playlist_id, ids="1", offset="10000", limit="10000")
        ids = first["items"] + second["items"]
        self.assertEqual(len(ids), 10005)
        self.assertEqual(len(set(ids)), 10005)
        self.assertIn(self.ids["2jun"], ids)
        self.assertIn(self.ids["4mrna"], ids)
        self.assertEqual(first["playlist"], second["playlist"])
        cards = self.detail(playlist_id, offset="9999", limit="6")["items"]
        self.assertEqual([item["id"] for item in cards], ids[9999:])

    def test_unavailable_entries_survive_scan_and_can_be_removed(self):
        playlist_id = self.create_playlist()
        video_id = self.ids["2jun"]
        self.add_video(playlist_id, video_id)
        path = self.root / "2jun" / "clip_rwd.mp4"
        initial_revision = self.detail(playlist_id)["playlist"]["revision"]
        path.unlink()
        localtube.scan()
        detail = self.detail(playlist_id)
        self.assertEqual((detail["playlist"]["count"], detail["playlist"]["available"]), (1, 0))
        self.assertGreater(detail["playlist"]["revision"], initial_revision)
        self.assertEqual(detail["items"], [{"id": video_id, "video": None}])
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], [])
        missing_revision = detail["playlist"]["revision"]
        path.write_bytes(b"fixture")
        localtube.scan()
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], [video_id])
        self.assertGreater(self.detail(playlist_id)["playlist"]["revision"], missing_revision)
        path.unlink()
        localtube.scan()
        self.assertTrue(localtube.handle_post("/api/playlists/remove", {
            "playlist_id": playlist_id, "video_id": video_id,
        })["ok"])
        self.assertEqual(self.detail(playlist_id)["playlist"]["count"], 0)

    def test_rename_move_and_external_scan_keep_membership(self):
        playlist_id = self.create_playlist()
        self.add_video(playlist_id, self.ids["2jun"])
        self.add_video(playlist_id, self.ids["4mrna"])
        result = localtube.handle_post("/api/rename", {"id": self.ids["2jun"], "name": "renamed_rwd"})
        self.assertTrue(result["ok"], result)
        renamed = result["new_id"]
        second = self.create_playlist("Otra")
        self.assertTrue(self.add_video(second, self.ids["2jun"])["ok"])
        self.assertEqual(self.detail(second, ids="1")["items"], [renamed])
        result = localtube.handle_post("/api/move", {"id": renamed, "ri": 0, "rel": "third"})
        self.assertTrue(result["ok"], result)
        moved = result["new_id"]
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], [moved, self.ids["4mrna"]])
        path = self.root / "third" / "renamed_rwd.mp4"
        self.c.execute("UPDATE videos SET mtime=? WHERE id=?", (path.stat().st_mtime, moved))
        self.c.commit()
        target = self.root / "2jun" / "external_rwd.mp4"
        path.rename(target)
        localtube.scan()
        new_id = localtube.vid_id(str(target))
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], [new_id, self.ids["4mrna"]])
        self.assertGreaterEqual(self.detail(playlist_id)["playlist"]["revision"], 5)

    def test_delete_and_duplicate_merge_update_membership(self):
        playlist_id = self.create_playlist()
        source, middle, target = self.ids["2jun"], self.ids["third"], self.ids["4mrna"]
        for video_id in (source, middle, target):
            self.add_video(playlist_id, video_id)
        with patch.object(localtube, "to_recycle_bin"):
            result = localtube.handle_post("/api/delete", {"id": source, "transfer_to": target})
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], [target, middle])
        with patch.object(localtube, "to_recycle_bin"):
            result = localtube.handle_post("/api/delete", {"id": target})
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.detail(playlist_id, ids="1")["items"], [middle])

    def test_http_and_concurrent_additions(self):
        class FixtureHandler(localtube.Handler):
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
        base = "http://127.0.0.1:%d" % server.server_address[1]

        def request(path, body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            with urlopen(Request(base + path, data=data, headers={"Content-Type": "application/json"})) as response:
                return json.load(response)

        playlist_id = request("/api/playlists/create", {"name": "Concurrente"})["id"]
        video_ids = list(self.ids.values()) * 4
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda video_id: request("/api/playlists/add-video", {
                "playlist_id": playlist_id, "video_id": video_id,
            }), video_ids))
        self.assertTrue(all(result["ok"] for result in results))
        self.assertEqual(sum(result["added"] for result in results), len(self.ids))
        detail = request("/api/playlist?id=%s&ids=1" % playlist_id)
        self.assertEqual(set(detail["items"]), set(self.ids.values()))
        self.assertEqual(len(detail["items"]), len(self.ids))
        self.assertEqual(request("/api/playlists")["items"][0]["available"], len(self.ids))
        positions = [row["position"] for row in self.c.execute(
            "SELECT position FROM playlist_items WHERE playlist_id=? ORDER BY position", (playlist_id,))]
        self.assertEqual(positions, list(range(len(self.ids))))


if __name__ == "__main__":
    import unittest
    unittest.main()

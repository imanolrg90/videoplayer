import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class ChannelAssociationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube, "ROOTS", [str(self.root)]),
            patch.object(localtube._local, "conn", None, create=True),
            patch.dict(localtube._best_cache, at=0, scores={}, parts={}),
            patch.dict(localtube.recency),
            patch.dict(localtube.status),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)
        self.ids = {}
        for channel in ("2jun", "4mrna", "third"):
            folder = self.root / channel
            folder.mkdir()
            path = folder / "clip_rwd.mp4"
            path.write_bytes(b"fixture")
            vid = localtube.vid_id(str(path))
            self.ids[channel] = vid
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
                "VALUES(?,?,?,?,?,?,?,120,1920,1080)",
                (vid, str(path), channel, "clip rwd", "clip rwd", 7, 1),
            )
        self.c.commit()

    def associate(self, channels=None):
        return localtube.handle_post("/api/video-channels", {
            "id": self.ids["2jun"], "channels": ["4mrna", "third"] if channels is None else channels,
        })

    def test_multiple_channels_share_one_video_and_file(self):
        original = dict(self.c.execute("SELECT * FROM videos WHERE id=?", (self.ids["2jun"],)).fetchone())
        result = self.associate()
        self.assertTrue(result["ok"])
        self.assertEqual(result["associated"], ["4mrna", "third"])
        for channel in self.ids:
            listing = localtube.list_videos({"channel": channel})
            self.assertEqual(sum(v["id"] == self.ids["2jun"] for v in listing["items"]), 1)
        self.assertEqual(localtube.list_videos({})["total"], 3)
        self.assertEqual(dict(self.c.execute("SELECT * FROM videos WHERE id=?", (self.ids["2jun"],)).fetchone()), original)
        self.assertEqual(Path(original["path"]).read_bytes(), b"fixture")
        self.assertEqual(localtube.video_detail(self.ids["2jun"], "0")["associated_channels"],
                         ["4mrna", "third"])

    def test_channel_counts_and_statistics_include_associated_videos_once(self):
        vid = self.ids["2jun"]
        self.c.execute("INSERT INTO state(video_id,views,liked) VALUES(?,5,3)", (vid,))
        self.c.execute("INSERT INTO heat(video_id,b,n) VALUES(?,0,9)", (vid,))
        self.c.execute("INSERT INTO hype(video_id,t) VALUES(?,4)", (vid,))
        self.c.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'great',0)")
        self.c.execute("INSERT INTO cheers(video_id,t,type) VALUES(?,3,1)", (vid,))
        self.c.commit()
        self.associate(["2jun", "4mrna", "4mrna"])
        channels = {c["name"]: c for c in localtube.channels_info()}
        self.assertEqual(channels["2jun"]["count"], 1)
        self.assertEqual(channels["4mrna"]["count"], 2)
        for name in ("2jun", "4mrna"):
            self.assertEqual(channels[name]["likes"], 3)
            self.assertEqual(channels[name]["views"], 5)
            self.assertEqual(channels[name]["wsec"], 18)
            self.assertEqual(channels[name]["hypes"], 1)
            self.assertEqual(channels[name]["cheers"], 1)
            self.assertEqual(channels[name]["top_cheer"], "great")

    def test_all_videos_can_include_hidden_channels_for_total_count(self):
        self.c.execute("INSERT INTO hidden(channel) VALUES('2jun')")
        self.c.commit()

        self.assertEqual(localtube.list_videos({"list": "all"})["total"], 2)
        self.assertEqual(
            localtube.list_videos({"list": "all", "include_hidden": "1"})["total"],
            3,
        )

    def test_channel_top_three_cheers(self):
        vid = self.ids["2jun"]
        for i, name in enumerate(["a", "b", "c", "d"], 1):
            self.c.execute("INSERT INTO cheer_types(id,name,pos,color) VALUES(?,?,?,?)", (i, name, i, "#123456"))
        for type_id, n in ((1, 1), (2, 4), (3, 2), (4, 3)):
            self.c.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,1,?)", [(vid, type_id)] * n)
        self.c.commit()
        top = {c["name"]: c for c in localtube.channels_info()}["2jun"]["top_cheers"]
        self.assertEqual([(t["name"], t["count"]) for t in top], [("b", 4), ("d", 3), ("c", 2)])
        self.assertEqual(top[0]["color"], "#123456")

    def test_edit_remove_validation_and_persistence(self):
        self.associate()
        self.assertFalse(self.associate(["missing"])["ok"])
        self.assertFalse(self.associate("4mrna")["ok"])
        self.assertFalse(self.associate([None])["ok"])
        self.assertFalse(localtube.save_video_channels("missing", [])["ok"])
        self.assertEqual(localtube.video_channel_associations(self.ids["2jun"])["associated"],
                         ["4mrna", "third"])
        self.c.close()
        localtube._local.conn = None
        self.c = localtube.db()
        self.addCleanup(self.c.close)
        self.assertEqual(localtube.video_channel_associations(self.ids["2jun"])["associated"],
                         ["4mrna", "third"])
        self.associate([])
        self.assertEqual(localtube.list_videos({"channel": "4mrna"})["total"], 1)

    def test_delete_recommendations_use_low_watch_time_and_explicit_dislike(self):
        disliked, short, boundary, completed, engaged = (
            self.ids["2jun"], self.ids["4mrna"], self.ids["third"], "completed", "engaged"
        )
        self.c.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
            "VALUES(?,?,?,?,?,?,?,120,1920,1080)",
            [
                (completed, str(self.root / "completed.mp4"), "4mrna", "completed", "completed", 7, 1),
                (engaged, str(self.root / "engaged.mp4"), "4mrna", "engaged", "engaged", 7, 1),
            ],
        )
        self.c.executemany(
            "INSERT INTO state(video_id,views,liked,completed) VALUES(?,?,?,?)",
            [
                (disliked, 1, -1, 0), (short, 2, 0, 0), (boundary, 1, 0, 0),
                (completed, 1, 0, 1), (engaged, 1, 0, 0),
            ],
        )
        self.c.executemany(
            "INSERT INTO heat(video_id,b,n) VALUES(?,0,?)",
            [(short, 4), (boundary, 6), (completed, 1), (engaged, 1)],
        )
        self.c.execute("INSERT INTO hype(video_id,t) VALUES(?,0)", (engaged,))
        self.c.commit()

        result = localtube.list_videos({"list": "delete-recommended"})
        self.assertEqual([item["id"] for item in result["items"]], [disliked, short])
        self.assertEqual(result["items"][0]["delete_reason"], "Marcado con «No me gusta»")
        self.assertEqual(result["items"][1]["delete_reason"], "Visto muy poco: 8 s de 120 s (7%)")
        self.assertEqual(
            localtube.list_videos({"list": "delete-recommended", "ids": "1"})["items"],
            [disliked, short],
        )

    def test_filtered_list_combines_numeric_ranges_and_cheer_type_modes(self):
        first, second, third = self.ids.values()
        self.c.executemany(
            "INSERT INTO cheer_types(id,name,pos) VALUES(?,?,?)",
            [(1, "Uno", 0), (2, "Dos", 1)],
        )
        now = localtube.time.time()
        self.c.executemany(
            "INSERT INTO state(video_id,views,bits,progress,last_watched) VALUES(?,?,?,?,?)",
            [(first, 5, 4, 15, now), (second, 2, 1, 30, now), (third, 0, 5, 0, now)],
        )
        self.c.executemany(
            "INSERT INTO heat(video_id,b,n) VALUES(?,0,?)",
            [(first, 30), (second, 8), (third, 20)],
        )
        self.c.executemany(
            "INSERT INTO cheers(video_id,t,type) VALUES(?,1,?)",
            [(first, 1), (first, 2), (second, 1), (third, 2)],
        )
        self.c.commit()

        result = localtube.list_videos({
            "list": "filtered", "f_views_min": "3", "f_watch_min": "30",
            "f_bits_max": "4", "f_progress_min": "15", "f_progress_max": "15",
            "f_cheer_types": "1,2", "f_cheer_mode": "all",
        })
        self.assertEqual(result["total"], 1)
        self.assertEqual([item["id"] for item in result["items"]], [first])

        any_result = localtube.list_videos({
            "list": "filtered", "f_cheer_types": "1,2", "f_cheer_mode": "any", "ids": "1",
        })
        self.assertEqual(set(any_result["items"]), {first, second, third})
        invalid = localtube.list_videos({
            "list": "filtered", "f_views_min": "5", "f_views_max": "2",
        })
        self.assertEqual(invalid["total"], 0)
        self.assertIn("mínimo", invalid["error"])

    def test_subscriptions_and_search_do_not_duplicate_videos(self):
        self.associate()
        self.c.executemany("INSERT INTO subs(channel,ts) VALUES(?,1)", [("4mrna",), ("third",)])
        self.c.commit()
        listing = localtube.list_videos({"list": "subs"})
        self.assertEqual(listing["total"], 3)
        self.assertEqual(sum(v["id"] == self.ids["2jun"] for v in listing["items"]), 1)
        self.assertEqual(localtube.list_videos({"q": "4mrna"})["total"], 2)

    def test_scan_keeps_associations_and_primary_channel(self):
        self.associate()
        localtube.scan()
        result = localtube.video_channel_associations(self.ids["2jun"])
        self.assertEqual(result["primary"], "2jun")
        self.assertEqual(result["associated"], ["4mrna", "third"])
        self.assertEqual(localtube.list_videos({"channel": "4mrna"})["total"], 2)

    def test_rename_and_move_preserve_associations(self):
        self.associate()
        result = localtube.handle_post("/api/rename", {"id": self.ids["2jun"], "name": "renamed_rwd"})
        self.assertTrue(result["ok"], result)
        renamed_id = result["new_id"]
        self.assertEqual(localtube.video_channel_associations(renamed_id)["associated"], ["4mrna", "third"])
        result = localtube.handle_post("/api/move", {"id": renamed_id, "ri": 0, "rel": "third"})
        self.assertTrue(result["ok"], result)
        moved = localtube.video_channel_associations(result["new_id"])
        self.assertEqual(moved["primary"], "third")
        self.assertEqual(moved["associated"], ["4mrna"])
        self.assertEqual(localtube.list_videos({"channel": "third"})["total"], 2)
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM video_channels WHERE video_id=?", (renamed_id,)).fetchone()[0], 0)

    def test_delete_cleans_associations_and_duplicate_merge_preserves_them(self):
        self.associate(["third"])
        with patch.object(localtube, "to_recycle_bin"):
            result = localtube.handle_post("/api/delete", {
                "id": self.ids["2jun"], "transfer_to": self.ids["4mrna"],
            })
        self.assertTrue(result["ok"], result)
        self.assertEqual(localtube.video_channel_associations(self.ids["4mrna"])["associated"], ["third"])
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM video_channels WHERE video_id=?", (self.ids["2jun"],)).fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()

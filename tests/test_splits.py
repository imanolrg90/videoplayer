import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class SplitsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for item in (
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube, "ROOTS", [str(self.root)]),
            patch.object(localtube._local, "conn", None, create=True),
            patch.dict(localtube.recency),
            patch.dict(localtube.status),
        ):
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)
        self.folder = self.root / "tnsnames" / "clips"
        self.folder.mkdir(parents=True)

    def add_video(self, name, duration):
        path = self.folder / name
        path.write_bytes(b"video")
        self.c.execute(
            "INSERT INTO videos(id,path,channel,title,title_l,duration) VALUES(?,?,'tnsnames',?,?,?)",
            (localtube.vid_id(str(path)), str(path), name, name, duration),
        )
        self.c.commit()
        return path

    def test_durations_include_exact_boundary_and_do_not_probe_indexed_videos(self):
        self.add_video("short.mp4", 9.9)
        self.add_video("boundary.mp4", 10)
        self.add_video("long.mp4", 10.001)
        (self.folder / "photo.jpg").write_bytes(b"photo")
        with patch.object(localtube, "probe") as probe:
            items = localtube.split_media(["clips"], durations=True)
            probe.assert_not_called()
        durations = {Path(item["u"]).name: item.get("duration") for item in items}
        self.assertEqual(durations, {
            "short.mp4": 9.9, "boundary.mp4": 10, "long.mp4": 10.001, "photo.jpg": None,
        })

    def test_unknown_durations_are_probed_only_when_requested(self):
        self.add_video("unknown.mp4", None)
        with patch.object(localtube, "probe", return_value=(10, 1920, 1080)) as probe:
            self.assertNotIn("duration", localtube.split_media(["clips"])[0])
            probe.assert_not_called()
            self.assertEqual(localtube.split_media(["clips"], durations=True)[0]["duration"], 10)
            probe.assert_called_once()
            self.assertEqual(localtube.split_media(["clips"], durations=True)[0]["duration"], 10)
            probe.assert_called_once()
        self.c.execute("DELETE FROM videos")
        self.c.commit()
        (self.folder / "unknown.mp4").unlink()
        self.add_video("broken.mp4", None)
        with patch.object(localtube, "probe", return_value=None):
            self.assertIsNone(localtube.split_media(["clips"], durations=True)[0]["duration"])

    def test_listing_cache_picks_up_new_and_renamed_files(self):
        (self.folder / "a.jpg").write_bytes(b"x")
        names = lambda: sorted(Path(i["u"]).name for i in localtube.split_media(["clips"]))
        self.assertEqual(names(), ["a.jpg"])
        sub = self.folder / "sub"
        sub.mkdir()
        (sub / "b.mp4").write_bytes(b"x")
        self.assertEqual(names(), ["a.jpg", "b.mp4"])
        u = next(i["u"] for i in localtube.split_media(["clips"]) if i["u"].endswith("a.jpg"))
        self.assertTrue(localtube.split_file({"u": u, "action": "top"})["ok"])
        self.assertEqual(names(), ["TOP%20a.jpg", "b.mp4"])

    def test_like_toggles_keeps_date_across_rename(self):
        (self.folder / "a.jpg").write_bytes(b"x")
        u = localtube.split_media(["clips"])[0]["u"]
        with patch.object(localtube.time, "time", return_value=1790000000.0):
            r = localtube.split_file({"u": u, "action": "like"})
        self.assertEqual(r, {"ok": True, "like": 1790000000.0})
        u = localtube.split_file({"u": u, "action": "top"})["u"]
        self.assertEqual(localtube.split_media(["clips"])[0]["like"], 1790000000.0)
        self.assertEqual(localtube.split_file({"u": u, "action": "like"}), {"ok": True, "like": None})
        self.assertNotIn("like", localtube.split_media(["clips"])[0])

    def test_split_media_marks_liked_files_for_configurator_filters(self):
        path = self.folder / "liked.jpg"
        path.write_bytes(b"photo")
        self.c.execute("INSERT INTO smlikes(path,ts) VALUES(?,?)", (str(path).lower(), 123.0))
        self.c.commit()

        items = localtube.split_media(["clips"])

        self.assertEqual(items[0]["like"], 123.0)

    def test_deleting_split_duplicate_transfers_marks_and_history_to_survivor(self):
        source = self.folder / "TOP HYPE source_rwd.mp4"
        target = self.folder / "target.mp4"
        source.write_bytes(b"same video")
        target.write_bytes(b"same video")
        source_id, target_id = localtube.vid_id(str(source)), localtube.vid_id(str(target))
        for video_id, path in ((source_id, source), (target_id, target)):
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,duration,size,mtime) "
                "VALUES(?,?,'clips',?,?,10,?,?)",
                (video_id, str(path), path.stem, path.stem.lower(), path.stat().st_size, path.stat().st_mtime),
            )
            st = path.stat()
            self.c.execute(
                "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,dhash,checked_at,vhashes) "
                "VALUES(?,?,'video',?,?,'same','','1','[]')",
                (localtube._duplicate_file_id(str(path)), str(path), st.st_size, st.st_mtime),
            )
        self.c.execute("INSERT INTO state(video_id,views,liked,bits) VALUES(?,?,?,?)",
                       (source_id, 4, 1, 3))
        self.c.execute("INSERT INTO state(video_id,views,liked,bits) VALUES(?,?,?,?)",
                       (target_id, 2, 0, 1))
        self.c.execute("INSERT INTO hype(video_id,t,ts) VALUES(?,?,?)", (source_id, 5, 10))
        self.c.execute("INSERT INTO smviews(path,views) VALUES(?,?)", (str(source).lower(), 4))
        self.c.execute("INSERT INTO smviews(path,views) VALUES(?,?)", (str(target).lower(), 2))
        self.c.execute("INSERT INTO smlikes(path,ts) VALUES(?,?)", (str(source).lower(), 100))
        self.c.execute("INSERT INTO smlikes(path,ts) VALUES(?,?)", (str(target).lower(), 200))
        self.c.commit()
        localtube._invalidate_duplicate_groups()
        source_url = next(item["u"] for item in localtube.split_media(["clips"])
                          if item["u"].endswith("TOP%20HYPE%20source_rwd.mp4"))

        with patch.object(localtube, "_ensure_video_fragments"), \
                patch.object(localtube, "to_recycle_bin", side_effect=lambda path: Path(path).unlink()):
            result = localtube.split_file({"u": source_url, "action": "delete"})

        self.assertTrue(result["ok"], result)
        self.assertTrue(result["transferred"])
        self.assertFalse(source.exists())
        survivor = self.c.execute("SELECT id,path FROM videos WHERE id<>?", (source_id,)).fetchone()
        self.assertEqual(Path(survivor["path"]).name, "TOP HYPE target_rwd.mp4")
        self.assertEqual(tuple(self.c.execute(
            "SELECT views,liked,bits FROM state WHERE video_id=?", (survivor["id"],)).fetchone()),
            (6, 1, 4))
        self.assertEqual(self.c.execute(
            "SELECT COUNT(*) FROM hype WHERE video_id=?", (survivor["id"],)).fetchone()[0], 1)
        target_key = str(Path(survivor["path"]).resolve()).lower()
        self.assertEqual(self.c.execute(
            "SELECT views FROM smviews WHERE path=?", (target_key,)).fetchone()[0], 6)
        self.assertEqual(self.c.execute(
            "SELECT ts FROM smlikes WHERE path=?", (target_key,)).fetchone()[0], 200)
        self.assertIsNone(self.c.execute(
            "SELECT path FROM smlikes WHERE path=?", (str(source).lower(),)).fetchone())

    def test_deleting_split_duplicate_photo_transfers_split_marks(self):
        source = self.folder / "TOP HYPE source_rwd.jpg"
        target = self.folder / "target.jpg"
        source.write_bytes(b"same photo")
        target.write_bytes(b"same photo")
        for path in (source, target):
            st = path.stat()
            self.c.execute(
                "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,dhash,checked_at,vhashes) "
                "VALUES(?,?,'foto',?,?,'same','0000000000000000',1,'[]')",
                (localtube._duplicate_file_id(str(path)), str(path), st.st_size, st.st_mtime),
            )
        self.c.execute("INSERT INTO smviews(path,views) VALUES(?,?)", (str(source).lower(), 3))
        self.c.execute("INSERT INTO smlikes(path,ts) VALUES(?,?)", (str(source).lower(), 100))
        self.c.commit()
        localtube._invalidate_duplicate_groups()
        source_url = next(item["u"] for item in localtube.split_media(["clips"])
                          if item["u"].endswith("TOP%20HYPE%20source_rwd.jpg"))

        with patch.object(localtube, "to_recycle_bin", side_effect=lambda path: Path(path).unlink()):
            result = localtube.split_file({"u": source_url, "action": "delete"})

        self.assertTrue(result["ok"], result)
        self.assertTrue(result["transferred"])
        self.assertFalse(source.exists())
        survivor = self.folder / "TOP HYPE target_rwd.jpg"
        self.assertTrue(survivor.is_file())
        target_key = str(survivor.resolve()).lower()
        self.assertEqual(self.c.execute(
            "SELECT views FROM smviews WHERE path=?", (target_key,)).fetchone()[0], 3)
        self.assertEqual(self.c.execute(
            "SELECT ts FROM smlikes WHERE path=?", (target_key,)).fetchone()[0], 100)
        self.assertIsNone(self.c.execute(
            "SELECT path FROM smlikes WHERE path=?", (str(source).lower(),)).fetchone())

    def test_short_video_setting_is_saved_and_defaults_to_included(self):
        body = {"n": 3, "cells": [["clips"], ["clips"], ["clips"]], "short": [False, True, False],
                "long": [True, False, True], "any": [True, "x", False],
                "like": ["only", "no", "invalid"]}
        self.assertTrue(localtube.handle_post("/api/splits_cfg", body)["ok"])
        self.assertEqual(localtube.split_config()["short"], [False, True, False])
        self.assertEqual(localtube.split_config()["long"], [True, False, True])
        self.assertEqual(localtube.split_config()["any"], [True, False, False])
        self.assertEqual(localtube.split_config()["like"], ["only", "no", ""])
        body.pop("short")
        body.pop("long")
        body.pop("any")
        body.pop("like")
        self.assertTrue(localtube.handle_post("/api/splits_cfg", body)["ok"])
        self.assertEqual(localtube.split_config()["short"], [])
        self.assertEqual(localtube.split_config()["long"], [])
        self.assertEqual(localtube.split_config()["any"], [])
        self.assertEqual(localtube.split_config()["like"], [])


if __name__ == "__main__":
    unittest.main()

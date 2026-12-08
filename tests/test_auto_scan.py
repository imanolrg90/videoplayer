import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class AutoScanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.lib = base / "lib"
        self.lib.mkdir()
        self.patches = [
            patch.object(localtube, "DATA_DIR", base),
            patch.object(localtube, "THUMB_DIR", base / "thumbs"),
            patch.object(localtube, "DB_PATH", base / "test.db"),
            patch.object(localtube, "ROOTS", [str(self.lib)]),
            patch.object(localtube._local, "conn", None, create=True),
            patch.dict(localtube._best_cache, at=0, scores={}, parts={}),
            patch.dict(localtube.recency),
            patch.dict(localtube.status),
            patch.dict(localtube.moved_ids, clear=True),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        (base / "thumbs").mkdir()
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)

    def video(self, rel, data=b"video-bytes"):
        path = self.lib / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def ids(self):
        return {r["path"]: r["id"] for r in self.c.execute("SELECT id, path FROM videos")}

    def test_new_video_is_detected_on_next_scan(self):
        self.video("chan/a.mp4")
        self.assertTrue(localtube.scan())
        version = localtube.status["library_version"]
        self.assertFalse(localtube.scan())
        self.assertEqual(localtube.status["library_version"], version)

        new = self.video("chan/b.mp4", b"other")
        self.assertTrue(localtube.scan())
        self.assertIn(str(new), self.ids())
        self.assertEqual(localtube.status["last_changes"]["added"], 1)

    def test_non_browser_formats_are_indexed_and_transcoded(self):
        paths = [self.video("chan/video" + ext) for ext in (".vid", ".mkv", ".flv", ".vob")]
        self.assertTrue(localtube.scan())

        for path in paths:
            with self.subTest(extension=path.suffix):
                video = localtube.video_detail(localtube.vid_id(str(path)), "0")["video"]
                self.assertTrue(video["transcode"])

    def test_moved_video_keeps_history_and_old_id_resolves(self):
        src = self.video("chan/a.mp4")
        localtube.scan()
        old = localtube.vid_id(str(src))
        localtube.handle_post("/api/bits", {"id": old})
        self.c.execute("UPDATE state SET liked=1, views=4 WHERE video_id=?", (old,))
        self.c.execute("INSERT INTO cheers(video_id,t,ts) VALUES(?,5,1)", (old,))
        self.c.execute("INSERT INTO hype(video_id,t,ts) VALUES(?,6,1)", (old,))
        self.c.execute("UPDATE videos SET duration=99 WHERE id=?", (old,))
        self.c.commit()
        (localtube.THUMB_DIR / (old + ".jpg")).write_bytes(b"jpg")

        dest = self.lib / "other" / "renamed.mp4"
        dest.parent.mkdir()
        os.replace(src, dest)
        self.assertTrue(localtube.scan())

        new = localtube.vid_id(str(dest))
        row = self.c.execute(localtube.BASE_SELECT + "WHERE v.id=?", (new,)).fetchone()
        self.assertEqual(row["channel"], "other")
        self.assertEqual((row["views"], row["liked"], row["bits"], row["duration"]), (4, 1, 1, 99))
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM cheers WHERE video_id=?", (new,)).fetchone()[0], 1)
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM hype WHERE video_id=?", (new,)).fetchone()[0], 1)
        self.assertIsNone(self.c.execute("SELECT 1 FROM videos WHERE id=?", (old,)).fetchone())
        self.assertIsNone(self.c.execute("SELECT 1 FROM state WHERE video_id=?", (old,)).fetchone())
        self.assertTrue((localtube.THUMB_DIR / (new + ".jpg")).exists())
        self.assertEqual(localtube.status["last_changes"]["moved"], 1)
        self.assertEqual(localtube.resolve_vid(old), new)
        self.assertEqual(localtube.video_detail(old, "0")["video"]["id"], new)

    def test_removed_video_disappears(self):
        src = self.video("chan/a.mp4")
        localtube.scan()
        src.unlink()
        self.assertTrue(localtube.scan())
        self.assertEqual(self.ids(), {})
        self.assertEqual(localtube.status["last_changes"]["removed"], 1)
    def test_unreadable_folder_does_not_drop_its_videos(self):
        self.video("chan/a.mp4")
        localtube.scan()
        real = os.scandir

        def flaky(path):
            if os.path.basename(str(path)) == "chan":
                raise PermissionError("busy")
            return real(path)

        with patch.object(localtube.os, "scandir", flaky):
            self.assertFalse(localtube.scan())
        self.assertEqual(len(self.ids()), 1)


if __name__ == "__main__":
    unittest.main()

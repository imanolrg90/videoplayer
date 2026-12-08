import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class AutomaticDuplicateVideoTests(unittest.TestCase):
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
            patch.object(localtube, "FFMPEG", ""),
            patch.object(localtube, "_wait_until_idle"),
            patch.object(localtube, "is_video_playing", return_value=False),
            patch.dict(localtube.status, {"duplicate_error": ""}),
        ):
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)

    def add_video(self, name, content, mtime, indexed=True):
        path = self.root / name
        path.write_bytes(content)
        os.utime(path, (mtime, mtime))
        video_id = localtube.vid_id(str(path))
        if indexed:
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l) VALUES(?,?,'canal',?,?)",
                (video_id, str(path), name, name.lower()))
        return path, video_id

    def test_scan_merges_identical_videos_into_oldest_including_renames(self):
        kept, kept_id = self.add_video("kept.mp4", b"identical", 100)
        first, first_id = self.add_video("TOP first.mp4", b"identical", 200)
        second, second_id = self.add_video("second.mp4", b"identical", 300, indexed=False)
        different, _ = self.add_video("different.mp4", b"different", 400)
        for video_id, views in ((kept_id, 2), (first_id, 4), (second_id, 3)):
            self.c.execute("INSERT INTO state(video_id,views,bits,liked) VALUES(?,?,?,?)",
                           (video_id, views, views, 1))
            self.c.execute("INSERT INTO cheers(video_id,t,ts) VALUES(?,1,1)", (video_id,))
            self.c.execute("INSERT INTO hype(video_id,t,ts) VALUES(?,1,1)", (video_id,))
            self.c.execute("INSERT INTO heat(video_id,b,n) VALUES(?,1,?)", (video_id, views))
            self.c.execute("INSERT INTO watch_log(day,hour,video_id,sec) VALUES('2020-01-01',1,?,?)",
                           (video_id, views))
            self.c.execute("INSERT INTO like_log(video_id,ts,d) VALUES(?,1,1)", (video_id,))
        self.c.execute("INSERT INTO playlists(name,created_at) VALUES('test',1)")
        playlist = self.c.execute("SELECT id FROM playlists").fetchone()[0]
        self.c.execute("INSERT INTO playlist_items(playlist_id,video_id,position) VALUES(?,?,0)",
                       (playlist, first_id))
        self.c.commit()

        with patch.object(localtube, "to_recycle_bin", side_effect=os.remove):
            self.assertTrue(localtube.scan_duplicate_pass(), localtube.status["duplicate_error"])

        survivor = self.root / "TOP kept.mp4"
        survivor_id = localtube.vid_id(str(survivor))
        self.assertTrue(survivor.exists())
        self.assertFalse(kept.exists())
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())
        self.assertTrue(different.exists())
        self.assertEqual(tuple(self.c.execute(
            "SELECT views,bits,liked FROM state WHERE video_id=?", (survivor_id,)).fetchone()), (9, 9, 3))
        for table in ("cheers", "hype", "like_log"):
            self.assertEqual(self.c.execute(
                "SELECT COUNT(*) FROM " + table + " WHERE video_id=?", (survivor_id,)).fetchone()[0], 3)
        self.assertEqual(self.c.execute(
            "SELECT n FROM heat WHERE video_id=?", (survivor_id,)).fetchone()[0], 9)
        self.assertEqual(self.c.execute(
            "SELECT sec FROM watch_log WHERE video_id=?", (survivor_id,)).fetchone()[0], 9)
        self.assertEqual(self.c.execute(
            "SELECT video_id FROM playlist_items WHERE playlist_id=?", (playlist,)).fetchone()[0], survivor_id)
        self.assertIsNotNone(self.c.execute(
            "SELECT 1 FROM duplicate_files WHERE file_id=? AND path=?",
            (localtube._duplicate_file_id(str(survivor)), str(survivor))).fetchone())
        self.assertEqual(self.c.execute(
            "SELECT COUNT(*) FROM duplicate_files WHERE sha256=?",
            (localtube._sha256_file(str(survivor), wait=False),)).fetchone()[0], 1)

    def test_stale_hash_and_deletion_failure_do_not_delete_or_lose_history(self):
        kept, _ = self.add_video("kept.mp4", b"identical", 100)
        source, source_id = self.add_video("source.mp4", b"identical", 200)
        self.c.execute("INSERT INTO state(video_id,views) VALUES(?,7)", (source_id,))
        self.c.commit()
        with patch.object(localtube, "to_recycle_bin", side_effect=OSError("denegado")):
            self.assertFalse(localtube.scan_duplicate_pass())
        self.assertTrue(kept.exists())
        self.assertTrue(source.exists())
        self.assertEqual(self.c.execute(
            "SELECT views FROM state WHERE video_id=?", (source_id,)).fetchone()[0], 7)
        self.assertIn("denegado", localtube.status["duplicate_error"])

        source.write_bytes(b"modified!")
        os.utime(source, (200, 200))
        localtube.status["duplicate_error"] = ""
        with patch.object(localtube, "to_recycle_bin") as recycle:
            localtube._auto_delete_identical_videos(self.c)
        recycle.assert_not_called()
        self.assertTrue(source.exists())
        self.assertIn("ha cambiado", localtube.status["duplicate_error"])

    def test_indexed_source_waits_for_oldest_to_be_indexed(self):
        kept, _ = self.add_video("old.mp4", b"identical", 100, indexed=False)
        source, source_id = self.add_video("new.mp4", b"identical", 200)
        self.c.execute("INSERT INTO state(video_id,views) VALUES(?,7)", (source_id,))
        self.c.commit()
        with patch.object(localtube, "to_recycle_bin") as recycle:
            self.assertFalse(localtube.scan_duplicate_pass())
        recycle.assert_not_called()
        self.assertTrue(kept.exists())
        self.assertTrue(source.exists())
        self.assertIn("no está indexado", localtube.status["duplicate_error"])
        self.c.execute("INSERT INTO videos(id,path,channel,title,title_l) VALUES(?,?,'canal','old','old')",
                       (localtube.vid_id(str(kept)), str(kept)))
        self.c.commit()
        with patch.object(localtube, "to_recycle_bin", side_effect=os.remove):
            self.assertTrue(localtube.scan_duplicate_pass(), localtube.status["duplicate_error"])
        self.assertFalse(source.exists())
        self.assertEqual(self.c.execute(
            "SELECT views FROM state WHERE video_id=?", (localtube.vid_id(str(kept)),)).fetchone()[0], 7)

    def test_folder_scan_compares_with_other_indexed_folders(self):
        other = self.root / "other"
        selected = self.root / "selected"
        other.mkdir()
        selected.mkdir()
        kept, _ = self.add_video("other\\old.mp4", b"identical", 100)
        source, _ = self.add_video("selected\\new.mp4", b"identical", 200)
        stat = kept.stat()
        self.c.execute(
            "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,checked_at) "
            "VALUES(?,?,'video',?,?,?,1)",
            (localtube._duplicate_file_id(str(kept)), str(kept), stat.st_size, stat.st_mtime,
             localtube._sha256_file(str(kept), wait=False)))
        self.c.commit()
        with patch.object(localtube, "to_recycle_bin", side_effect=os.remove):
            self.assertTrue(localtube.scan_duplicate_pass(str(selected)))
        self.assertTrue(kept.exists())
        self.assertFalse(source.exists())

    def test_unindexed_videos_keep_path_history_and_orphaned_video_history(self):
        kept, kept_id = self.add_video("old.mp4", b"identical", 100, indexed=False)
        source, source_id = self.add_video("TOP new.mp4", b"identical", 200, indexed=False)
        self.c.execute("INSERT INTO state(video_id,views) VALUES(?,2)", (kept_id,))
        self.c.execute("INSERT INTO state(video_id,views) VALUES(?,3)", (source_id,))
        self.c.execute("INSERT INTO smviews(path,views) VALUES(?,4)", (str(source).lower(),))
        self.c.commit()
        with patch.object(localtube, "to_recycle_bin", side_effect=os.remove):
            self.assertTrue(localtube.scan_duplicate_pass(), localtube.status["duplicate_error"])
        survivor = self.root / "TOP old.mp4"
        self.assertFalse(kept.exists())
        self.assertFalse(source.exists())
        self.assertTrue(survivor.exists())
        self.assertEqual(self.c.execute(
            "SELECT views FROM state WHERE video_id=?", (localtube.vid_id(str(survivor)),)).fetchone()[0], 5)
        self.assertEqual(self.c.execute(
            "SELECT views FROM smviews WHERE path=?", (str(survivor).lower(),)).fetchone()[0], 4)

    def test_duplicates_are_deleted_before_the_rest_of_the_scan_finishes(self):
        kept, _ = self.add_video("a-old.mp4", b"identical", 100)
        source, _ = self.add_video("b-new.mp4", b"identical", 200)
        other, _ = self.add_video("c-slow.mp4", b"another video", 300)
        self.c.commit()
        slow_started = threading.Event()
        release_slow = threading.Event()
        result = []

        def hashes(path):
            if path == str(other):
                slow_started.set()
                if not release_slow.wait(10):
                    raise TimeoutError("El análisis lento no se reanudó")
            return []

        def scan():
            try:
                result.append(localtube.scan_duplicate_pass())
            finally:
                localtube.db().close()
                localtube._local.conn = None

        with patch.object(localtube, "DUPLICATE_WORKERS", 1), \
                patch.object(localtube, "FFMPEG", "ffmpeg"), \
                patch.object(localtube, "_video_frame_hashes", side_effect=hashes), \
                patch.object(localtube, "to_recycle_bin", side_effect=os.remove):
            thread = threading.Thread(target=scan)
            thread.start()
            try:
                self.assertTrue(slow_started.wait(5))
                deadline = time.monotonic() + 5
                while source.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(kept.exists())
                self.assertFalse(source.exists(), "El duplicado esperó al final del análisis")
                self.assertTrue(thread.is_alive())
            finally:
                release_slow.set()
                thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, [True])

    def test_waits_for_same_size_candidates_before_selecting_oldest(self):
        middle, _ = self.add_video("a-middle.mp4", b"identical", 200)
        newest, _ = self.add_video("b-newest.mp4", b"identical", 300)
        oldest, _ = self.add_video("z-oldest.mp4", b"identical", 100)
        self.c.commit()
        oldest_started = threading.Event()
        release_oldest = threading.Event()
        result = []

        def hashes(path):
            if path == str(oldest):
                oldest_started.set()
                if not release_oldest.wait(10):
                    raise TimeoutError("El análisis no se reanudó")
            return []

        def scan():
            try:
                result.append(localtube.scan_duplicate_pass())
            finally:
                localtube.db().close()
                localtube._local.conn = None

        with patch.object(localtube, "DUPLICATE_WORKERS", 1), \
                patch.object(localtube, "FFMPEG", "ffmpeg"), \
                patch.object(localtube, "_video_frame_hashes", side_effect=hashes), \
                patch.object(localtube, "to_recycle_bin", side_effect=os.remove):
            thread = threading.Thread(target=scan)
            thread.start()
            try:
                self.assertTrue(oldest_started.wait(5))
                self.assertTrue(middle.exists())
                self.assertTrue(newest.exists())
            finally:
                release_oldest.set()
                thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, [True])
        self.assertTrue(oldest.exists())
        self.assertFalse(middle.exists())
        self.assertFalse(newest.exists())

    def test_failed_same_size_candidate_prevents_automatic_deletion(self):
        kept, _ = self.add_video("a-old.mp4", b"identical", 100)
        source, _ = self.add_video("b-new.mp4", b"identical", 200)
        other, _ = self.add_video("c-error.mp4", b"identical", 300)
        self.c.commit()

        def hashes(path):
            if path == str(other):
                raise OSError("no se pudo leer")
            return []

        with patch.object(localtube, "FFMPEG", "ffmpeg"), \
                patch.object(localtube, "_video_frame_hashes", side_effect=hashes), \
                patch.object(localtube, "to_recycle_bin") as recycle:
            self.assertFalse(localtube.scan_duplicate_pass())
        recycle.assert_not_called()
        self.assertTrue(kept.exists())
        self.assertTrue(source.exists())
        self.assertTrue(other.exists())
        self.assertIn("no se pudo leer", localtube.status["duplicate_error"])


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import localtube


class DuplicateRescanFolderTests(unittest.TestCase):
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
            patch.dict(localtube.status),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)

    def add_duplicate_file(self, file_id, path, kind="foto"):
        self.c.execute(
            "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,dhash,checked_at,vhashes) "
            "VALUES(?,?,?,1,123.0,'hash','abcd',1,'[\"ff\"]')",
            (file_id, str(path), kind),
        )

    def test_rescan_folder_clears_hashes_of_folder_and_subfolders(self):
        inside = self.root / "canal" / "a.jpg"
        nested = self.root / "canal" / "sub" / "b.mp4"
        outside = self.root / "otro" / "c.jpg"
        inside.parent.mkdir(parents=True)
        nested.parent.mkdir(parents=True)
        inside.write_bytes(b"photo")
        nested.write_bytes(b"video")
        self.add_duplicate_file("inside", inside)
        self.add_duplicate_file("nested", nested, kind="video")
        self.add_duplicate_file("outside", outside)
        self.c.commit()

        with patch("localtube.threading.Thread") as thread:
            result = localtube.duplicate_rescan_folder(str(self.root / "canal"))

        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["folder"], str(self.root / "canal"))
        thread.assert_called_once_with(
            target=localtube._duplicate_folder_scan_worker,
            args=(str(self.root / "canal"),), daemon=True)
        thread.return_value.start.assert_called_once()
        for file_id in ("inside", "nested"):
            row = self.c.execute(
                "SELECT mtime, sha256, dhash, vhashes FROM duplicate_files WHERE file_id=?",
                (file_id,)).fetchone()
            self.assertEqual((row["mtime"], row["sha256"], row["dhash"], row["vhashes"]),
                             (123.0, "", "", ""))
        row = self.c.execute(
            "SELECT mtime, sha256, dhash, vhashes FROM duplicate_files WHERE file_id='outside'").fetchone()
        self.assertEqual((row["mtime"], row["sha256"], row["dhash"], row["vhashes"]),
                         (123.0, "hash", "abcd", '["ff"]'))

    def test_rescan_folder_is_case_insensitive(self):
        path = self.root / "Canal" / "a.jpg"
        path.parent.mkdir()
        path.write_bytes(b"photo")
        self.add_duplicate_file("inside", path)
        self.c.commit()
        with patch("localtube.threading.Thread"):
            result = localtube.duplicate_rescan_folder(str(self.root / "CANAL"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

    def test_rescan_folder_rejects_empty_or_unknown_folder(self):
        self.assertFalse(localtube.duplicate_rescan_folder("")["ok"])
        self.assertFalse(localtube.duplicate_rescan_folder(str(self.root / "no-existe"))["ok"])

    def test_folder_scan_reanalyzes_only_selected_folder(self):
        selected = self.root / "canal" / "a.jpg"
        outside = self.root / "otro" / "missing.jpg"
        selected.parent.mkdir(parents=True)
        selected.write_bytes(b"updated photo")
        selected_id = localtube._duplicate_file_id(str(selected))
        self.add_duplicate_file(selected_id, selected)
        self.add_duplicate_file("outside", outside)
        self.c.commit()

        with patch("localtube.threading.Thread"):
            localtube.duplicate_rescan_folder(str(selected.parent))
        with patch.object(localtube, "FFMPEG", ""), patch.object(localtube, "_image_dhash", return_value="new"):
            localtube._duplicate_folder_scan_worker(str(selected.parent))

        row = self.c.execute(
            "SELECT path,sha256,dhash FROM duplicate_files WHERE file_id=?", (selected_id,)).fetchone()
        self.assertEqual(row["sha256"], localtube._sha256_file(str(selected), wait=False))
        self.assertEqual(row["dhash"], "new")
        self.assertIsNotNone(self.c.execute(
            "SELECT file_id FROM duplicate_files WHERE file_id='outside'").fetchone())
        self.assertFalse(localtube.status["duplicate_folder_scan"]["running"])
        self.assertEqual(localtube.status["duplicate_folder_scan"]["scanned"], 1)

    def test_list_duplicate_folders_groups_and_counts(self):
        self.add_duplicate_file("a", self.root / "canal" / "a.jpg")
        self.add_duplicate_file("b", self.root / "canal" / "b.jpg")
        self.add_duplicate_file("c", self.root / "otro" / "c.jpg")
        self.c.commit()

        folders = localtube.list_duplicate_folders()["folders"]

        self.assertEqual([(f["path"], f["count"]) for f in folders],
                         [(str(self.root / "canal"), 2), (str(self.root / "otro"), 1)])

    def test_worker_setting_is_validated_persisted_and_used_on_next_scan(self):
        with patch.object(localtube, "DUPLICATE_WORKERS", 4):
            self.assertEqual(localtube.duplicate_workers(), 4)
            for value in (0, 33, -1, 1.5, True, "4", None):
                with self.subTest(value=value):
                    self.assertFalse(localtube.handle_post("/api/duplicate-workers", {"workers": value})["ok"])
                    self.assertEqual(localtube.duplicate_workers(), 4)
            for value in (1, 32):
                self.assertTrue(localtube.handle_post("/api/duplicate-workers", {"workers": value})["ok"])
                self.assertEqual(localtube.duplicate_workers(), value)
            self.assertTrue(localtube.handle_post("/api/duplicate-workers", {"workers": 2})["ok"])
            self.c.close()
            localtube._local.conn = None
            self.c = localtube.db()
            self.addCleanup(self.c.close)
            self.assertEqual(localtube.duplicate_workers(), 2)
            with patch("localtube_services.duplicate_scan.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool, \
                    patch.object(localtube, "is_video_playing", return_value=False):
                self.assertTrue(localtube.scan_duplicate_pass())
            self.assertEqual(pool.call_args.kwargs["max_workers"], 2)

    def test_fragment_cache_from_previous_algorithm_is_recomputed(self):
        cache = self.root / "fragments.json"
        cache.write_text(json.dumps({"key": [0, 0, 0], "groups": []}), encoding="utf-8")
        with patch.object(localtube, "FRAGMENT_FILE", cache), \
                patch.object(localtube, "FFMPEG", "ffmpeg"), \
                patch.object(localtube, "is_video_playing", return_value=False), \
                patch.dict(localtube.status, {"duplicate_scanning": False}), \
                patch.dict(localtube.fragment_state, {"loaded": False, "computing": False, "ids": None,
                                                       "key": None, "done_at": 0}), \
                patch("localtube_services.duplicate_match.threading.Thread") as thread:
            localtube._ensure_video_fragments()
            thread.assert_called_once()
            thread.return_value.start.assert_called_once()

    def test_worker_change_during_scan_applies_on_next_pass(self):
        localtube.set_duplicate_workers(2)

        def find_files(_root):
            localtube.set_duplicate_workers(5)
            return iter(())

        with patch.object(localtube, "_walk_duplicate_media", side_effect=find_files), \
                patch.object(localtube, "is_video_playing", return_value=False), \
                patch("localtube_services.duplicate_scan.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
            self.assertTrue(localtube.scan_duplicate_pass())
            self.assertEqual(pool.call_args.kwargs["max_workers"], 2)
            self.assertTrue(localtube.scan_duplicate_pass())
            self.assertEqual(pool.call_args.kwargs["max_workers"], 5)


if __name__ == "__main__":
    unittest.main()

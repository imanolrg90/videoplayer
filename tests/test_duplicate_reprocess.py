import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class DuplicateReprocessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube._local, "conn", None, create=True),
            patch.dict(localtube.status),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)

    def add_duplicate_file(self, file_id, path):
        self.c.execute(
            "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,checked_at) "
            "VALUES(?,?,'foto',1,1,'hash',1)",
            (file_id, str(path)),
        )

    def test_reprocess_removes_missing_file_and_its_saved_pairs(self):
        missing = self.root / "deleted.jpg"
        present = self.root / "present.jpg"
        present.write_bytes(b"photo")
        self.add_duplicate_file("missing", missing)
        self.add_duplicate_file("present", present)
        self.c.execute("INSERT INTO duplicate_dismissed(key,ts) VALUES(?,1)",
                       (localtube._pair_key("missing", "present"),))
        self.c.execute("INSERT INTO duplicate_nonmatches(key,ts) VALUES(?,1)",
                       (localtube._pair_key("missing", "other"),))
        self.c.commit()

        ids = ["missing", "present"]
        pack = localtube._pack_id(ids)
        localtube._reprocess_worker(pack, ids)

        self.assertIsNone(self.c.execute(
            "SELECT file_id FROM duplicate_files WHERE file_id='missing'").fetchone())
        self.assertIsNotNone(self.c.execute(
            "SELECT file_id FROM duplicate_files WHERE file_id='present'").fetchone())
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM duplicate_dismissed").fetchone()[0], 0)
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM duplicate_nonmatches").fetchone()[0], 0)
        result = localtube.status["reprocess"][pack]
        self.assertEqual(result["removed"], 1)
        self.assertEqual(result["results"][0]["state"], "missing")
        self.assertEqual(localtube.duplicate_dismissed_packs(), [])

    def test_keep_all_marks_pairs_as_nonmatches_and_removes_from_dismissed(self):
        ids = ["a", "b", "c"]
        self.c.execute("INSERT INTO duplicate_dismissed(key,ts) VALUES(?,1)", (localtube._pair_key("a", "b"),))
        self.c.commit()

        self.assertTrue(localtube.duplicate_keep(ids)["ok"])

        nonmatches = {row[0] for row in self.c.execute("SELECT key FROM duplicate_nonmatches")}
        self.assertEqual(nonmatches, {localtube._pair_key("a", "b"), localtube._pair_key("a", "c"),
                                      localtube._pair_key("b", "c")})
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM duplicate_dismissed").fetchone()[0], 0)
        self.assertFalse(localtube.duplicate_keep(["a"])["ok"])


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class DuplicateIconTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.channel = self.root / "canal"
        self.backup = self.channel / localtube.ICO_BAK
        self.channel.mkdir()
        self.backup.mkdir()
        self.patches = [
            patch.object(localtube, "ROOTS", [str(self.root)]),
            patch.object(localtube._local, "conn", None, create=True),
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.dict(localtube.status),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)

    def test_identical_icons_are_deleted_instead_of_remaining_as_a_group(self):
        kept = self.channel / "icon.ico"
        duplicate = self.backup / "icon.ico"
        content = b"identical icon"
        kept.write_bytes(content)
        duplicate.write_bytes(content)
        digest = localtube._sha256_file(str(kept), wait=False)
        for file_id, path in (("kept", kept), ("duplicate", duplicate)):
            self.c.execute(
                "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,checked_at) "
                "VALUES(?,?,'icono',?,1,?,1)",
                (file_id, str(path), len(content), digest),
            )
        self.c.commit()

        with patch.object(localtube, "to_recycle_bin", side_effect=os.remove):
            deleted = localtube._auto_delete_identical_icons(self.c)

        self.assertEqual(deleted, 1)
        self.assertTrue(kept.exists())
        self.assertFalse(duplicate.exists())
        remaining = self.c.execute(
            "SELECT file_id FROM duplicate_files WHERE kind='icono'").fetchall()
        self.assertEqual([row["file_id"] for row in remaining], ["kept"])


if __name__ == "__main__":
    unittest.main()

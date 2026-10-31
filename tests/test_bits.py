import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class BitsTests(unittest.TestCase):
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

        old_db = sqlite3.connect(localtube.DB_PATH)
        old_db.execute(
            "CREATE TABLE state(video_id TEXT PRIMARY KEY, views INTEGER DEFAULT 0, "
            "progress REAL DEFAULT 0, last_watched REAL, liked INTEGER DEFAULT 0, "
            "later INTEGER DEFAULT 0, completed INTEGER DEFAULT 0)"
        )
        old_db.close()
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)
        path = self.root / "channel" / "clip_rwd.mp4"
        path.parent.mkdir()
        path.write_bytes(b"fixture")
        self.vid = localtube.vid_id(str(path))
        self.c.execute(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
            "VALUES(?,?,?,?,?,?,?,120,1920,1080)",
            (self.vid, str(path), "channel", "clip rwd", "clip rwd", 7, 1),
        )
        self.c.execute("INSERT INTO state(video_id,liked) VALUES(?,1)", (self.vid,))
        self.c.commit()

    def test_bits_increment_persist_and_contribute_less_than_a_like(self):
        for expected in (1, 2, 3):
            result = localtube.handle_post("/api/bits", {"id": self.vid})
            self.assertEqual(result["video"]["bits"], expected)

        parts = result["video"]["score_parts"]
        self.assertGreater(parts["bits"], 0)
        self.assertLess(parts["bits"], parts["likes"])
        self.assertEqual(localtube.channels_info()[0]["bits"], 3)

    def test_most_bits_sort(self):
        other = self.root / "channel" / "other_rwd.mp4"
        other.write_bytes(b"x")
        oid = localtube.vid_id(str(other))
        self.c.execute(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime) VALUES(?,?,?,?,?,?,?)",
            (oid, str(other), "channel", "other", "other", 1, 2))
        self.c.commit()
        localtube.handle_post("/api/bits", {"id": self.vid})
        for _ in range(3):
            localtube.handle_post("/api/bits", {"id": oid})
        items = localtube.list_videos({"sort": "bits"})["items"]
        self.assertEqual([v["id"] for v in items[:2]], [oid, self.vid])
        related = localtube.video_detail(self.vid, "0", rsort="bits")["related"]
        self.assertEqual(related[0]["id"], oid)

    def test_existing_state_table_is_migrated(self):
        columns = {row["name"] for row in self.c.execute("PRAGMA table_info(state)")}
        self.assertIn("bits", columns)
        self.assertEqual(
            localtube.video_detail(self.vid, "0")["video"]["bits"],
            0,
        )


if __name__ == "__main__":
    unittest.main()

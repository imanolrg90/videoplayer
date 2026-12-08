import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import localtube


class DuplicateDeleteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        patches = (
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube, "ROOTS", [str(self.root)]),
            patch.object(localtube._local, "conn", None, create=True),
            patch.object(localtube, "fragment_state", {
                "ids": [], "key": None, "computing": False, "done_at": 0.0, "loaded": True,
            }),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)

    def add_video(self, file_id, name, sha256):
        path = self.root / name
        path.write_bytes(b"video")
        video_id = localtube.vid_id(str(path))
        self.c.execute(
            "INSERT INTO videos(id,path,channel,title,title_l) VALUES(?,?,'test',?,?)",
            (video_id, str(path), name, name.lower()),
        )
        self.c.execute(
            "INSERT INTO duplicate_files(file_id,path,kind,size,mtime,sha256,checked_at) "
            "VALUES(?,?,'video',5,1,?,1)",
            (file_id, str(path), sha256),
        )
        return video_id

    def test_fragment_delete_uses_only_valid_survivor_without_rebuilding_all_groups(self):
        source_id = self.add_video("source", "source.mp4", "source-hash")
        self.add_video("unrelated", "unrelated.mp4", "unrelated-hash")
        survivor_id = self.add_video("survivor", "survivor.mp4", "survivor-hash")
        localtube.fragment_state["ids"] = [["source", "survivor"], ["unrelated"]]
        self.c.commit()

        with patch.object(localtube, "duplicate_groups", side_effect=AssertionError("full group scan")), \
                patch.object(localtube, "handle_post", return_value={"ok": True}) as handle_post:
            result = localtube.duplicate_delete("source", ["unrelated", "survivor"])

        self.assertTrue(result["ok"])
        self.assertTrue(result["transferred"])
        handle_post.assert_called_once_with(
            "/api/delete", {"id": source_id, "transfer_to": survivor_id})

    def test_exact_hash_delete_transfers_to_matching_survivor(self):
        source_id = self.add_video("source", "source.mp4", "same-hash")
        survivor_id = self.add_video("survivor", "survivor.mp4", "same-hash")
        self.c.commit()

        with patch.object(localtube, "duplicate_groups", side_effect=AssertionError("full group scan")), \
                patch.object(localtube, "handle_post", return_value={"ok": True}) as handle_post:
            result = localtube.duplicate_delete("source", ["survivor"])

        self.assertTrue(result["ok"])
        self.assertTrue(result["transferred"])
        handle_post.assert_called_once_with(
            "/api/delete", {"id": source_id, "transfer_to": survivor_id})

    def test_path_root_check_does_not_stat_roots_on_disk(self):
        path = self.root / "existing.mp4"
        path.write_bytes(b"video")
        with patch("localtube.os.path.isdir", side_effect=AssertionError("unexpected disk access")):
            self.assertTrue(localtube._path_in_roots(str(path)))


if __name__ == "__main__":
    unittest.main()

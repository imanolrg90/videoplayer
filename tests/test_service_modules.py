import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import localtube


SHORT_HASHES = [
    0x1234567890ABCDEF, 0x0F0F0F0FF0F0F0F0, 0xABCDEF1234567890,
    0x13579BDF2468ACE0, 0xFE12DC34BA569878,
]
LONG_HASHES = [0x1111222233334444, *SHORT_HASHES, 0xAAAABBBBCCCCDDDD]


def hashes(values):
    return json.dumps(["%016x" % value for value in values])


class ServiceModuleTests(unittest.TestCase):
    def test_duplicate_matching_algorithms(self):
        images = [
            {"id": "a", "sha256": "a", "dhash": "0000000000000000"},
            {"id": "b", "sha256": "b", "dhash": "0000000000000001"},
            {"id": "c", "sha256": "c", "dhash": "ffffffffffffffff"},
            {"id": "invalid", "sha256": "d", "dhash": "not-hex"},
        ]
        groups = localtube._hamming_components(images)
        self.assertEqual([{row["id"] for row in group} for group in groups], [{"a", "b"}])
        self.assertTrue(localtube._deep_compare("foto", [0], [(1 << 24) - 1])[0])
        self.assertFalse(localtube._deep_compare("foto", [0], [(1 << 25) - 1])[0])

        videos = [
            {"file_id": "short", "sha256": "a", "vhashes": hashes(SHORT_HASHES)},
            {"file_id": "long", "sha256": "b", "vhashes": hashes(LONG_HASHES)},
        ]
        fragments = localtube._video_fragment_groups(videos)
        self.assertEqual([{row["file_id"] for row in group} for group in fragments], [{"short", "long"}])

    def test_fragment_matching_when_exact_hash_is_not_known(self):
        videos = [
            {"file_id": "short", "sha256": "", "vhashes": hashes(SHORT_HASHES)},
            {"file_id": "long", "sha256": "", "vhashes": hashes(LONG_HASHES)},
        ]
        self.assertEqual(
            [{row["file_id"] for row in group} for group in localtube._video_fragment_groups(videos)],
            [{"short", "long"}])
        videos[1]["sha256"] = "known"
        self.assertEqual(
            [{row["file_id"] for row in group} for group in localtube._video_fragment_groups(videos)],
            [{"short", "long"}])
        videos[0]["sha256"] = videos[1]["sha256"] = "same"
        self.assertEqual(localtube._video_fragment_groups(videos), [])

    def test_fragment_job_uses_entrypoint_and_shared_runtime_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "fragments.json"
            key = [2, 1, 15]

            def run_worker(command, **kwargs):
                Path(command[-1]).write_text('[["short", "long"]]', encoding="utf-8")
                return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

            with patch.object(localtube, "DATA_DIR", root), \
                    patch.object(localtube, "FRAGMENT_FILE", output), \
                    patch.object(localtube, "_invalidate_duplicate_groups") as invalidate, \
                    patch.dict(localtube.fragment_state, {"computing": True}), \
                    patch.dict(localtube.status), \
                    patch("localtube_services.duplicate_match.subprocess.run", side_effect=run_worker) as run:
                localtube._fragment_job(key)
                command = run.call_args.args[0]
                self.assertEqual(Path(command[1]), Path(localtube.__file__).resolve())
                self.assertEqual(command[2], "--fragment-worker")
                self.assertEqual(localtube.fragment_state["ids"], [["short", "long"]])
                self.assertFalse(localtube.fragment_state["computing"])
                self.assertFalse(localtube.status["duplicate_fragments_computing"])
                self.assertEqual(json.loads(output.read_text(encoding="utf-8")),
                                 {"key": key, "groups": [["short", "long"]]})
                invalidate.assert_called_once_with()

    def test_fragment_worker_cli_runs_from_packaged_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copy2(localtube.__file__, root / "localtube.py")
            shutil.copytree(
                Path(localtube.__file__).parent / "localtube_services",
                root / "localtube_services",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            data = root / "localtube_data"
            data.mkdir()
            with closing(sqlite3.connect(data / "localtube.db")) as conn, conn:
                conn.execute("CREATE TABLE duplicate_files(file_id TEXT, sha256 TEXT, vhashes TEXT, kind TEXT)")
                conn.executemany(
                    "INSERT INTO duplicate_files VALUES(?,?,?,'video')",
                    [("short", "a", hashes(SHORT_HASHES)), ("long", "b", hashes(LONG_HASHES))],
                )
            output = root / "worker-output.json"
            result = subprocess.run(
                [sys.executable, str(root / "localtube.py"), "--fragment-worker", str(output)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([set(group) for group in json.loads(output.read_text(encoding="utf-8"))],
                             [{"short", "long"}])


if __name__ == "__main__":
    unittest.main()

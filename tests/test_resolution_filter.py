import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

import localtube


class ResolutionFilterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for item in (
            patch.object(localtube, "DATA_DIR", self.root),
            patch.object(localtube, "THUMB_DIR", self.root / "thumbs"),
            patch.object(localtube, "DB_PATH", self.root / "test.db"),
            patch.object(localtube, "ROOTS", [str(self.root)]),
            patch.object(localtube._local, "conn", None, create=True),
            patch.dict(localtube._best_cache, at=0, scores={}, parts={}),
            patch.dict(localtube.moved_ids, clear=True),
            patch.dict(localtube.recency),
            patch.dict(localtube.status),
        ):
            item.start()
            self.addCleanup(item.stop)
        localtube.init_db()
        self.c = localtube.db()
        self.addCleanup(self.c.close)
        self.paths = {}
        for vid, width, height in (
            ("hd", 1920, 1080),
            ("portrait", 1080, 1920),
            ("uhd", 3840, 2160),
            ("sd", 1280, 720),
            ("narrow", 1080, 1079),
            ("unknown", None, None),
            ("partial", 1920, None),
        ):
            path = self.root / "channel" / (vid + "_rwd.mp4")
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"fixture")
            self.paths[vid] = path
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration,width,height) "
                "VALUES(?,?,'channel',?,?,7,1,120,?,?)",
                (vid, str(path), vid, vid, width, height),
            )
        self.c.commit()
        localtube.update_recency()

    def test_catalog_filters_before_sorting_counting_and_pagination(self):
        expected = {"hd", "portrait", "uhd"}
        self.assertEqual(localtube.list_videos({"hd": "0"})["total"], 7)
        for sort in ("recent", "random", "foryou", "best"):
            with self.subTest(sort=sort):
                result = localtube.list_videos({"hd": "1", "sort": sort})
                self.assertEqual(result["total"], 3)
                self.assertEqual({item["id"] for item in result["items"]}, expected)
        first = localtube.list_videos({"hd": "1", "ids": "1", "limit": "2"})
        second = localtube.list_videos({"hd": "1", "ids": "1", "limit": "2", "offset": "2"})
        self.assertEqual(first["total"], 3)
        self.assertEqual(set(first["items"] + second["items"]), expected)
        self.assertEqual(localtube.list_videos({"hd": "1", "q": "sd"})["total"], 0)

    def test_compatible_extension_filter_across_selections(self):
        extensions = {"hd": ".MP4", "portrait": ".m4v", "uhd": ".mov", "sd": ".webm",
                      "narrow": ".mkv", "unknown": ".avi", "partial": ".vid"}
        for vid, ext in extensions.items():
            self.c.execute("UPDATE videos SET path=? WHERE id=?", (str(self.root / (vid + ext)), vid))
        self.c.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'Test',0)")
        self.c.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,10,1)", [("hd",), ("narrow",)])
        self.c.executemany("INSERT INTO hype(video_id,t) VALUES(?,10)", [("hd",), ("narrow",)])
        self.c.executemany("INSERT INTO heat(video_id,b,n) VALUES(?,20,5)", [("hd",), ("narrow",)])
        self.c.commit()
        expected = {"hd", "portrait", "uhd", "sd"}
        self.assertEqual(set(localtube.list_videos({"compatible": "1", "ids": "1"})["items"]), expected)
        self.assertEqual(set(localtube.list_videos({"compatible": "1", "hd": "1", "ids": "1"})["items"]),
                         {"hd", "portrait", "uhd"})
        self.assertEqual(localtube.list_videos({"compatible": "0"})["total"], 7)
        self.assertEqual({v["id"] for v in localtube.video_detail("narrow", "0", compatible=True)["related"]},
                         expected)
        for _ in range(10):
            self.assertIn(localtube.random_video({"compatible": "1"})["id"], expected)
            self.assertEqual(localtube.cheer_pick({"compatible": "1"})["id"], "hd")
        self.assertEqual(localtube.cheer_stats({"compatible": "1"})["types"]["1"], {"cheers": 1, "videos": 1})
        self.assertEqual(localtube.handle_post("/api/cheerpick", {
            "ids": ["narrow", "hd"], "compatible": "1"
        })["id"], "hd")
        self.assertEqual([x["id"] for x in localtube.get_moments(compatible=True)], ["hd"])
        self.assertEqual([x["id"] for x in localtube.channel_best_moments(
            {"channel": "channel", "compatible": "1"})["items"]], ["hd"])
        playlist_id = localtube.create_saved_playlist("Compatibles")["id"]
        for vid in ("narrow", "hd", "unknown"):
            self.assertTrue(localtube.add_saved_playlist_video(playlist_id, vid)["ok"])
        result = localtube.saved_playlist({"id": str(playlist_id), "compatible": "1", "ids": "1"})
        self.assertEqual(result["items"], ["hd"])
        self.assertEqual(result["playlist"]["total_count"], 3)
        self.assertEqual(localtube.saved_playlist({"id": str(playlist_id), "ids": "1"})["items"],
                         ["narrow", "hd", "unknown"])

    def test_compatible_splits_keep_photos_and_exclude_converted_videos(self):
        folder = self.root / "tnsnames" / "clips"
        folder.mkdir(parents=True)
        for vid, ext in (("direct", ".mp4"), ("converted", ".mkv")):
            path = folder / (vid + ext)
            path.write_bytes(b"fixture")
            self.c.execute("INSERT INTO videos(id,path,channel,title,title_l) VALUES(?,?,'tnsnames',?,?)",
                           (vid, str(path), vid, vid))
        (folder / "photo.jpg").write_bytes(b"fixture")
        (folder / "unindexed.webm").write_bytes(b"fixture")
        (folder / "unindexed.mkv").write_bytes(b"fixture")
        self.c.commit()
        self.assertEqual({Path(item["u"]).name for item in localtube.split_media(["clips"], compatible=True)},
                         {"direct.mp4", "photo.jpg", "unindexed.webm"})

    def test_4k_filter_uses_the_shorter_dimension_at_the_exact_boundary(self):
        extra = (
            ("portrait-uhd", 2160, 3840),
            ("square-uhd", 2160, 2160),
            ("below-uhd", 3840, 2159),
            ("eight-k", 7680, 4320),
            ("zero-width", 0, 2160),
        )
        self.c.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,width,height) VALUES(?,?,'channel',?,?,?,?)",
            ((vid, str(self.root / (vid + ".mp4")), vid, vid, width, height)
             for vid, width, height in extra),
        )
        self.c.commit()
        expected = {"uhd", "portrait-uhd", "square-uhd", "eight-k"}
        for sort in ("recent", "random", "foryou", "best"):
            with self.subTest(sort=sort):
                result = localtube.list_videos({"hd": "4k", "sort": sort})
                self.assertEqual(result["total"], len(expected))
                self.assertEqual({item["id"] for item in result["items"]}, expected)
        first = localtube.list_videos({"hd": "4k", "ids": "1", "limit": "2"})
        second = localtube.list_videos({"hd": "4k", "ids": "1", "limit": "2", "offset": "2"})
        self.assertEqual(set(first["items"] + second["items"]), expected)
        self.assertEqual(localtube.list_videos({"hd": "4k", "q": "eight"})["items"][0]["id"], "eight-k")
        self.assertEqual(localtube.list_videos({"hd": "4k", "q": "below"})["total"], 0)
        self.assertEqual(localtube.list_videos({"hd": "1"})["total"], 7)
        self.assertEqual(localtube.list_videos({"hd": "0"})["total"], 12)

    def test_channel_filters_compose_with_existing_filters(self):
        self.c.executemany("INSERT INTO video_channels(video_id,channel) VALUES(?,'alias')",
                           [("hd",), ("sd",)])
        for vid in ("hd", "sd"):
            self.c.execute(
                "UPDATE videos SET title=?,title_l=?,path=? WHERE id=?",
                ("TOP " + vid, "top " + vid, str(self.root / "channel" / ("TOP " + vid + ".mp4")), vid),
            )
        self.c.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'Test',0)")
        self.c.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,10,1)", [("hd",), ("sd",)])
        self.c.commit()
        result = localtube.list_videos({
            "hd": "1", "channel": "alias", "top": "1", "unrev": "1", "ct": "1", "ids": "1"
        })
        self.assertEqual(result["items"], ["hd"])

    def test_related_and_random_only_choose_matching_videos(self):
        detail = localtube.video_detail("sd", "0", hd=True)
        self.assertEqual(detail["video"]["id"], "sd")
        self.assertEqual({video["id"] for video in detail["related"]}, {"hd", "portrait", "uhd"})
        for mode in ("pure", "guided"):
            for _ in range(10):
                result = localtube.random_video({"mode": mode, "hd": "1", "exclude": "hd"})
                self.assertIn(result["id"], {"portrait", "uhd"})
        self.c.execute("UPDATE videos SET width=640,height=480")
        self.c.commit()
        self.assertIsNone(localtube.random_video({"hd": "1"})["id"])

    def test_moments_cheers_and_statistics_respect_the_filter(self):
        self.c.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'Test',0)")
        self.c.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,?,1)",
                           [("hd", 10), ("sd", 20)])
        self.c.executemany("INSERT INTO hype(video_id,t) VALUES(?,?)",
                           [("sd", t) for t in (1, 2, 3)] + [("hd", 10)])
        self.c.commit()
        moments = localtube.get_moments(limit=1, hd=True)
        self.assertEqual([item["id"] for item in moments], ["hd"])
        stats = localtube.cheer_stats({"hd": "1", "ct": "1"})
        self.assertEqual(stats["types"]["1"], {"cheers": 1, "videos": 1})
        self.assertEqual(stats["sel"], {"cheers": 1, "any": 1, "all": 1})
        for _ in range(10):
            result = localtube.cheer_pick({"hd": "1", "ct": "1"})
            self.assertEqual(result["id"], "hd")
        self.assertFalse(localtube.handle_post("/api/cheerpick", {
            "hd": "1", "ct": "1", "ids": ["sd"]
        })["ok"])

    def test_moment_limit_keeps_existing_behavior_when_filter_is_off(self):
        self.c.execute("UPDATE videos SET title='TOP hd',title_l='top hd' WHERE id='hd'")
        self.c.executemany("INSERT INTO hype(video_id,t) VALUES(?,?)",
                           [("sd", 1), ("sd", 2), ("hd", 10)])
        self.c.commit()
        self.assertEqual(localtube.get_moments(limit=1, top=True), [])
        self.assertEqual([item["id"] for item in localtube.get_moments(limit=1, top=True, hd=True)], ["hd"])

    def test_4k_filter_applies_to_recommendations_random_moments_and_cheers(self):
        self.c.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'Test',0)")
        self.c.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,?,1)",
                           [("hd", 10), ("uhd", 20)])
        self.c.executemany("INSERT INTO hype(video_id,t) VALUES(?,?)",
                           [("hd", 1), ("hd", 2), ("uhd", 10)])
        self.c.commit()
        detail = localtube.video_detail("sd", "0", hd="4k")
        self.assertEqual(detail["video"]["id"], "sd")
        self.assertEqual([video["id"] for video in detail["related"]], ["uhd"])
        for mode in ("pure", "guided"):
            for _ in range(5):
                self.assertEqual(localtube.random_video({"mode": mode, "hd": "4k"})["id"], "uhd")
        self.assertEqual([item["id"] for item in localtube.get_moments(limit=1, hd="4k")], ["uhd"])
        stats = localtube.cheer_stats({"hd": "4k", "ct": "1"})
        self.assertEqual(stats["types"]["1"], {"cheers": 1, "videos": 1})
        self.assertEqual(stats["sel"], {"cheers": 1, "any": 1, "all": 1})
        self.assertEqual(localtube.cheer_pick({"hd": "4k", "ct": "1"})["id"], "uhd")
        self.assertEqual(localtube.handle_post("/api/cheerpick", {
            "hd": "4k", "ct": "1", "ids": ["hd", "uhd"]
        })["id"], "uhd")
        self.c.execute("UPDATE videos SET width=1920,height=1080 WHERE id='uhd'")
        self.c.commit()
        self.assertIsNone(localtube.random_video({"hd": "4k"})["id"])
        self.assertFalse(localtube.handle_post("/api/cheerpick", {
            "hd": "4k", "ct": "1", "ids": ["hd", "uhd"]
        })["ok"])

    def test_saved_list_filter_preserves_order_and_stored_entries(self):
        playlist_id = localtube.create_saved_playlist("Prueba")["id"]
        for vid in ("sd", "hd", "unknown", "portrait"):
            self.assertTrue(localtube.add_saved_playlist_video(playlist_id, vid)["ok"])
        self.c.execute("INSERT INTO playlist_items(playlist_id,video_id,position) VALUES(?, 'missing', 4)",
                       (playlist_id,))
        self.c.commit()
        query = {"id": str(playlist_id), "hd": "1", "limit": "1"}
        first = localtube.saved_playlist(query)
        second = localtube.saved_playlist({**query, "offset": "1"})
        self.assertEqual(first["playlist"]["count"], 2)
        self.assertEqual(first["playlist"]["available"], 2)
        self.assertEqual(first["playlist"]["total_count"], 5)
        self.assertEqual(first["playlist"]["total_available"], 4)
        self.assertEqual([first["items"][0]["id"], second["items"][0]["id"]], ["hd", "portrait"])
        self.assertEqual(localtube.saved_playlist({**query, "ids": "1", "limit": "10"})["items"],
                         ["hd", "portrait"])
        unfiltered = localtube.saved_playlist({"id": str(playlist_id)})
        self.assertEqual([item["id"] for item in unfiltered["items"]],
                         ["sd", "hd", "unknown", "portrait", "missing"])
        self.assertIsNone(unfiltered["items"][-1]["video"])

    def test_4k_saved_list_keeps_hidden_and_unavailable_entries(self):
        playlist_id = localtube.create_saved_playlist("4K")["id"]
        for vid in ("hd", "uhd", "unknown", "sd"):
            self.assertTrue(localtube.add_saved_playlist_video(playlist_id, vid)["ok"])
        self.c.execute("INSERT INTO playlist_items(playlist_id,video_id,position) VALUES(?, 'missing', 4)",
                       (playlist_id,))
        self.c.commit()
        result = localtube.saved_playlist({"id": str(playlist_id), "hd": "4k"})
        self.assertEqual((result["playlist"]["count"], result["playlist"]["total_count"]), (1, 5))
        self.assertEqual([item["id"] for item in result["items"]], ["uhd"])
        self.assertEqual(localtube.saved_playlist({"id": str(playlist_id), "hd": "4k", "ids": "1"})["items"],
                         ["uhd"])
        result = localtube.saved_playlist({"id": str(playlist_id)})
        self.assertEqual([item["id"] for item in result["items"]], ["hd", "uhd", "unknown", "sd", "missing"])
        self.assertIsNone(result["items"][-1]["video"])

    def test_splits_filter_videos_but_exclude_photos_and_unknown_resolution(self):
        folder = self.root / "tnsnames" / "clips"
        folder.mkdir(parents=True)
        for vid, width, height in (("split-hd", 1920, 1080), ("split-sd", 1280, 720),
                                   ("split-unknown", None, None)):
            path = folder / (vid + ".mp4")
            path.write_bytes(b"fixture")
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,duration,width,height) "
                "VALUES(?,?,'tnsnames',?,?,10,?,?)",
                (vid, str(path), vid, vid, width, height),
            )
        (folder / "photo.jpg").write_bytes(b"fixture")
        (folder / "unindexed.mp4").write_bytes(b"fixture")
        self.c.commit()
        with patch.object(localtube, "probe") as probe:
            items = localtube.split_media(["clips"], hd=True)
            probe.assert_not_called()
        self.assertEqual([Path(item["u"]).name for item in items], ["split-hd.mp4"])
        self.assertEqual(len(localtube.split_media(["clips"])), 5)

    def test_4k_split_filter_excludes_1080p_photos_and_unindexed_videos(self):
        folder = self.root / "tnsnames" / "clips"
        folder.mkdir(parents=True)
        for vid, width, height in (("4k", 3840, 2160), ("4k-vertical", 2160, 3840),
                                   ("1080p", 1920, 1080), ("unknown", None, None)):
            path = folder / (vid + ".mp4")
            path.write_bytes(b"fixture")
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,duration,width,height) "
                "VALUES(?,?,'tnsnames',?,?,10,?,?)",
                ("split-" + vid, str(path), vid, vid, width, height),
            )
        (folder / "photo.jpg").write_bytes(b"fixture")
        (folder / "unindexed.mp4").write_bytes(b"fixture")
        self.c.commit()
        with patch.object(localtube, "probe") as probe:
            items = localtube.split_media(["clips"], hd="4k")
            probe.assert_not_called()
        self.assertEqual({Path(item["u"]).name for item in items}, {"4k.mp4", "4k-vertical.mp4"})
        self.assertEqual(len(localtube.split_media(["clips"], hd=True)), 3)
        self.assertEqual(len(localtube.split_media(["clips"])), 6)

    def test_metadata_worker_fills_missing_dimensions_without_losing_duration(self):
        self.c.execute("UPDATE videos SET width=NULL,height=NULL WHERE id='hd'")
        self.c.commit()

        def probe(path):
            return (0, 1920, 1080) if path == str(self.paths["hd"]) else None

        with patch.object(localtube, "FFPROBE", "ffprobe"), patch.object(localtube, "probe", side_effect=probe), \
                patch.object(localtube.time, "sleep", side_effect=RuntimeError("worker stopped")):
            with self.assertRaisesRegex(RuntimeError, "worker stopped"):
                localtube.meta_worker()
        hd = self.c.execute("SELECT duration,width,height FROM videos WHERE id='hd'").fetchone()
        unknown = self.c.execute("SELECT duration,width,height FROM videos WHERE id='unknown'").fetchone()
        self.assertEqual(tuple(hd), (120, 1920, 1080))
        self.assertEqual(tuple(unknown), (120, None, None))

    def test_missing_files_do_not_block_other_resolution_probes(self):
        self.c.execute("UPDATE videos SET width=COALESCE(width,0),height=COALESCE(height,0)")
        self.c.execute("UPDATE videos SET width=NULL,height=NULL WHERE id='hd'")
        self.c.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,mtime,duration) "
            "VALUES(?,?,'channel',?,?,100,120)",
            (("offline-%02d" % i, str(self.root / ("offline-%02d.mp4" % i)), "offline", "offline")
             for i in range(30)),
        )
        self.c.commit()
        with patch.object(localtube, "FFPROBE", "ffprobe"), \
                patch.object(localtube, "probe", return_value=(120, 1920, 1080)) as probe, \
                patch.object(localtube.time, "sleep", side_effect=RuntimeError("worker stopped")):
            with self.assertRaisesRegex(RuntimeError, "worker stopped"):
                localtube.meta_worker()
        probe.assert_called_once_with(str(self.paths["hd"]))
        row = self.c.execute("SELECT width,height FROM videos WHERE id='hd'").fetchone()
        self.assertEqual(tuple(row), (1920, 1080))
        self.assertEqual(self.c.execute("SELECT COUNT(*) FROM videos WHERE id LIKE 'offline-%' "
                                        "AND width IS NULL AND height IS NULL").fetchone()[0], 30)

    def test_metadata_worker_retries_temporarily_unavailable_dimensions(self):
        self.c.execute("UPDATE videos SET width=COALESCE(width,0),height=COALESCE(height,0)")
        self.c.execute("UPDATE videos SET width=NULL,height=NULL WHERE id='hd'")
        self.c.commit()
        clock = [0]
        wakeups = iter((1, 301))

        def sleep(_):
            try:
                clock[0] = next(wakeups)
            except StopIteration:
                raise RuntimeError("worker stopped")

        with patch.object(localtube, "FFPROBE", "ffprobe"), \
                patch.object(localtube, "probe", side_effect=[None, (120, 1920, 1080)]) as probe, \
                patch.object(localtube.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(localtube.time, "sleep", side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, "worker stopped"):
                localtube.meta_worker()
        self.assertEqual(probe.call_count, 2)
        row = self.c.execute("SELECT duration,width,height FROM videos WHERE id='hd'").fetchone()
        self.assertEqual(tuple(row), (120, 1920, 1080))

    def test_metadata_worker_retries_immediately_when_failed_file_changes(self):
        self.c.execute("UPDATE videos SET width=COALESCE(width,0),height=COALESCE(height,0)")
        self.c.execute("UPDATE videos SET width=NULL,height=NULL WHERE id='hd'")
        self.c.commit()
        first_sleep = True

        def sleep(_):
            nonlocal first_sleep
            if not first_sleep:
                raise RuntimeError("worker stopped")
            first_sleep = False
            self.c.execute("UPDATE videos SET size=size+1,mtime=mtime+1 WHERE id='hd'")
            self.c.commit()

        with patch.object(localtube, "FFPROBE", "ffprobe"), \
                patch.object(localtube, "probe", side_effect=[None, (120, 1920, 1080)]) as probe, \
                patch.object(localtube.time, "sleep", side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, "worker stopped"):
                localtube.meta_worker()
        self.assertEqual(probe.call_count, 2)
        row = self.c.execute("SELECT duration,width,height FROM videos WHERE id='hd'").fetchone()
        self.assertEqual(tuple(row), (120, 1920, 1080))

    def test_metadata_worker_does_not_save_a_probe_after_the_file_changes(self):
        self.c.execute("UPDATE videos SET width=COALESCE(width,0),height=COALESCE(height,0)")
        self.c.execute("UPDATE videos SET width=NULL,height=NULL WHERE id='hd'")
        self.c.commit()
        calls = 0

        def probe(path):
            nonlocal calls
            calls += 1
            if calls == 1:
                self.c.execute("UPDATE videos SET size=size+1,mtime=mtime+1 WHERE id='hd'")
                self.c.commit()
                return 120, 3840, 2160
            raise RuntimeError("worker stopped")

        with patch.object(localtube, "FFPROBE", "ffprobe"), patch.object(localtube, "probe", side_effect=probe):
            with self.assertRaisesRegex(RuntimeError, "worker stopped"):
                localtube.meta_worker()
        row = self.c.execute("SELECT duration,width,height FROM videos WHERE id='hd'").fetchone()
        self.assertEqual(tuple(row), (120, None, None))

    def test_rescan_invalidates_resolution_when_file_changes_but_preserves_moves(self):
        localtube.scan()
        source = self.paths["hd"]
        old_id = localtube.vid_id(str(source))
        self.c.execute("UPDATE videos SET duration=120,width=1920,height=1080 WHERE id=?", (old_id,))
        self.c.commit()
        moved = source.with_name("moved_rwd.mp4")
        os.replace(source, moved)
        localtube.scan()
        moved_id = localtube.vid_id(str(moved))
        row = self.c.execute("SELECT duration,width,height FROM videos WHERE id=?", (moved_id,)).fetchone()
        self.assertEqual(tuple(row), (120, 1920, 1080))
        moved.write_bytes(b"different content")
        localtube.scan()
        row = self.c.execute("SELECT duration,width,height FROM videos WHERE id=?", (moved_id,)).fetchone()
        self.assertEqual(tuple(row), (120, None, None))

    def test_move_with_changed_mtime_does_not_inherit_stale_resolution(self):
        localtube.scan()
        source = self.paths["hd"]
        old_id = localtube.vid_id(str(source))
        self.c.execute("UPDATE videos SET duration=120,width=1920,height=1080 WHERE id=?", (old_id,))
        self.c.execute("INSERT INTO state(video_id,views) VALUES(?,3)", (old_id,))
        self.c.commit()
        destination = self.root / "other" / source.name
        destination.parent.mkdir()
        os.replace(source, destination)
        stat = destination.stat()
        os.utime(destination, (stat.st_atime, stat.st_mtime + 10))
        localtube.scan()
        new_id = localtube.vid_id(str(destination))
        row = self.c.execute(localtube.BASE_SELECT + "WHERE v.id=?", (new_id,)).fetchone()
        self.assertEqual((row["duration"], row["width"], row["height"]), (120, None, None))
        self.assertEqual(row["views"], 3)
        self.assertEqual(localtube.resolve_vid(old_id), new_id)

    def test_http_routes_forward_the_filter_to_catalog_and_cheers(self):
        self.c.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'Test',0)")
        self.c.executemany("INSERT INTO cheers(video_id,t,type) VALUES(?,10,1)", [("hd",), ("sd",)])
        self.c.executemany("INSERT INTO hype(video_id,t) VALUES(?,?)",
                           [("sd", 1), ("sd", 2), ("hd", 10)])
        self.c.commit()

        class FixtureHandler(localtube.Handler):
            def finish(self):
                try:
                    super().finish()
                finally:
                    conn = getattr(localtube._local, "conn", None)
                    if conn is not None:
                        conn.close()
                        localtube._local.conn = None

        server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        server.daemon_threads = False
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        base = "http://127.0.0.1:%d" % server.server_address[1]

        def get(path):
            with urlopen(base + path) as response:
                return json.load(response)

        self.assertEqual(set(get("/api/videos?hd=1&ids=1")["items"]), {"hd", "portrait", "uhd"})
        detail = get("/api/video/sd?hd=1&seed=0")
        self.assertEqual(detail["video"]["id"], "sd")
        self.assertEqual({item["id"] for item in detail["related"]}, {"hd", "portrait", "uhd"})
        cached_detail = get("/api/video/sd?hd=1&seed=0&related=0&score=0")
        self.assertEqual(cached_detail["related"], [])
        self.assertNotIn("score", cached_detail["video"])
        self.assertEqual([item["id"] for item in get("/api/moments?hd=1&limit=1")["items"]], ["hd"])
        self.assertEqual(get("/api/ctstats?hd=1&ct=1")["types"]["1"]["videos"], 1)
        self.assertEqual(get("/api/cheerpick?hd=1&ct=1")["id"], "hd")
        request = Request(base + "/api/cheerpick", data=json.dumps({
            "ids": ["hd", "sd"], "hd": "1", "ct": "1",
        }).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urlopen(request) as response:
            self.assertEqual(json.load(response)["id"], "hd")

        self.c.execute("INSERT INTO cheers(video_id,t,type) VALUES('uhd',30,1)")
        self.c.execute("INSERT INTO hype(video_id,t) VALUES('uhd',10)")
        self.c.commit()
        self.assertEqual(get("/api/videos?hd=4k&ids=1")["items"], ["uhd"])
        detail = get("/api/video/sd?hd=4k&seed=0")
        self.assertEqual(detail["video"]["id"], "sd")
        self.assertEqual([item["id"] for item in detail["related"]], ["uhd"])
        self.assertEqual([item["id"] for item in get("/api/moments?hd=4k&limit=1")["items"]], ["uhd"])
        self.assertEqual(get("/api/ctstats?hd=4k&ct=1")["types"]["1"]["videos"], 1)
        self.assertEqual(get("/api/cheerpick?hd=4k&ct=1")["id"], "uhd")
        self.assertEqual(get("/api/random-video?hd=4k&mode=pure")["id"], "uhd")
        request = Request(base + "/api/cheerpick", data=json.dumps({
            "ids": ["hd", "uhd"], "hd": "4k", "ct": "1",
        }).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urlopen(request) as response:
            self.assertEqual(json.load(response)["id"], "uhd")
        self.assertEqual([item["id"] for item in get("/api/moments?hd=0&limit=1")["items"]], ["sd"])
        self.assertIn("hd", {item["id"] for item in get("/api/video/sd?hd=0&seed=0")["related"]})

        playlist_id = localtube.create_saved_playlist("4K HTTP")["id"]
        for vid in ("hd", "uhd"):
            self.assertTrue(localtube.add_saved_playlist_video(playlist_id, vid)["ok"])
        playlist = get("/api/playlist?id=%s&hd=4k" % playlist_id)
        self.assertEqual([item["id"] for item in playlist["items"]], ["uhd"])

        folder = self.root / "tnsnames" / "clips"
        folder.mkdir(parents=True)
        for vid, width, height in (("split-4k", 3840, 2160), ("split-hd", 1920, 1080)):
            path = folder / (vid + ".mp4")
            path.write_bytes(b"fixture")
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,width,height) VALUES(?,?,'tnsnames',?,?,?,?)",
                (vid, str(path), vid, vid, width, height),
            )
        (folder / "photo.jpg").write_bytes(b"fixture")
        self.c.commit()
        self.assertEqual([Path(item["u"]).name for item in get("/api/splitmedia?f=clips&hd=4k")["items"]],
                         ["split-4k.mp4"])
        self.assertEqual({Path(item["u"]).name for item in get("/api/splitmedia?f=clips&hd=0")["items"]},
                         {"split-4k.mp4", "split-hd.mp4", "photo.jpg"})


if __name__ == "__main__":
    unittest.main()

import json
import sqlite3
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.request import Request, urlopen

import localtube
import test_channel_associations


class CheerPlaylistTests(test_channel_associations.ChannelAssociationsTests):
    def seed_cheers(self):
        self.c.executemany(
            "INSERT INTO cheer_types(id,name,pos) VALUES(?,?,?)",
            [(1, "first", 0), (2, "second", 1)],
        )
        self.c.executemany(
            "INSERT INTO cheers(video_id,t,type) VALUES(?,?,?)",
            [
                (self.ids["2jun"], 10, 1),
                (self.ids["2jun"], 30, 2),
                (self.ids["4mrna"], 20, 1),
                (self.ids["4mrna"], 35, 2),
                (self.ids["third"], 40, 1),
            ],
        )
        self.c.commit()

    def pick(self, **params):
        return localtube.handle_post("/api/cheerpick", params)

    def test_selection_only_uses_videos_in_the_current_playlist(self):
        self.seed_cheers()
        allowed = [self.ids["2jun"], self.ids["4mrna"]]
        for _ in range(30):
            result = self.pick(ids=allowed, ct="1")
            self.assertTrue(result["ok"], result)
            self.assertIn(result["id"], allowed)

    def test_empty_or_invalid_playlist_never_falls_back_to_the_library(self):
        self.seed_cheers()
        for params in ({}, {"ids": []}, {"ids": "not-a-list"}, {"ids": [None]}):
            with self.subTest(params=params):
                result = self.pick(**params)
                self.assertIsInstance(result, dict)
                self.assertFalse(result["ok"])
                self.assertTrue(result["error"])
        self.c.execute("DELETE FROM cheers WHERE video_id IN (?,?)",
                       (self.ids["2jun"], self.ids["4mrna"]))
        self.c.commit()
        result = self.pick(ids=[self.ids["2jun"], self.ids["4mrna"]])
        self.assertFalse(result["ok"])
        self.assertTrue(result["error"])

    def test_playlist_respects_type_top_unreviewed_and_split_exclusions(self):
        self.seed_cheers()
        self.c.execute(
            "UPDATE videos SET title='TOP clip',title_l='top clip',path=? WHERE id=?",
            (str(self.root / "4mrna" / "unreviewed.mp4"), self.ids["4mrna"]),
        )
        self.c.commit()
        result = self.pick(
            ids=list(self.ids.values()), ct="1", top="1", unrev="1",
            exclude=self.ids["third"],
        )
        self.assertEqual((result["ok"], result["id"], result["t"]),
                         (True, self.ids["4mrna"], 20))
        result = self.pick(
            ids=[self.ids["4mrna"]], ct="2", exclude=self.ids["4mrna"]
        )
        self.assertFalse(result["ok"])

    def test_current_cheer_is_avoided_unless_it_is_the_only_match(self):
        self.seed_cheers()
        params = {"ids": [self.ids["2jun"]], "ct": "1",
                  "vid": self.ids["2jun"], "t": 10}
        self.assertEqual(self.pick(**params)["t"], 10)
        self.c.execute("INSERT INTO cheers(video_id,t,type) VALUES(?,60,1)", (self.ids["2jun"],))
        self.c.commit()
        self.assertEqual(self.pick(**params)["t"], 60)

    def test_large_playlist_and_exclusions_fit_sqlite_variable_limit(self):
        self.seed_cheers()
        allowed = ["missing-%d" % n for n in range(9999)] + [self.ids["4mrna"]]
        excluded = ",".join(allowed[:1500])
        parameter_counts = []
        test = self

        class LimitedConnection:
            def execute(self, query, parameters=()):
                parameter_counts.append(len(parameters))
                test.assertLessEqual(len(parameters), 999)
                return test.c.execute(query, parameters)

        set_limit = getattr(self.c, "setlimit", None)
        previous_limit = set_limit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999) if set_limit else None
        try:
            with patch.object(localtube, "db", return_value=LimitedConnection()):
                result = self.pick(ids=allowed, ct="1", exclude=excluded)
        finally:
            if set_limit:
                set_limit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous_limit)
        self.assertGreater(len(parameter_counts), 1)
        self.assertGreaterEqual(max(parameter_counts), 900)
        self.assertEqual((result["ok"], result["id"]), (True, self.ids["4mrna"]))

    def test_random_choice_compares_candidates_across_batches(self):
        self.seed_cheers()
        allowed = [self.ids["2jun"]] + ["missing-%d" % n for n in range(899)] + [self.ids["4mrna"]]
        random_values = iter([100, -100])
        self.c.create_function("RANDOM", 0, lambda: next(random_values))
        result = self.pick(ids=allowed, ct="1")
        self.assertEqual((result["ok"], result["id"]), (True, self.ids["4mrna"]))

    def test_unrestricted_get_behavior_remains_available(self):
        self.seed_cheers()
        result = localtube.cheer_pick({
            "ct": "1", "exclude": ",".join([self.ids["2jun"], self.ids["4mrna"]])
        })
        self.assertEqual((result["ok"], result["id"]), (True, self.ids["third"]))

    def test_http_post_uses_the_playlist_in_the_json_body(self):
        self.seed_cheers()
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
        url = "http://127.0.0.1:%d/api/cheerpick" % server.server_address[1]
        body = json.dumps({"ids": [self.ids["4mrna"]], "ct": "2"}).encode("utf-8")
        request = Request(url, data=body, headers={"Content-Type": "application/json"})
        with urlopen(request) as response:
            result = json.load(response)
        self.assertEqual((result["ok"], result["id"], result["t"]),
                         (True, self.ids["4mrna"], 35))


if __name__ == "__main__":
    import unittest
    unittest.main()

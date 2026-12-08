import test_channel_associations
import localtube


class ChannelPlaylistTests(test_channel_associations.ChannelAssociationsTests):
    def test_best_moments_keep_only_the_most_viewed_bin_per_video(self):
        self.associate(["4mrna"])
        first, second, outside = (self.ids[name] for name in ("2jun", "4mrna", "third"))
        self.c.executemany("INSERT INTO heat(video_id,b,n) VALUES(?,?,?)", [
            (first, 0, 9), (first, 55, 9), (first, 20, 8),
            (second, 99, 9), (second, 10, 3), (outside, 40, 100),
        ])
        self.c.execute("INSERT INTO hidden(channel) VALUES('2jun')")
        self.c.commit()
        result = localtube.channel_best_moments({"channel": "4mrna"})
        self.assertTrue(result["ok"], result)
        self.assertCountEqual(result["items"], [
            {"id": first, "t": 0.0, "n": 9},
            {"id": second, "t": 118.8, "n": 9},
        ])
        self.assertEqual([item["n"] for item in result["items"]], [9, 9])

    def test_best_moments_do_not_fill_the_list_from_one_video(self):
        vid = self.ids["2jun"]
        self.c.executemany("INSERT INTO heat(video_id,b,n) VALUES(?,?,?)",
                           [(vid, b, b + 1) for b in range(80)])
        self.c.commit()
        result = localtube.channel_best_moments({"channel": "2jun"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["items"], [{"id": vid, "t": 94.8, "n": 80}])

    def test_best_moments_limit_to_fifty_after_selecting_one_per_video(self):
        self.c.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime,duration) "
            "VALUES(?,?,'2jun','clip','clip',1,1,100)",
            [("moment-%02d" % i, str(self.root / ("moment-%02d.mp4" % i))) for i in range(60)],
        )
        self.c.executemany("INSERT INTO heat(video_id,b,n) VALUES(?,?,?)",
                           [("moment-%02d" % i, b, 1000 - i - b) for i in range(60) for b in range(3)])
        self.c.commit()
        result = localtube.channel_best_moments({"channel": "2jun"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["items"], [
            {"id": "moment-%02d" % i, "t": 0.0, "n": 1000 - i} for i in range(50)
        ])

    def test_best_moments_rank_after_filters(self):
        self.associate(["4mrna"])
        first, second = self.ids["2jun"], self.ids["4mrna"]
        self.c.executemany("INSERT INTO heat(video_id,b,n) VALUES(?,?,?)", [
            (first, 25, 4), (second, 50, 20),
        ])
        self.c.execute("UPDATE videos SET title_l='top clip',width=3840,height=2160 WHERE id=?", (first,))
        self.c.execute("UPDATE videos SET path=? WHERE id=?", (str(self.root / "unreviewed.mp4"), first))
        self.c.execute("INSERT INTO cheer_types(id,name,pos) VALUES(1,'Test',0)")
        self.c.execute("INSERT INTO cheers(video_id,t,type) VALUES(?,2,1)", (first,))
        self.c.commit()
        for filters in ({"top": "1"}, {"unrev": "1"}, {"hd": "4k"}, {"ct": "1"}):
            with self.subTest(filters=filters):
                result = localtube.channel_best_moments({"channel": "4mrna", **filters})
                self.assertEqual(result["items"], [{"id": first, "t": 30.0, "n": 4}])

    def test_best_moments_require_channel_and_valid_watch_history(self):
        for channel in (None, "", " ", 3):
            self.assertFalse(localtube.channel_best_moments({"channel": channel})["ok"])
        vid = self.ids["2jun"]
        self.c.executemany("INSERT INTO heat(video_id,b,n) VALUES(?,?,?)", [
            (vid, -1, 100), (vid, 100, 100), (vid, 20, 0),
        ])
        self.c.commit()
        self.assertEqual(localtube.channel_best_moments({"channel": "2jun"})["items"], [])
        self.c.execute("INSERT INTO heat(video_id,b,n) VALUES(?,50,5)", (vid,))
        self.c.execute("UPDATE videos SET duration=0 WHERE id=?", (vid,))
        self.c.commit()
        self.assertEqual(localtube.channel_best_moments({"channel": "2jun"})["items"], [])
        self.assertEqual(localtube.channel_best_moments({"channel": "missing"})["items"], [])

    def test_video_detail_can_skip_cached_related_data_and_scores(self):
        detail = localtube.video_detail(self.ids["2jun"], "0", include_related=False, include_score=False)
        self.assertEqual(detail["related"], [])
        self.assertNotIn("score", detail["video"])
        self.assertNotIn("score_parts", detail["video"])
        self.assertEqual(detail["video"]["id"], self.ids["2jun"])

    def test_playlist_cards_keep_requested_order_and_video_details(self):
        self.associate()
        ids = [self.ids["third"], self.ids["2jun"], self.ids["4mrna"]]
        result = localtube.handle_post("/api/playlist-video-cards", {"ids": ids})
        self.assertTrue(result["ok"], result)
        self.assertEqual([item["id"] for item in result["items"]], ids)
        self.assertEqual([item["channel"] for item in result["items"]], ["third", "2jun", "4mrna"])
        self.assertTrue(all(item["title"] == "clip rwd" for item in result["items"]))

    def test_playlist_cards_reject_invalid_or_missing_videos(self):
        self.assertEqual(localtube.handle_post("/api/playlist-video-cards", {"ids": []}),
                         {"ok": True, "items": []})
        for ids in (None, "not-a-list", [None], [""], ["a"] * 101, [self.ids["2jun"], "missing"]):
            with self.subTest(ids=ids):
                result = localtube.handle_post("/api/playlist-video-cards", {"ids": ids})
                self.assertFalse(result["ok"])
                self.assertTrue(result["error"])

    def test_channel_random_id_pagination_includes_every_membership(self):
        self.associate(["4mrna"])
        count = 10003
        self.c.executemany(
            "INSERT INTO videos(id,path,channel,title,title_l,size,mtime) VALUES(?,?,?,?,?,1,1)",
            (("bulk-%05d" % i, str(self.root / ("bulk-%05d.mp4" % i)), "4mrna", "clip", "clip")
             for i in range(count)),
        )
        self.c.commit()
        query = {"channel": "4mrna", "sort": "random", "seed": "123", "limit": 10000, "ids": "1"}
        first = localtube.list_videos(query)
        second = localtube.list_videos({**query, "offset": 10000})
        ids = first["items"] + second["items"]
        self.assertEqual(first["total"], count + 2)
        self.assertEqual(second["total"], first["total"])
        self.assertEqual(len(first["items"]), 10000)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), count + 2)
        self.assertIn(self.ids["2jun"], ids)
        self.assertIn(self.ids["4mrna"], ids)
        self.assertNotIn(self.ids["third"], ids)

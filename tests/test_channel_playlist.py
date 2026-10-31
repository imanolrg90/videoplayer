import test_channel_associations
import localtube


class ChannelPlaylistTests(test_channel_associations.ChannelAssociationsTests):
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

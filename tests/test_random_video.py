from unittest.mock import patch

import localtube
import test_channel_associations


class RandomVideoTests(test_channel_associations.ChannelAssociationsTests):
    def test_random_pure_and_exclusion(self):
        excluded = self.ids["2jun"]
        with patch.object(localtube.random, "random") as chance:
            for _ in range(20):
                result = localtube.random_video({"mode": "pure", "exclude": excluded})
                self.assertTrue(result["ok"])
                self.assertNotEqual(result["id"], excluded)
                self.assertFalse(result["guided"])
            chance.assert_not_called()

    def test_guided_probability_boundary_and_favorite_channels(self):
        favorite = self.ids["4mrna"]
        self.c.execute("INSERT INTO state(video_id,liked) VALUES(?,10)", (favorite,))
        self.c.commit()
        with patch.object(localtube.random, "random", return_value=0.199):
            result = localtube.random_video({"mode": "guided"})
            self.assertEqual(result["id"], favorite)
            self.assertTrue(result["guided"])
        with patch.object(localtube.random, "random", return_value=0.20):
            self.assertFalse(localtube.random_video({"mode": "guided"})["guided"])

    def test_fallback_hidden_filters_empty_and_invalid(self):
        with patch.object(localtube.random, "random", return_value=0):
            self.assertFalse(localtube.random_video({"mode": "guided"})["guided"])
        self.c.execute("INSERT INTO hidden(channel,ts) VALUES('4mrna',1)")
        self.c.commit()
        for _ in range(20):
            self.assertNotEqual(localtube.random_video({})["id"], self.ids["4mrna"])
        self.assertIsNone(localtube.random_video({"top": "1"})["id"])
        self.assertFalse(localtube.random_video({"mode": "unknown"})["ok"])

    def test_guided_pool_uses_top_twenty_percent(self):
        for index in range(7):
            self.c.execute(
                "INSERT INTO videos(id,path,channel,title,title_l,size,mtime) VALUES(?,?,?,?,?,1,1)",
                ("extra%d" % index, "extra%d.mp4" % index, "channel%d" % index, "clip", "clip"),
            )
        self.c.executemany("INSERT INTO state(video_id,liked) VALUES(?,?)",
                           [(self.ids["4mrna"], 20), (self.ids["third"], 10),
                            (self.ids["2jun"], 1)])
        self.c.commit()
        with patch.object(localtube.random, "random", return_value=0):
            for _ in range(30):
                result = localtube.random_video({"mode": "guided"})
                self.assertIn(result["id"], [self.ids["4mrna"], self.ids["third"]])
                self.assertTrue(result["guided"])

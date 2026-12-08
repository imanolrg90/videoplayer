import localtube
import test_channel_associations


class CheerComboTests(test_channel_associations.ChannelAssociationsTests):
    def save(self, combos):
        if not self.c.execute("SELECT 1 FROM cheer_types").fetchone():
            self.c.executemany("INSERT INTO cheer_types(id,name,pos) VALUES(?,?,?)",
                               [(1, "uno", 0), (2, "dos", 1), (3, "tres", 2)])
            self.c.commit()
        self.vid = self.ids["2jun"]
        return localtube.handle_post("/api/ccombos", {"combos": combos})

    def test_save_requires_name_and_two_existing_types(self):
        r = self.save([
            {"name": "X", "types": [1, 2]},
            {"name": "solo uno", "types": [1]},
            {"name": "", "types": [1, 2]},
            {"name": "con borrado", "types": [1, 99]},
            {"name": "Y", "types": [3, 1, 3]},
        ])
        self.assertTrue(r["ok"], r)
        self.assertEqual([(x["name"], x["types"]) for x in r["ccombos"]], [("X", [1, 2]), ("Y", [3, 1])])
        self.assertEqual(localtube.video_detail(self.vid, "0")["ccombos"], r["ccombos"])

    def test_resave_keeps_ids_and_deletes_missing(self):
        first = self.save([{"name": "X", "types": [1, 2]}, {"name": "Y", "types": [2, 3]}])["ccombos"]
        second = self.save([{"id": first[1]["id"], "name": "Y2", "types": [2, 3]}])["ccombos"]
        self.assertEqual([(x["id"], x["name"]) for x in second], [(first[1]["id"], "Y2")])

    def test_save_allows_more_than_thirty_combos(self):
        combos = [{"name": "Combo %d" % i, "types": [1, 2]} for i in range(35)]
        result = self.save(combos)
        self.assertEqual(len(result["ccombos"]), len(combos))

    def test_shortcuts_persist_and_normalize_letters(self):
        first = self.save([{"name": "X", "types": [1, 2], "shortcut": "E"},
                           {"name": "Y", "types": [2, 3]}])["ccombos"]
        self.assertEqual([x["shortcut"] for x in first], ["e", ""])
        self.assertEqual(localtube.video_detail(self.vid, "0")["ccombos"], first)
        second = self.save([{**first[0], "shortcut": "!"}])["ccombos"]
        self.assertEqual(second[0]["id"], first[0]["id"])
        self.assertEqual(second[0]["shortcut"], "!")
        cleared = self.save([{**second[0], "shortcut": ""}])["ccombos"]
        self.assertEqual(cleared[0]["shortcut"], "")

    def test_invalid_and_reserved_shortcuts_do_not_change_saved_combos(self):
        first = self.save([{"name": "X", "types": [1, 2], "shortcut": "e"}])["ccombos"]
        for key in ("0", "9", "c", "C", "n", "N", "j", "f", "ñ", "a", "g", " ",
                    ",", ".", "<", ">", "?", "Escape", "ArrowLeft", "Enter", "ee", None, 7):
            with self.subTest(key=key):
                result = self.save([{"name": "Nuevo", "types": [1, 2], "shortcut": key}])
                self.assertFalse(result["ok"], result)
                self.assertTrue(result["error"])
                self.assertEqual(localtube.ccombo_list(), first)

    def test_duplicate_shortcuts_are_rejected_before_writing(self):
        first = self.save([{"name": "X", "types": [1, 2], "shortcut": "e"}])["ccombos"]
        result = self.save([{"name": "Y", "types": [1, 2], "shortcut": "d"},
                            {"name": "Z", "types": [2, 3], "shortcut": "D"}])
        self.assertFalse(result["ok"], result)
        self.assertEqual(localtube.ccombo_list(), first)

    def test_all_offered_shortcuts_can_be_saved(self):
        self.save([])
        keys = localtube.video_detail(self.vid, "0")["combo_keys"]
        result = self.save([{"name": "Combo %d" % i, "types": [1, 2], "shortcut": key}
                            for i, key in enumerate(keys)])
        self.assertTrue(result["ok"], result)
        self.assertEqual([x["shortcut"] for x in result["ccombos"]], list(keys))

    def test_shortcut_migration_preserves_existing_combos(self):
        self.save([])
        self.c.execute("DROP TABLE cheer_combos")
        self.c.execute("CREATE TABLE cheer_combos("
                       "id INTEGER PRIMARY KEY, name TEXT NOT NULL, types TEXT NOT NULL, pos INTEGER NOT NULL)")
        self.c.execute("INSERT INTO cheer_combos VALUES(7,'Anterior','1,2',0)")
        self.c.execute("PRAGMA user_version=5")
        self.c.commit()
        localtube.init_db()
        self.assertEqual(localtube.ccombo_list(), [
            {"id": 7, "name": "Anterior", "types": [1, 2], "shortcut": ""},
        ])
        localtube.init_db()
        self.assertEqual(self.c.execute("PRAGMA user_version").fetchone()[0], 6)

    def test_apply_at_time_inserts_all_types_in_same_second(self):
        combo = self.save([{"name": "X", "types": [1, 2]}])["ccombos"][0]
        r = localtube.handle_post("/api/cheer_combo", {"id": self.vid, "t": 42.5, "combo": combo["id"]})
        self.assertTrue(r["ok"], r)
        self.assertEqual(sorted((c["t"], c["type"]) for c in r["cheers"]), [(42.5, 1), (42.5, 2)])

    def test_create_cheer_with_optional_type(self):
        self.save([])
        first = localtube.handle_post("/api/cheer", {"id": self.vid, "t": 12, "type": 2})
        self.assertTrue(first["ok"], first)
        self.assertEqual([(c["t"], c["type"]) for c in first["cheers"]], [(12, 2)])
        second = localtube.handle_post("/api/cheer", {"id": self.vid, "t": 13})
        self.assertEqual([(c["t"], c["type"]) for c in second["cheers"]], [(12, 2), (13, None)])
        for invalid in (999, "bad"):
            result = localtube.handle_post("/api/cheer", {"id": self.vid, "t": 14, "type": invalid})
            self.assertFalse(result["ok"], result)
            self.assertEqual(len(localtube.cheer_list(self.vid)), 2)

    def test_apply_to_pending_cheer_reuses_it(self):
        combo = self.save([{"name": "X", "types": [2, 3]}])["ccombos"][0]
        hid = localtube.handle_post("/api/cheer", {"id": self.vid, "t": 7})["cheers"][0]["id"]
        r = localtube.handle_post("/api/cheer_combo", {"id": self.vid, "hid": hid, "combo": combo["id"]})
        self.assertTrue(r["ok"], r)
        self.assertEqual(len(r["cheers"]), 2)
        self.assertIn({"id": hid, "t": 7, "type": 2}, r["cheers"])
        self.assertEqual({c["type"] for c in r["cheers"]}, {2, 3})

    def test_deleted_type_drops_incomplete_combo(self):
        self.save([{"name": "X", "types": [1, 2]}, {"name": "Y", "types": [1, 2, 3]}])
        localtube.handle_post("/api/ctypes", {"types": [{"id": 1, "name": "uno"}, {"id": 3, "name": "tres"}]})
        self.assertEqual([(x["name"], x["types"]) for x in localtube.ccombo_list()], [("Y", [1, 3])])
        r = localtube.handle_post("/api/cheer_combo", {"id": self.vid, "t": 1, "combo": 999})
        self.assertFalse(r["ok"])

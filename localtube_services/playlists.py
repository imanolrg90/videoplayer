"""Listas de reproducción guardadas."""

import time


class PlaylistService:
    def __init__(self, app):
        self.app = app

    @staticmethod
    def _playlist_id(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, str):
            if len(value) > 19 or not value.isascii() or not value.isdecimal():
                return None
            value = int(value)
        if not isinstance(value, int) or not 0 < value <= 9223372036854775807:
            return None
        return value

    @staticmethod
    def _name(value):
        if not isinstance(value, str):
            return None
        name = value.strip()
        if not name or len(name) > 120 or any(ord(char) < 32 or ord(char) == 127 for char in name):
            return None
        return name

    @staticmethod
    def _metadata(c, playlist_id):
        return c.execute(
            "SELECT p.id,p.name,p.revision,COUNT(i.video_id) AS count,COUNT(v.id) AS available "
            "FROM playlists p LEFT JOIN playlist_items i ON i.playlist_id=p.id "
            "LEFT JOIN videos v ON v.id=i.video_id WHERE p.id=? GROUP BY p.id",
            (playlist_id,),
        ).fetchone()

    def saved_playlists(self):
        rows = self.app.db().execute(
            "SELECT p.id,p.name,p.revision,COUNT(i.video_id) AS count,COUNT(v.id) AS available "
            "FROM playlists p LEFT JOIN playlist_items i ON i.playlist_id=p.id "
            "LEFT JOIN videos v ON v.id=i.video_id GROUP BY p.id "
            "ORDER BY p.name COLLATE NOCASE,p.id"
        )
        return {"ok": True, "items": [dict(row) for row in rows]}

    def saved_playlist(self, query):
        app = self.app
        playlist_id = self._playlist_id(query.get("id"))
        if playlist_id is None:
            return {"ok": False, "error": "Lista no válida"}
        ids_only = query.get("ids") == "1"
        try:
            offset = int(query.get("offset", 0))
            limit = int(query.get("limit", 60))
        except (TypeError, ValueError):
            return {"ok": False, "error": "Paginación de la lista no válida"}
        maximum = 10000 if ids_only else 100
        if offset < 0 or offset > 9223372036854775807 or not 1 <= limit <= maximum:
            return {"ok": False, "error": "Paginación de la lista no válida"}
        filters = [condition for condition in (app.resolution_sql(query.get("hd")),
                   app.compatible_sql(query.get("compatible"))) if condition]
        resolution = " AND ".join(filters)
        c = app.db()
        with c:
            c.execute("BEGIN")
            metadata = self._metadata(c, playlist_id)
            if not metadata:
                return {"ok": False, "error": "Lista no encontrada"}
            if resolution:
                metadata = dict(metadata)
                metadata["total_count"] = metadata["count"]
                metadata["total_available"] = metadata["available"]
                count = c.execute(
                    "SELECT COUNT(*) FROM playlist_items i JOIN videos v ON v.id=i.video_id "
                    "WHERE i.playlist_id=? AND " + resolution, (playlist_id,)
                ).fetchone()[0]
                metadata["count"] = metadata["available"] = count
            join = " JOIN videos v ON v.id=i.video_id" if ids_only or resolution else ""
            filter_sql = " AND " + resolution if resolution else ""
            rows = c.execute(
                "SELECT i.video_id FROM playlist_items i" + join +
                " WHERE i.playlist_id=?" + filter_sql + " ORDER BY i.position,i.video_id LIMIT ? OFFSET ?",
                (playlist_id, limit, offset),
            ).fetchall()
            ids = [row["video_id"] for row in rows]
            if ids_only:
                items = ids
            elif ids:
                marks = ",".join("?" for _ in ids)
                videos = {
                    row["id"]: app.video_dict(row)
                    for row in c.execute(app.BASE_SELECT + "WHERE v.id IN (" + marks + ")", ids)
                }
                items = [{"id": vid, "video": videos.get(vid)} for vid in ids]
            else:
                items = []
            return {"ok": True, "playlist": dict(metadata), "items": items,
                    "library_version": app.status.get("library_version", 0)}

    def create_saved_playlist(self, value):
        name = self._name(value)
        if name is None:
            return {"ok": False, "error": "El nombre debe tener entre 1 y 120 caracteres"}
        c = self.app.db()
        with c:
            cursor = c.execute("INSERT INTO playlists(name,created_at) VALUES(?,?)", (name, time.time()))
        return {"ok": True, "id": cursor.lastrowid, "name": name}

    def rename_saved_playlist(self, raw_id, value):
        playlist_id = self._playlist_id(raw_id)
        name = self._name(value)
        if playlist_id is None:
            return {"ok": False, "error": "Lista no válida"}
        if name is None:
            return {"ok": False, "error": "El nombre debe tener entre 1 y 120 caracteres"}
        c = self.app.db()
        with c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT name FROM playlists WHERE id=?", (playlist_id,)).fetchone()
            if not row:
                return {"ok": False, "error": "Lista no encontrada"}
            if row["name"] != name:
                c.execute("UPDATE playlists SET name=?,revision=revision+1 WHERE id=?", (name, playlist_id))
        return {"ok": True, "id": playlist_id, "name": name}

    def delete_saved_playlist(self, raw_id):
        playlist_id = self._playlist_id(raw_id)
        if playlist_id is None:
            return {"ok": False, "error": "Lista no válida"}
        c = self.app.db()
        with c:
            c.execute("BEGIN IMMEDIATE")
            if not c.execute("SELECT 1 FROM playlists WHERE id=?", (playlist_id,)).fetchone():
                return {"ok": False, "error": "Lista no encontrada"}
            c.execute("DELETE FROM playlist_items WHERE playlist_id=?", (playlist_id,))
            c.execute("DELETE FROM playlists WHERE id=?", (playlist_id,))
        return {"ok": True}

    def add_saved_playlist_video(self, raw_id, raw_video_id):
        app = self.app
        playlist_id = self._playlist_id(raw_id)
        if playlist_id is None or not isinstance(raw_video_id, str) or not raw_video_id:
            return {"ok": False, "error": "Lista o vídeo no válido"}
        video_id = app.resolve_vid(raw_video_id)
        c = app.db()
        with c:
            c.execute("BEGIN IMMEDIATE")
            if not c.execute("SELECT 1 FROM playlists WHERE id=?", (playlist_id,)).fetchone():
                return {"ok": False, "error": "Lista no encontrada"}
            if not c.execute("SELECT 1 FROM videos WHERE id=?", (video_id,)).fetchone():
                return {"ok": False, "error": "Vídeo no encontrado"}
            position = c.execute(
                "SELECT COALESCE(MAX(position),-1)+1 FROM playlist_items WHERE playlist_id=?",
                (playlist_id,),
            ).fetchone()[0]
            cursor = c.execute(
                "INSERT OR IGNORE INTO playlist_items(playlist_id,video_id,position) VALUES(?,?,?)",
                (playlist_id, video_id, position),
            )
            added = cursor.rowcount
            if added:
                c.execute("UPDATE playlists SET revision=revision+1 WHERE id=?", (playlist_id,))
        return {"ok": True, "added": added}

    def add_saved_playlist_channel(self, raw_id, channel):
        playlist_id = self._playlist_id(raw_id)
        if playlist_id is None or not isinstance(channel, str) or not channel:
            return {"ok": False, "error": "Lista o canal no válido"}
        c = self.app.db()
        with c:
            c.execute("BEGIN IMMEDIATE")
            if not c.execute("SELECT 1 FROM playlists WHERE id=?", (playlist_id,)).fetchone():
                return {"ok": False, "error": "Lista no encontrada"}
            channel_ids = [row["id"] for row in c.execute(
                "SELECT v.id FROM videos v JOIN channel_memberships cm ON cm.video_id=v.id "
                "WHERE cm.channel=? ORDER BY v.mtime DESC,v.id", (channel,))]
            if not channel_ids:
                return {"ok": False, "error": "El canal no existe o no contiene vídeos"}
            existing = {row["video_id"] for row in c.execute(
                "SELECT video_id FROM playlist_items WHERE playlist_id=?", (playlist_id,))}
            ids = [video_id for video_id in channel_ids if video_id not in existing]
            position = c.execute(
                "SELECT COALESCE(MAX(position),-1)+1 FROM playlist_items WHERE playlist_id=?",
                (playlist_id,),
            ).fetchone()[0]
            c.executemany(
                "INSERT INTO playlist_items(playlist_id,video_id,position) VALUES(?,?,?)",
                ((playlist_id, video_id, position + index) for index, video_id in enumerate(ids)),
            )
            if ids:
                c.execute("UPDATE playlists SET revision=revision+1 WHERE id=?", (playlist_id,))
        return {"ok": True, "added": len(ids), "total": len(channel_ids)}

    def remove_saved_playlist_video(self, raw_id, video_id):
        playlist_id = self._playlist_id(raw_id)
        if playlist_id is None or not isinstance(video_id, str) or not video_id:
            return {"ok": False, "error": "Lista o vídeo no válido"}
        c = self.app.db()
        with c:
            c.execute("BEGIN IMMEDIATE")
            if not c.execute("SELECT 1 FROM playlists WHERE id=?", (playlist_id,)).fetchone():
                return {"ok": False, "error": "Lista no encontrada"}
            cursor = c.execute(
                "DELETE FROM playlist_items WHERE playlist_id=? AND video_id=?", (playlist_id, video_id))
            if not cursor.rowcount:
                return {"ok": False, "error": "El vídeo ya no está en la lista"}
            c.execute("UPDATE playlists SET revision=revision+1 WHERE id=?", (playlist_id,))
        return {"ok": True}

    def move_saved_playlist_video(self, raw_id, video_id, direction):
        playlist_id = self._playlist_id(raw_id)
        if (playlist_id is None or not isinstance(video_id, str) or not video_id or
                isinstance(direction, bool) or not isinstance(direction, int) or direction not in (-1, 1)):
            return {"ok": False, "error": "Movimiento de la lista no válido"}
        c = self.app.db()
        with c:
            c.execute("BEGIN IMMEDIATE")
            if not c.execute("SELECT 1 FROM playlists WHERE id=?", (playlist_id,)).fetchone():
                return {"ok": False, "error": "Lista no encontrada"}
            rows = c.execute(
                "SELECT video_id,position FROM playlist_items WHERE playlist_id=? ORDER BY position,video_id",
                (playlist_id,),
            ).fetchall()
            index = next((i for i, row in enumerate(rows) if row["video_id"] == video_id), -1)
            target = index + direction
            if index < 0:
                return {"ok": False, "error": "El vídeo ya no está en la lista"}
            if not 0 <= target < len(rows):
                return {"ok": False, "error": "El vídeo ya está en el extremo de la lista"}
            c.execute("UPDATE playlist_items SET position=? WHERE playlist_id=? AND video_id=?",
                      (rows[target]["position"], playlist_id, video_id))
            c.execute("UPDATE playlist_items SET position=? WHERE playlist_id=? AND video_id=?",
                      (rows[index]["position"], playlist_id, rows[target]["video_id"]))
            c.execute("UPDATE playlists SET revision=revision+1 WHERE id=?", (playlist_id,))
        return {"ok": True}

    def _move_playlist_video(self, c, old_id, new_id):
        if old_id == new_id:
            return
        rows = c.execute(
            "SELECT playlist_id,position FROM playlist_items WHERE video_id=?", (old_id,)).fetchall()
        for row in rows:
            playlist_id = row["playlist_id"]
            target = c.execute(
                "SELECT position FROM playlist_items WHERE playlist_id=? AND video_id=?",
                (playlist_id, new_id),
            ).fetchone()
            if target:
                c.execute("UPDATE playlist_items SET position=? WHERE playlist_id=? AND video_id=?",
                          (min(row["position"], target["position"]), playlist_id, new_id))
                c.execute("DELETE FROM playlist_items WHERE playlist_id=? AND video_id=?", (playlist_id, old_id))
            else:
                c.execute("UPDATE playlist_items SET video_id=? WHERE playlist_id=? AND video_id=?",
                          (new_id, playlist_id, old_id))
            c.execute("UPDATE playlists SET revision=revision+1 WHERE id=?", (playlist_id,))

    def _remove_playlist_video(self, c, video_id):
        c.execute(
            "UPDATE playlists SET revision=revision+1 WHERE id IN "
            "(SELECT playlist_id FROM playlist_items WHERE video_id=?)", (video_id,))
        c.execute("DELETE FROM playlist_items WHERE video_id=?", (video_id,))

    def _touch_playlist_videos(self, c, video_ids):
        for offset in range(0, len(video_ids), 900):
            batch = video_ids[offset:offset + 900]
            marks = ",".join("?" for _ in batch)
            c.execute(
                "UPDATE playlists SET revision=revision+1 WHERE id IN "
                "(SELECT playlist_id FROM playlist_items WHERE video_id IN (" + marks + "))", batch)

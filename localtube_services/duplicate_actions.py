"""Servicios de LocalTube: duplicate actions."""

import os
import time


class DuplicateActionsService:
    def __init__(self, app):
        self.app = app

    def list_duplicate_files(self, q):
        app = self.app
        sort = q.get("sort", "name")
        direction = "DESC" if q.get("direction", "asc").lower() == "desc" else "ASC"
        order_by = {
            "name": "path_name(d.path)",
            "folder": "path_parent_name(d.path)",
            "kind": "d.kind",
            "hash": "CASE WHEN d.sha256='' THEN 1 ELSE 0 END, d.sha256",
            "duration": "CASE WHEN v.duration IS NULL THEN 1 ELSE 0 END, v.duration",
            "size": "d.size",
            "resolution": "v.width * v.height",
            "modified": "d.mtime",
        }.get(sort, "path_name(d.path)")
        try:
            page = max(1, int(q.get("page", 1)))
            page_size = max(1, min(int(q.get("page_size", 50)), 200))
        except (TypeError, ValueError):
            page, page_size = 1, 50

        c = app.db()
        where, args = [], []
        for word in (q.get("q") or "").lower().split()[:8]:
            like = "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            where.append("(d.path LIKE ? ESCAPE '\\' OR d.sha256 LIKE ? ESCAPE '\\' OR d.kind LIKE ? ESCAPE '\\')")
            args += [like] * 3
        wsql = (" WHERE " + " AND ".join(where)) if where else ""
        from_sql = "FROM duplicate_files d LEFT JOIN videos v ON v.path=d.path COLLATE NOCASE" + wsql
        total = c.execute("SELECT COUNT(*) FROM duplicate_files d" + wsql, args).fetchone()[0]
        rows = c.execute(
            "SELECT d.file_id, d.path, d.kind, d.size, d.mtime, d.sha256, v.duration, v.width, v.height " + from_sql +
            " ORDER BY %s %s, d.file_id ASC LIMIT ? OFFSET ?" % (order_by, direction),
            args + [page_size, (page - 1) * page_size],
        ).fetchall()
        items = []
        for row in rows:
            items.append({
                "id": row["file_id"],
                "name": os.path.basename(row["path"]),
                "folder": os.path.basename(os.path.dirname(row["path"])),
                "path": row["path"],
                "kind": row["kind"],
                "sha256": row["sha256"] or "",
                "duration": row["duration"],
                "size": row["size"],
                "width": row["width"],
                "height": row["height"],
                "mtime": row["mtime"],
            })
        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": (total + page_size - 1) // page_size,
            "sort": sort if sort in order_by else "name",
            "direction": direction.lower(),
        }

    def duplicate_hash(self, file_id):
        """Calcula (o recalcula) el SHA-256 de un archivo concreto, ignorando la pausa de la búsqueda."""
        app = self.app
        c = app.db()
        row = c.execute("SELECT path, size, mtime FROM duplicate_files WHERE file_id=?", (file_id,)).fetchone()
        if not row:
            return {"ok": False, "error": "Archivo no encontrado"}
        path = row["path"]
        if not os.path.isfile(path) or not app._path_in_roots(path):
            return {"ok": False, "error": "Archivo no disponible"}
        with app._hashing_lock:
            if file_id in app._hashing_ids:
                return {"ok": False, "error": "Este archivo ya se está procesando"}
            app._hashing_ids.add(file_id)
        try:
            before = os.stat(path)
            sha = app._sha256_file(path, wait=False)
            after = os.stat(path)
            if after.st_size != before.st_size or after.st_mtime != before.st_mtime:
                return {"ok": False, "error": "El archivo cambió mientras se leía; inténtalo de nuevo"}
            if before.st_size != row["size"] or before.st_mtime != row["mtime"]:
                # Huellas visuales antiguas: vacías para que la búsqueda vuelva a analizarlas
                c.execute("UPDATE duplicate_files SET sha256=?, size=?, mtime=?, dhash='', vhashes='', checked_at=? "
                          "WHERE file_id=?", (sha, before.st_size, before.st_mtime, time.time(), file_id))
            else:
                c.execute("UPDATE duplicate_files SET sha256=?, checked_at=? WHERE file_id=?",
                          (sha, time.time(), file_id))
            c.commit()
            app._invalidate_duplicate_groups()
            return {"ok": True, "sha256": sha}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            with app._hashing_lock:
                app._hashing_ids.discard(file_id)

    def _find_exact_duplicate_survivor(self, path, allowed_ids=None):
        app = self.app
        c = app.db()
        source = c.execute(
            "SELECT file_id,kind,sha256 FROM duplicate_files WHERE path=? COLLATE NOCASE",
            (os.path.abspath(path),),
        ).fetchone()
        if not source:
            return None
        allowed = {str(file_id) for file_id in allowed_ids or [] if file_id}
        if source["sha256"]:
            candidates = c.execute(
                "SELECT file_id,path FROM duplicate_files WHERE sha256=? AND kind=? AND file_id<>? "
                "ORDER BY path COLLATE NOCASE",
                (source["sha256"], source["kind"], source["file_id"]),
            ).fetchall()
            for item in candidates:
                if (allowed and item["file_id"] not in allowed) or not os.path.isfile(item["path"]):
                    continue
                video = c.execute("SELECT id FROM videos WHERE path=? COLLATE NOCASE",
                                  (item["path"],)).fetchone()
                return {"path": item["path"], "file_id": item["file_id"],
                        "video_id": video["id"] if video else ""}
        for group in app.duplicate_groups():
            if group["match"] not in ("vídeos idénticos", "fotos idénticas", "archivos idénticos"):
                continue
            files = group["files"]
            if not any(item["id"] == source["file_id"] for item in files):
                continue
            candidates = sorted(
                (item for item in files if item["id"] != source["file_id"]
                 and (not allowed or item["id"] in allowed)
                 and os.path.isfile(item["path"])),
                key=lambda item: os.path.normcase(item["path"]),
            )
            for item in candidates:
                video = c.execute("SELECT id FROM videos WHERE path=? COLLATE NOCASE",
                                  (item["path"],)).fetchone()
                return {"path": item["path"], "file_id": item["id"],
                        "video_id": video["id"] if video else ""}
        return None

    def _transfer_split_filename_marks(self, source_path, target_path, target_video_id=""):
        app = self.app
        source_name = os.path.basename(source_path)
        target_name = os.path.basename(target_path)
        source_top = source_name.upper().startswith("TOP ")
        source_hype = bool(app.HYPE_RE.match(source_name))
        source_reviewed = "_rwd" in os.path.splitext(source_name)[0].lower()
        target_top = target_name.upper().startswith("TOP ")
        target_hype = bool(app.HYPE_RE.match(target_name))
        target_reviewed = "_rwd" in os.path.splitext(target_name)[0].lower()
        actions = []
        if source_top and not target_top:
            actions.append("/api/top")
        if source_hype and not target_hype:
            actions.append("/api/hypename")
        if source_reviewed and not target_reviewed:
            actions.append("/api/reviewed")

        if target_video_id:
            current_id = target_video_id
            current_path = target_path
            for action in actions:
                result = app.handle_post(action, {"id": current_id})
                if not result.get("ok"):
                    return {"ok": False, "error": result.get("error", "No se pudo transferir la marca")}
                current_id = result.get("new_id", current_id)
                row = app.db().execute("SELECT path FROM videos WHERE id=?", (current_id,)).fetchone()
                new_path = row["path"] if row else current_path
                app._merge_split_path_metadata(app.db(), current_path, new_path)
                current_path = new_path
            return {"ok": True, "path": current_path, "video_id": current_id}

        new_name = target_name
        if source_top and not target_top:
            new_name = "TOP " + new_name
        if source_hype and not target_hype:
            new_name = app.toggle_hype_name(new_name)
        if source_reviewed and not target_reviewed:
            stem, ext = os.path.splitext(new_name)
            new_name = stem + "_rwd" + ext
        if new_name == target_name:
            return {"ok": True, "path": target_path, "video_id": ""}
        new_path = os.path.join(os.path.dirname(target_path), new_name)
        if os.path.exists(new_path):
            return {"ok": False, "error": "Ya existe el elemento superviviente con las marcas que se van a transferir"}
        try:
            os.rename(target_path, new_path)
        except OSError as exc:
            return {"ok": False, "error": "No se pudieron transferir las marcas: %s" % exc}
        app._merge_split_path_metadata(app.db(), target_path, new_path)
        app._split_forget(target_path)
        app._split_forget(new_path)
        return {"ok": True, "path": new_path, "video_id": ""}

    def _merge_split_path_metadata(self, c, source_path, target_path):
        source_key = os.path.abspath(source_path).lower()
        target_key = os.path.abspath(target_path).lower()
        if source_key == target_key:
            return
        source_views = c.execute("SELECT views FROM smviews WHERE path=?", (source_key,)).fetchone()
        if source_views:
            target_views = c.execute("SELECT views FROM smviews WHERE path=?", (target_key,)).fetchone()
            total_views = (source_views["views"] or 0) + (
                (target_views["views"] or 0) if target_views else 0)
            c.execute("INSERT OR REPLACE INTO smviews(path,views) VALUES(?,?)", (target_key, total_views))
            c.execute("DELETE FROM smviews WHERE path=?", (source_key,))
        source_like = c.execute("SELECT ts FROM smlikes WHERE path=?", (source_key,)).fetchone()
        if source_like:
            target_like = c.execute("SELECT ts FROM smlikes WHERE path=?", (target_key,)).fetchone()
            latest_like = max(source_like["ts"], target_like["ts"] if target_like else 0)
            c.execute("INSERT OR REPLACE INTO smlikes(path,ts) VALUES(?,?)", (target_key, latest_like))
            c.execute("DELETE FROM smlikes WHERE path=?", (source_key,))

    def _merge_video_logs(self, c, source_id, target_id):
        if source_id == target_id:
            return
        c.execute(
            "INSERT INTO watch_log(day,hour,video_id,sec) "
            "SELECT day,hour,?,sec FROM watch_log WHERE video_id=? AND 1 "
            "ON CONFLICT(day,hour,video_id) DO UPDATE SET sec=watch_log.sec+excluded.sec",
            (target_id, source_id),
        )
        c.execute("DELETE FROM watch_log WHERE video_id=?", (source_id,))
        c.execute("UPDATE like_log SET video_id=? WHERE video_id=?", (target_id, source_id))

    def _merge_video_history(self, c, source_id, target_id):
        if source_id == target_id:
            return
        self.app._merge_video_logs(c, source_id, target_id)
        self.app._move_playlist_video(c, source_id, target_id)
        c.execute("INSERT OR IGNORE INTO video_channels(video_id,channel) "
                  "SELECT ?,channel FROM video_channels WHERE video_id=?", (target_id, source_id))
        source = c.execute(
            "SELECT views,progress,last_watched,liked,later,completed,bits FROM state WHERE video_id=?",
            (source_id,),
        ).fetchone()
        target = c.execute(
            "SELECT views,progress,last_watched,liked,later,completed,bits FROM state WHERE video_id=?",
            (target_id,),
        ).fetchone()
        if source and target:
            latest = source if (source["last_watched"] or 0) > (target["last_watched"] or 0) else target
            c.execute(
                "UPDATE state SET views=COALESCE(views,0)+?, liked=COALESCE(liked,0)+?, "
                "bits=COALESCE(bits,0)+?, "
                "later=MAX(COALESCE(later,0),?), progress=?, last_watched=?, completed=? WHERE video_id=?",
                (source["views"] or 0, source["liked"] or 0, source["bits"] or 0, source["later"] or 0,
                 latest["progress"], latest["last_watched"], latest["completed"] or 0, target_id),
            )
        elif source:
            c.execute(
                "INSERT INTO state(video_id,views,progress,last_watched,liked,later,completed,bits) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (target_id, source["views"], source["progress"], source["last_watched"],
                 source["liked"], source["later"], source["completed"], source["bits"] or 0),
            )
        c.execute("UPDATE hype SET video_id=? WHERE video_id=?", (target_id, source_id))
        c.execute("UPDATE cheers SET video_id=? WHERE video_id=?", (target_id, source_id))
        for row in c.execute("SELECT b,n FROM heat WHERE video_id=?", (source_id,)).fetchall():
            c.execute(
                "INSERT INTO heat(video_id,b,n) VALUES(?,?,?) "
                "ON CONFLICT(video_id,b) DO UPDATE SET n=heat.n+excluded.n",
                (target_id, row["b"], row["n"]),
            )
        c.execute("DELETE FROM heat WHERE video_id=?", (source_id,))

    def duplicate_delete(self, file_id, survivors=None):
        app = self.app
        c = app.db()
        row = c.execute("SELECT path,sha256 FROM duplicate_files WHERE file_id=?", (file_id,)).fetchone()
        if not row:
            return {"ok": False, "error": "Archivo no encontrado"}
        path = row["path"]
        if not os.path.isfile(path) or not app._path_in_roots(path):
            return {"ok": False, "error": "Archivo no disponible"}
        video = c.execute("SELECT id FROM videos WHERE path=? COLLATE NOCASE", (path,)).fetchone()
        transfer_to = ""
        transfer_path = ""
        if video:
            file_key = str(file_id)
            fragment_candidates = set()
            with app.fragment_lock:
                fragment_groups = app.fragment_state["ids"] or []
            for group_ids in fragment_groups:
                normalized = {str(item) for item in group_ids}
                if file_key in normalized:
                    fragment_candidates.update(normalized)
            for candidate in (str(item) for item in survivors or [] if item):
                if candidate == file_key:
                    continue
                candidate_file = c.execute(
                    "SELECT path,sha256 FROM duplicate_files WHERE file_id=?", (candidate,)
                ).fetchone()
                if not candidate_file or not (
                        (row["sha256"] and candidate_file["sha256"] == row["sha256"])
                        or candidate in fragment_candidates):
                    continue
                target = c.execute(
                    "SELECT id FROM videos WHERE path=? COLLATE NOCASE",
                    (candidate_file["path"],),
                ).fetchone()
                if target:
                    transfer_to = target["id"]
                    transfer_path = candidate_file["path"]
                    break
            result = app.handle_post("/api/delete", {"id": video["id"], "transfer_to": transfer_to})
            if not result.get("ok"):
                return result
        else:
            survivor = app._find_exact_duplicate_survivor(path, survivors)
            if survivor:
                transferred = app._transfer_split_filename_marks(path, survivor["path"], survivor["video_id"])
                if not transferred["ok"]:
                    return transferred
                transfer_path = transferred["path"]
            try:
                app.to_recycle_bin(path)
            except OSError as exc:
                return {"ok": False, "error": str(exc)}
            if transfer_path:
                app._merge_split_path_metadata(c, path, transfer_path)
                c.commit()
        c.execute("DELETE FROM duplicate_files WHERE file_id=?", (file_id,))
        c.commit()
        app._invalidate_duplicate_groups()
        if path.lower().endswith(app.ICO_EXT):
            app._ico_cache.clear()
        return {"ok": True, "transferred": bool(transfer_to or transfer_path)}

    def _path_in_roots(self, path):
        app = self.app
        full = os.path.abspath(path)
        for root in app.ROOTS:
            base = os.path.abspath(root)
            try:
                if os.path.commonpath([base, full]) == base:
                    return True
            except ValueError:
                continue
        return False

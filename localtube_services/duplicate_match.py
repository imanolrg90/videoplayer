"""Servicios de LocalTube: duplicate match."""

from array import array
import json
import os
import subprocess
import sys
import threading
import time


class DuplicateMatchService:
    def __init__(self, app):
        self.app = app

    def _hamming_components(self, image_rows):
        by_hash = {}
        for row in image_rows:
            if row["dhash"]:
                try:
                    value = int(row["dhash"], 16)
                except ValueError:
                    continue
                by_hash.setdefault(value, []).append(row)
        hashes = list(by_hash)
        parent = {value: value for value in hashes}

        def find(value):
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        root = None
        for value in hashes:
            if root is None:
                root = {"value": value, "children": {}}
                continue
            node = root
            while True:
                distance = (value ^ node["value"]).bit_count()
                if distance == 0:
                    union(value, node["value"])
                    break
                child = node["children"].get(distance)
                if child is None:
                    node["children"][distance] = {"value": value, "children": {}}
                    break
                node = child

        for value in hashes:
            candidates, stack = [], [root]
            while stack:
                node = stack.pop()
                distance = (value ^ node["value"]).bit_count()
                if distance <= 6 and value != node["value"]:
                    candidates.append(node["value"])
                low, high = max(1, distance - 6), distance + 6
                stack.extend(child for dist, child in node["children"].items() if low <= dist <= high)
            for candidate in candidates:
                union(value, candidate)

        components = {}
        for value, files in by_hash.items():
            components.setdefault(find(value), []).extend(files)
        return [files for files in components.values() if len({row["sha256"] for row in files}) > 1]

    def _shingle_key(self, hashes, position, band):
        shift = band * 16
        return ((band << 48) | (((hashes[position] >> shift) & 0xFFFF) << 32) |
                (((hashes[position + 1] >> shift) & 0xFFFF) << 16) | ((hashes[position + 2] >> shift) & 0xFFFF))

    def _video_fragment_groups(self, video_rows):
        app = self.app
        clips = []
        for row in video_rows:
            try:
                hashes = json.loads(row["vhashes"] or "[]")
            except (TypeError, ValueError):
                continue
            if len(hashes) >= 5 and len(set(hashes)) >= 3:
                clips.append((row, [int(value, 16) for value in hashes]))

        # Índice por tríos de fotogramas consecutivos: la misma banda de 16 bits en 3 fotogramas seguidos.
        # Los cubos enormes son escenas genéricas (negros, fundidos) y no discriminan.
        buckets = {}
        eligible = []
        for index, (_, hashes) in enumerate(clips):
            usable = [p for p, v in enumerate(hashes[:-2]) if 3 <= v.bit_count() <= 61]
            eligible.append(usable)
            for position in usable:
                entry = (index << 12) | min(position, 4095)
                for band in range(4):
                    key = app._shingle_key(hashes, position, band)
                    bucket = buckets.get(key)
                    if bucket is None:
                        bucket = buckets[key] = array("Q")
                    bucket.append(entry)

        matched = set()
        for short_index, (short_row, short_hashes) in enumerate(clips):
            required = max(4, int(len(short_hashes) * 0.65 + 0.999))
            usable = eligible[short_index]
            if len(usable) < 3 or len(short_hashes) > 4095:
                continue
            # Sondeos repartidos por todo el clip; los votos se confirman luego con la comprobación completa.
            count = min(len(usable), max(len(usable) - required + 1, 24))
            probes = [usable[(i * len(usable)) // count] for i in range(count)]
            votes = {}
            for short_position in probes:
                value = short_hashes[short_position]
                seen_entries = set()
                for band in range(4):
                    bucket = buckets.get(app._shingle_key(short_hashes, short_position, band))
                    if not bucket or len(bucket) > 400:
                        continue
                    for entry in bucket:
                        if entry in seen_entries:
                            continue
                        seen_entries.add(entry)
                        long_index = entry >> 12
                        if long_index == short_index:
                            continue
                        long_row, long_hashes = clips[long_index]
                        long_position = entry & 4095
                        if (value ^ long_hashes[long_position]).bit_count() > 8 or \
                                len(long_hashes) < len(short_hashes) or \
                                (short_row["sha256"] and long_row["sha256"] == short_row["sha256"]):
                            continue
                        key = (long_index, long_position - short_position)
                        votes[key] = votes.get(key, 0) + 1

            verified = set()
            for (long_index, offset) in votes:
                if long_index in verified or sum(votes.get((long_index, offset + d), 0) for d in (-1, 0, 1)) < 2:
                    continue
                long_hashes = clips[long_index][1]
                aligned = 0
                for position, value in enumerate(short_hashes):
                    if any(0 <= candidate < len(long_hashes) and
                           (value ^ long_hashes[candidate]).bit_count() <= 8
                           for candidate in (offset + position - 1, offset + position, offset + position + 1)):
                        aligned += 1
                if aligned >= required:
                    matched.add(tuple(sorted((short_index, long_index))))
                    verified.add(long_index)

        parents = list(range(len(clips)))

        def find(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        for first, second in matched:
            root_first, root_second = find(first), find(second)
            if root_first != root_second:
                parents[root_second] = root_first

        groups = {}
        for first, second in matched:
            root = find(first)
            groups.setdefault(root, set()).update((first, second))
        return [[clips[index][0] for index in indexes] for indexes in groups.values()]

    def _video_fingerprint(self):
        app = self.app
        row = app.db().execute("SELECT COUNT(*), COALESCE(MAX(checked_at),0), COALESCE(SUM(size),0) "
                           "FROM duplicate_files WHERE kind='video'").fetchone()
        return [row[0], row[1], row[2], 1]

    def _fragment_worker(self, out_path):
        app = self.app
        rows = app.db().execute("SELECT file_id,sha256,vhashes FROM duplicate_files WHERE kind='video'").fetchall()
        groups = [[row["file_id"] for row in files] for files in app._video_fragment_groups(rows)]
        with open(out_path, "w", encoding="utf-8") as out:
            json.dump(groups, out)

    def _fragment_job(self, key):
        app = self.app
        out_path = str(app.DATA_DIR / "video_fragments.tmp")
        app.status["duplicate_fragments_computing"] = True
        try:
            flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if os.name == "nt" else 0
            proc = subprocess.run([sys.executable, os.path.abspath(app.__file__), "--fragment-worker", out_path],
                                  creationflags=flags, capture_output=True)
            if proc.returncode != 0:
                app.status["duplicate_error"] = "Fallo al comparar fragmentos: " + proc.stderr.decode("utf-8", "replace")[-200:]
                return
            with open(out_path, encoding="utf-8") as src:
                groups = json.load(src)
            with app.fragment_lock:
                app.fragment_state.update(ids=groups, key=key, done_at=time.time())
            with open(app.FRAGMENT_FILE, "w", encoding="utf-8") as dst:
                json.dump({"key": key, "groups": groups}, dst)
            app._invalidate_duplicate_groups()
        except (OSError, ValueError) as exc:
            app.status["duplicate_error"] = "Fallo al comparar fragmentos: %s" % exc
        finally:
            with app.fragment_lock:
                app.fragment_state["computing"] = False
            app.status["duplicate_fragments_computing"] = False

    def _ensure_video_fragments(self):
        app = self.app
        with app.fragment_lock:
            if not app.fragment_state["loaded"]:
                app.fragment_state["loaded"] = True
                try:
                    with open(app.FRAGMENT_FILE, encoding="utf-8") as src:
                        saved = json.load(src)
                    app.fragment_state.update(ids=saved["groups"], key=saved["key"])
                except (OSError, ValueError, KeyError):
                    pass
            if app.fragment_state["computing"] or not app.FFMPEG or app.is_video_playing():
                return
            key = app._video_fingerprint()
            if key == app.fragment_state["key"]:
                return
            if (app.status.get("duplicate_scanning") and app.fragment_state["ids"] is not None
                    and time.time() - app.fragment_state["done_at"] < 600):
                return
            app.fragment_state["computing"] = True
        threading.Thread(target=app._fragment_job, args=(key,), daemon=True).start()

    def duplicate_groups(self):
        app = self.app
        with app.duplicate_groups_cache_lock:
            if app.duplicate_groups_cache is not None:
                return app.duplicate_groups_cache
            cache_version = app.duplicate_groups_cache_version
        app._ensure_video_fragments()

        rows = app.db().execute("SELECT file_id,path,kind,size,mtime,sha256,dhash,vhashes FROM duplicate_files").fetchall()
        exact = {}
        photos = []
        videos = []
        for row in rows:
            if row["sha256"]:
                exact.setdefault(row["sha256"], []).append(row)
            if row["kind"] == "foto":
                photos.append(row)
            elif row["kind"] == "video":
                videos.append(row)

        video_info = {row["path"]: (row["id"], row["duration"])
                      for row in app.db().execute("SELECT id,path,duration FROM videos")}
        video_ids = {path: info[0] for path, info in video_info.items()}
        groups, similar_ids = [], set()

        def group_item(row):
            kind = row["kind"]
            return {"id": row["file_id"], "name": os.path.basename(row["path"]), "path": row["path"],
                    "kind": kind, "size": row["size"], "mtime": row["mtime"],
                    "vid": video_ids.get(row["path"], "") if kind == "video" else "",
                    "duration": video_info[row["path"]][1] if kind == "video" and row["path"] in video_info else None,
                    "src": ("/duplicate-media/" + row["file_id"]) if kind in ("foto", "icono") else
                           ("/thumb/" + video_ids[row["path"]] + ".jpg" if row["path"] in video_ids else "")}

        for files in app._hamming_components(photos):
            similar_ids.update(row["file_id"] for row in files)
            groups.append({"match": "parecidas", "files": [group_item(row) for row in files],
                           "size": sum(row["size"] for row in files)})
        by_id = {row["file_id"]: row for row in videos}
        with app.fragment_lock:
            saved_fragments = app.fragment_state["ids"] or []
        fragment_groups = []
        for ids in saved_fragments:
            files = [by_id[i] for i in ids if i in by_id]
            if len(files) > 1:
                fragment_groups.append(files)
        for files in fragment_groups:
            groups.append({"match": "vídeos con fragmentos coincidentes",
                           "files": [group_item(row) for row in files],
                           "size": sum(row["size"] for row in files)})
        for files in exact.values():
            if len(files) < 2 or all(row["file_id"] in similar_ids for row in files):
                continue
            kind = "fotos idénticas" if all(row["kind"] == "foto" for row in files) else \
                   "vídeos idénticos" if all(row["kind"] == "video" for row in files) else \
                   "iconos idénticos" if all(row["kind"] == "icono" for row in files) else "archivos idénticos"
            groups.append({"match": kind, "files": [group_item(row) for row in files],
                           "size": sum(row["size"] for row in files)})
        groups.sort(key=lambda group: -group["size"])
        with app.duplicate_groups_cache_lock:
            if cache_version == app.duplicate_groups_cache_version:
                app.duplicate_groups_cache = groups
        return groups

    def _pair_key(self, a, b):
        return "%s:%s" % ((a, b) if a <= b else (b, a))

    def duplicate_groups_view(self):
        """Grupos sin los descartados y con datos de gusto (top, cheers, hype, me gusta) actualizados."""
        app = self.app
        with app.duplicate_groups_cache_lock:
            cache_version = app.duplicate_groups_cache_version
        with app.duplicate_view_cache_lock:
            cached = app.duplicate_view_cache
            if cached["value"] is not None and cached["version"] == cache_version and \
                    time.time() - cached["at"] < 3:
                return cached["value"]
        c = app.db()
        dismissed = {row[0] for row in c.execute("SELECT key FROM duplicate_dismissed")}
        nonmatches = {row[0] for row in c.execute("SELECT key FROM duplicate_nonmatches")}
        result, hidden = [], 0
        missing = set()
        for group in app.duplicate_groups():
            present = []
            for f in group["files"]:
                if f["id"] in missing or not f.get("path") or not os.path.isfile(f["path"]):
                    missing.add(f["id"])
                else:
                    present.append(f)
            if len(present) < 2:
                continue
            files = {f["id"]: f for f in present}
            ids = list(files)
            parent = {file_id: file_id for file_id in ids}
            has_dismissed = False

            def find(file_id):
                while parent[file_id] != file_id:
                    parent[file_id] = parent[parent[file_id]]
                    file_id = parent[file_id]
                return file_id

            for i, id_a in enumerate(ids):
                for id_b in ids[i + 1:]:
                    key = app._pair_key(id_a, id_b)
                    has_dismissed = has_dismissed or key in dismissed
                    if key in dismissed or key in nonmatches:
                        continue
                    root_a, root_b = find(id_a), find(id_b)
                    if root_a != root_b:
                        parent[root_b] = root_a
            components = {}
            for file_id in ids:
                components.setdefault(find(file_id), []).append(file_id)
            visible = [members for members in components.values() if len(members) > 1]
            if has_dismissed:
                hidden += 1
            for members in visible:
                result.append(dict(group, files=[files[file_id] for file_id in members],
                                   size=sum(files[file_id]["size"] for file_id in members)))
        vids = sorted({f["vid"] for g in result for f in g["files"] if f.get("vid")})
        stats = {}
        for start in range(0, len(vids), 500):
            part = vids[start:start + 500]
            marks = ",".join("?" * len(part))
            for row in c.execute(
                    "SELECT v.id, v.title_l, COALESCE(v.width,0) AS width, COALESCE(v.height,0) AS height, "
                    "COALESCE(s.liked,0) AS liked, COALESCE(s.views,0) AS views, "
                    "(SELECT COUNT(*) FROM hype h WHERE h.video_id=v.id) AS hype, "
                    "(SELECT COUNT(*) FROM cheers ch WHERE ch.video_id=v.id) AS cheers, "
                    "(SELECT COALESCE(SUM(n),0)*2 FROM heat t WHERE t.video_id=v.id) AS wsec "
                    "FROM videos v LEFT JOIN state s ON s.video_id=v.id WHERE v.id IN (%s)" % marks, part):
                stats[row["id"]] = {
                    "top": " top " in (" %s " % row["title_l"]),
                    "width": row["width"], "height": row["height"], "liked": row["liked"],
                    "views": row["views"], "hype": row["hype"], "cheers": row["cheers"],
                    "wsec": row["wsec"],
                }
        out = []
        if missing:
            c.executemany("DELETE FROM duplicate_files WHERE file_id=?", [(i,) for i in missing])
            c.commit()
            app._invalidate_duplicate_groups()
        for group in result:
            files = [dict(f, stats=stats.get(f.get("vid"))) for f in group["files"]]
            def keep_rank(file):
                item_stats = file.get("stats") or {}
                path_parts = file["path"].replace("\\", "/").split("/")
                resolution = item_stats.get("width", 0) * item_stats.get("height", 0)
                rating = (
                    int(bool(item_stats.get("top"))),
                    item_stats.get("liked", 0),
                    item_stats.get("cheers", 0),
                    item_stats.get("hype", 0),
                    item_stats.get("wsec", 0),
                    item_stats.get("views", 0),
                )
                in_down = any(part.casefold() == "down" for part in path_parts)
                return int(not in_down), resolution, rating, file["size"], file["id"]

            recommended_delete = min(files, key=keep_rank)["id"] if len(files) > 1 else None
            out.append(dict(group, files=files, recommended_delete=recommended_delete))
        result = (out, hidden)
        with app.duplicate_view_cache_lock:
            app.duplicate_view_cache.update(at=time.time(), version=cache_version, value=result)
        return result

    def duplicate_dismiss(self, ids):
        app = self.app
        ids = sorted({str(i) for i in ids if i})
        if len(ids) < 2 or len(ids) > 200:
            return {"ok": False, "error": "Grupo no válido"}
        c = app.db()
        now = time.time()
        c.executemany("INSERT OR IGNORE INTO duplicate_dismissed(key, ts) VALUES(?,?)",
                      [(app._pair_key(ids[i], ids[j]), now) for i in range(len(ids)) for j in range(i + 1, len(ids))])
        c.commit()
        app._invalidate_duplicate_groups()
        return {"ok": True}

    def duplicate_keep(self, ids):
        """El usuario quiere conservar todos: los pares quedan como no repetidos y no vuelven a proponerse."""
        app = self.app
        ids = sorted({str(i) for i in ids if i})
        if len(ids) < 2 or len(ids) > 200:
            return {"ok": False, "error": "Grupo no válido"}
        keys = [app._pair_key(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]
        now = time.time()
        c = app.db()
        with c:
            c.executemany("INSERT OR REPLACE INTO duplicate_nonmatches(key, ts) VALUES(?,?)",
                          [(key, now) for key in keys])
            c.executemany("DELETE FROM duplicate_dismissed WHERE key=?", [(key,) for key in keys])
        app._invalidate_duplicate_groups()
        return {"ok": True}

    def duplicate_restore_dismissed(self):
        app = self.app
        c = app.db()
        c.execute("DELETE FROM duplicate_dismissed")
        c.commit()
        app._invalidate_duplicate_groups()
        return {"ok": True}

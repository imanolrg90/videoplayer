"""Servicios de LocalTube: catalog."""

import math
import os
import re
import time
from datetime import date


# Teclas imprimibles libres en el reproductor y Splits; las letras no distinguen mayusculas.
COMBO_KEYS = tuple("deopuvxz") + tuple("!\"#$%&'()*+-/:;=@[\\]^_`{|}~")


class CatalogService:
    def __init__(self, app):
        self.app = app

    def _progress_expired(self, last_watched, now=None):
        app = self.app
        now = time.time() if now is None else now
        return last_watched is None or now - last_watched >= app.CONTINUE_WATCHING_TTL

    def video_dict(self, r, full=False, include_score=True):
        app = self.app
        d = {k: r[k] for k in ("id", "title", "channel", "size", "mtime", "duration", "width", "height",
                               "views", "progress", "last_watched", "liked", "later", "completed", "bits", "hype", "wsec")}
        if app._progress_expired(d["last_watched"]):
            d["progress"] = 0
        d["duration"] = d["duration"] or 0
        d["ext"] = os.path.splitext(r["path"])[1].lower()
        d["cheers"] = r["cheer_count"]
        if include_score:
            d["score"] = round(app.best_scores().get(r["id"], 0.0), 2)
            d["score_parts"] = {k: round(x, 2) for k, x in app._best_cache["parts"].get(r["id"], {}).items()}
        d["transcode"] = d["ext"] in app.ALWAYS_TRANSCODE
        if full:
            d["path"] = r["path"]
        return d

    def _filtered_query(self, q, where, args):
        app = self.app
        ranges = {
            "views": ("COALESCE(s.views,0)", "visualizaciones", True),
            "watch": ("(SELECT COALESCE(SUM(t.n),0)*2 FROM heat t WHERE t.video_id=v.id)", "segundos vistos", False),
            "duration": ("COALESCE(v.duration,0)", "duración", False),
            "bits": ("COALESCE(s.bits,0)", "Bits", True),
            "hype": ("(SELECT COUNT(*) FROM hype h WHERE h.video_id=v.id)", "Hype", True),
            "cheers": ("(SELECT COUNT(*) FROM cheers ch WHERE ch.video_id=v.id)", "Cheers", True),
            "likes": ("MAX(COALESCE(s.liked,0),0)", "Me gusta", True),
            "size_mb": ("COALESCE(v.size,0)/1048576.0", "tamaño en MB", False),
            "width": ("COALESCE(v.width,0)", "anchura", True),
            "height": ("COALESCE(v.height,0)", "altura", True),
            "progress": ("CASE WHEN s.last_watched>=? THEN COALESCE(s.progress,0) ELSE 0 END", "progreso guardado", False),
        }
        for key, (expression, label, integer) in ranges.items():
            bounds = {}
            for bound, operator in (("min", ">="), ("max", "<=")):
                raw = q.get("f_%s_%s" % (key, bound))
                if raw in (None, ""):
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    return "El filtro de %s debe ser numérico." % label
                if (not math.isfinite(value) or value < 0 or
                        integer and (not value.is_integer() or value > 9223372036854775807)):
                    return "El filtro de %s debe ser un número válido%s." % (
                        label, " entero y no negativo" if integer else " no negativo")
                bounds[bound] = value
                if key == "progress":
                    args.append(time.time() - app.CONTINUE_WATCHING_TTL)
                where.append(expression + " " + operator + " ?")
                args.append(int(value) if integer else value)
            if bounds.get("min") is not None and bounds.get("max") is not None and bounds["min"] > bounds["max"]:
                return "El mínimo de %s no puede superar el máximo." % label

        selectors = {
            "f_seen": {
                "yes": "COALESCE(s.views,0)>0",
                "no": "COALESCE(s.views,0)=0",
            },
            "f_completed": {
                "yes": "COALESCE(s.completed,0)=1",
                "no": "COALESCE(s.completed,0)=0",
            },
            "f_later": {
                "yes": "COALESCE(s.later,0)=1",
                "no": "COALESCE(s.later,0)=0",
            },
            "f_liked": {
                "yes": "COALESCE(s.liked,0)>0",
                "no": "COALESCE(s.liked,0)=0",
                "disliked": "COALESCE(s.liked,0)<0",
            },
            "f_top": {
                "yes": app.TOP_SQL,
                "no": "NOT " + app.TOP_SQL,
            },
            "f_review": {
                "reviewed": "NOT " + app.UNREV_SQL,
                "unreviewed": app.UNREV_SQL,
            },
            "f_cheer_presence": {
                "yes": "EXISTS(SELECT 1 FROM cheers ch WHERE ch.video_id=v.id)",
                "no": "NOT EXISTS(SELECT 1 FROM cheers ch WHERE ch.video_id=v.id)",
            },
        }
        for key, values in selectors.items():
            selected = q.get(key, "")
            if selected and selected != "all":
                condition = values.get(selected)
                if not condition:
                    return "La opción seleccionada para %s no es válida." % key[2:]
                where.append(condition)

        hd = q.get("f_hd", "")
        if hd:
            if hd not in ("1", "4k"):
                return "La resolución seleccionada no es válida."
            where.append(app.resolution_sql(hd))

        dates = {}
        date_filters = (
            ("f_date_from", ">=", "date(v.mtime,'unixepoch','localtime')"),
            ("f_date_to", "<=", "date(v.mtime,'unixepoch','localtime')"),
            ("f_watched_from", ">=", "date(s.last_watched,'unixepoch','localtime')"),
            ("f_watched_to", "<=", "date(s.last_watched,'unixepoch','localtime')"),
        )
        for key, operator, expression in date_filters:
            raw = q.get(key, "")
            if raw:
                try:
                    selected_date = date.fromisoformat(raw)
                except (TypeError, ValueError):
                    return "La fecha debe tener el formato AAAA-MM-DD."
                dates[key] = selected_date
                where.append(expression + " " + operator + " ?")
                args.append(selected_date.isoformat())
        for start, end, label in (
            ("f_date_from", "f_date_to", "modificación"),
            ("f_watched_from", "f_watched_to", "reproducción"),
        ):
            if dates.get(start) and dates.get(end) and dates[start] > dates[end]:
                return "La fecha inicial de %s no puede ser posterior a la final." % label

        extension = q.get("f_extension", "").strip().lower().lstrip(".")
        if extension:
            if not re.fullmatch(r"[a-z0-9]{1,8}", extension):
                return "La extensión del archivo no es válida."
            where.append("LOWER(v.path) LIKE ?")
            args.append("%." + extension)

        raw_types = q.get("f_cheer_types", "")
        if raw_types:
            parts = raw_types.split(",")
            if len(parts) > 50 or any(not part.isdigit() or int(part) <= 0 for part in parts):
                return "La selección de tipos de Cheer no es válida."
            type_ids = list(dict.fromkeys(int(part) for part in parts))
            marks = ",".join("?" for _ in type_ids)
            found = {row[0] for row in app.db().execute(
                "SELECT id FROM cheer_types WHERE id IN (%s)" % marks, type_ids
            )}
            if found != set(type_ids):
                return "Uno o más tipos de Cheer ya no existen."
            mode = q.get("f_cheer_mode", "any")
            if mode not in ("any", "all"):
                return "El modo de selección de Cheers no es válido."
            if mode == "any":
                where.append(
                    "EXISTS(SELECT 1 FROM cheers ch WHERE ch.video_id=v.id AND ch.type IN (%s))" % marks
                )
                args.extend(type_ids)
            else:
                where.append(
                    "(SELECT COUNT(DISTINCT ch.type) FROM cheers ch "
                    "WHERE ch.video_id=v.id AND ch.type IN (%s))=?" % marks
                )
                args.extend(type_ids)
                args.append(len(type_ids))
        return None

    def list_videos(self, q):
        app = self.app
        lst = q.get("list", "all")
        sort = q.get("sort") or {
            "continue": "watched", "history": "watched", "hyped": "hype",
            "delete-recommended": "delete-recommended",
        }.get(lst, "recent")
        seed = q.get("seed", "0")
        where, args = [], []
        if lst == "continue":
            where.append("COALESCE(s.progress,0)>5 AND COALESCE(s.completed,0)=0 AND s.last_watched>=?")
            args.append(time.time() - app.CONTINUE_WATCHING_TTL)
        elif lst == "history":
            where.append("s.last_watched IS NOT NULL")
        elif lst == "later":
            where.append("COALESCE(s.later,0)=1")
        elif lst == "liked":
            where.append("COALESCE(s.liked,0)>0")
        elif lst == "hyped":
            where.append("EXISTS(SELECT 1 FROM hype h WHERE h.video_id=v.id)")
        elif lst == "no-cheers":
            where.append("NOT EXISTS(SELECT 1 FROM cheers ch WHERE ch.video_id=v.id)")
        elif lst == "subs":
            where.append("EXISTS(SELECT 1 FROM channel_memberships cm JOIN subs ON subs.channel=cm.channel "
                         "WHERE cm.video_id=v.id)")
        elif lst == "unrev":
            where.append("rwd(v.path)=0")
        elif lst == "delete-recommended":
            where.append(
                "(COALESCE(s.liked,0)<0 OR ("
                "COALESCE(s.views,0)>0 AND COALESCE(s.completed,0)=0 "
                "AND COALESCE(s.liked,0)=0 AND COALESCE(s.later,0)=0 "
                "AND NOT EXISTS(SELECT 1 FROM hype h WHERE h.video_id=v.id) "
                "AND NOT EXISTS(SELECT 1 FROM cheers ch WHERE ch.video_id=v.id) "
                "AND COALESCE(v.duration,0)>=30 "
                "AND (SELECT COALESCE(SUM(t.n),0)*2 FROM heat t WHERE t.video_id=v.id)"
                "<MIN(60.0,v.duration*0.1)))"
            )
        elif lst == "filtered":
            error = self._filtered_query(q, where, args)
            if error:
                return {"items": [], "total": 0, "error": error}
        if sort == "unseen":
            where.append("COALESCE(s.views,0)=0")
        if not q.get("channel") and not (lst == "all" and q.get("include_hidden") == "1"):
            where.append("v.channel NOT IN (SELECT channel FROM hidden)")
        if q.get("top") == "1":
            where.append(app.TOP_SQL)
        if q.get("unrev") == "1":
            where.append(app.UNREV_SQL)
        resolution = app.resolution_sql(q.get("hd"))
        if resolution:
            where.append(resolution)
        compatible = app.compatible_sql(q.get("compatible"))
        if compatible:
            where.append(compatible)
        if app.ct_sql(q.get("ct")):
            where.append(app.ct_sql(q.get("ct")))
        if q.get("channel"):
            where.append("EXISTS(SELECT 1 FROM channel_memberships cm WHERE cm.video_id=v.id AND cm.channel=?)")
            args.append(q["channel"])
        for tok in (q.get("q") or "").lower().split():
            if app.search_fts_enabled and len(tok) >= 3 and not any(c in tok for c in "%_"):
                phrase = '"' + tok.replace('"', '""') + '"'
                where.append("(v.rowid IN (SELECT rowid FROM video_search WHERE video_search MATCH ?) "
                             "OR v.id IN (SELECT video_id FROM channel_search "
                             "WHERE channel_search MATCH ?))")
                args += [phrase, phrase]
            else:
                where.append("(v.title_l LIKE ? OR EXISTS(SELECT 1 FROM channel_memberships cm "
                             "WHERE cm.video_id=v.id AND LOWER(cm.channel) LIKE ?))")
                args += ["%" + tok + "%"] * 2
        order = {
            "recent": "v.mtime DESC", "oldest": "v.mtime ASC", "views": "views DESC, v.mtime DESC",
            "longest": "v.duration DESC", "watched": "s.last_watched DESC",
            "random": "rnd(v.id, ?)", "unseen": "rnd(v.id, ?)",
            "hype": "hype DESC, views DESC, v.mtime DESC",
            "bits": "bits DESC, views DESC, v.mtime DESC",
            "shortest": "CASE WHEN COALESCE(v.duration,0)=0 THEN 1 ELSE 0 END, v.duration ASC",
            "leastviews": "views ASC, v.mtime DESC",
            "mostwatched": "wsec DESC, v.mtime DESC", "leastwatched": "wsec ASC, v.mtime DESC",
            "delete-recommended": (
                "CASE WHEN COALESCE(s.liked,0)<0 THEN 0 ELSE 1 END, "
                "CASE WHEN COALESCE(v.duration,0)>0 THEN "
                "(SELECT COALESCE(SUM(t.n),0)*2.0 FROM heat t WHERE t.video_id=v.id)/v.duration "
                "ELSE 0 END ASC, v.mtime DESC"
            ),
        }.get(sort, "v.mtime DESC")
        order_args = [seed] if "?" in order else []
        wsql = (" WHERE " + " AND ".join(where)) if where else ""
        c = app.db()
        ids_only = q.get("ids") == "1"
        limit = max(1, min(int(q.get("limit", 36)), 10000 if ids_only else 200))
        offset = max(0, int(q.get("offset", 0)))
        if sort == "best":
            rows = c.execute(app.BASE_SELECT + wsql, args).fetchall()
            scores = app.best_scores()
            def noisy(r):
                u = min(max(app._rnd(r["id"], seed), 1e-6), 1 - 1e-6)
                return scores.get(r["id"], 0.0) - 0.3 * math.log(-math.log(u))  # ruido Gumbel: los mejores salen primero, pero en orden distinto cada vez
            ranked = sorted(rows, key=lambda r: -noisy(r))
            selected = ranked[offset:offset + limit]
            return {"items": [r["id"] for r in selected] if ids_only else
                    [app.video_dict(r) for r in selected], "total": len(ranked)}
        if sort == "foryou":
            rows = c.execute(app.BASE_SELECT + wsql, args).fetchall()
            ranked = app.rank_rows(rows, seed)
            selected = ranked[offset:offset + limit]
            return {"items": [r["id"] for _, r in selected] if ids_only else
                    [app.video_dict(r) for _, r in selected], "total": len(ranked)}
        total = c.execute("SELECT COUNT(*) FROM videos v LEFT JOIN state s ON s.video_id=v.id" + wsql, args).fetchone()[0]
        if ids_only:
            order_ids = {
                "views DESC, v.mtime DESC": "COALESCE(s.views,0) DESC, v.mtime DESC",
                "hype DESC, views DESC, v.mtime DESC": "(SELECT COUNT(*) FROM hype h WHERE h.video_id=v.id) DESC, COALESCE(s.views,0) DESC, v.mtime DESC",
                "bits DESC, views DESC, v.mtime DESC": "COALESCE(s.bits,0) DESC, COALESCE(s.views,0) DESC, v.mtime DESC",
                "wsec DESC, v.mtime DESC": "(SELECT COALESCE(SUM(n),0)*2 FROM heat t WHERE t.video_id=v.id) DESC, v.mtime DESC",
                "wsec ASC, v.mtime DESC": "(SELECT COALESCE(SUM(n),0)*2 FROM heat t WHERE t.video_id=v.id) ASC, v.mtime DESC",
                "views ASC, v.mtime DESC": "COALESCE(s.views,0) ASC, v.mtime DESC",
            }
            order = order_ids.get(order, order)
            select = "SELECT v.id FROM videos v LEFT JOIN state s ON s.video_id=v.id"
        else:
            select = app.BASE_SELECT
        rows = c.execute(select + wsql + " ORDER BY " + order + " LIMIT ? OFFSET ?",
                         args + order_args + [limit, offset]).fetchall()
        if ids_only:
            items = [r["id"] for r in rows]
        else:
            items = [app.video_dict(r) for r in rows]
            if lst == "delete-recommended":
                for item, row in zip(items, rows):
                    if row["liked"] < 0:
                        item["delete_reason"] = "Marcado con «No me gusta»"
                    else:
                        watched = row["wsec"] or 0
                        duration = row["duration"] or 0
                        percent = round(watched / duration * 100) if duration else 0
                        item["delete_reason"] = (
                            "Visto muy poco: %s s de %s s (%s%%)"
                            % (round(watched), round(duration), percent)
                        )
        return {"items": items, "total": total}

    def channel_best_moments(self, q):
        app = self.app
        channel = q.get("channel")
        if not isinstance(channel, str) or not channel.strip():
            return {"ok": False, "error": "Debes indicar un canal"}
        where = [
            "EXISTS(SELECT 1 FROM channel_memberships cm WHERE cm.video_id=v.id AND cm.channel=?)",
            "v.duration>0", "h.b BETWEEN 0 AND 99", "h.n>0",
        ]
        if q.get("top") == "1":
            where.append(app.TOP_SQL)
        if q.get("unrev") == "1":
            where.append(app.UNREV_SQL)
        for condition in (app.resolution_sql(q.get("hd")), app.compatible_sql(q.get("compatible")), app.ct_sql(q.get("ct"))):
            if condition:
                where.append(condition)
        rows = app.db().execute(
            "SELECT id,t,n FROM ("
            "SELECT v.id, h.b*v.duration/100.0 AS t, h.n, "
            "ROW_NUMBER() OVER (PARTITION BY v.id ORDER BY h.n DESC,h.b) AS rank "
            "FROM heat h JOIN videos v ON v.id=h.video_id WHERE " + " AND ".join(where) +
            ") WHERE rank=1 ORDER BY n DESC,id LIMIT 50",
            (channel,),
        ).fetchall()
        return {"ok": True, "items": [dict(row) for row in rows]}

    def playlist_video_cards(self, ids):
        app = self.app
        if (not isinstance(ids, list) or len(ids) > 100 or
                any(not isinstance(vid, str) or not vid for vid in ids)):
            return {"ok": False, "error": "Lista de vídeos no válida"}
        if not ids:
            return {"ok": True, "items": []}
        marks = ",".join("?" for _ in ids)
        rows = app.db().execute(app.BASE_SELECT + "WHERE v.id IN (" + marks + ")", ids).fetchall()
        cards = {row["id"]: app.video_dict(row) for row in rows}
        if any(vid not in cards for vid in ids):
            return {"ok": False, "error": "Algún vídeo de la lista ya no está disponible"}
        return {"ok": True, "items": [cards[vid] for vid in ids]}

    def ct_sql(self, raw):
        ids = [int(x) for x in str(raw or "").split(",") if x.strip().isdigit()]
        if not ids:
            return ""
        return "EXISTS(SELECT 1 FROM cheers ch WHERE ch.video_id=v.id AND ch.type IN (%s))" % ",".join(map(str, ids))

    def cheer_stats(self, q):
        """Cheers y vídeos por tipo, y vídeos que cumplen la selección actual (alguno / todos los tipos)."""
        app = self.app
        sel = [int(x) for x in str(q.get("ct") or "").split(",") if x.strip().isdigit()]
        extra = ""
        if q.get("top") == "1":
            extra += " AND " + app.TOP_SQL
        if q.get("unrev") == "1":
            extra += " AND " + app.UNREV_SQL
        resolution = app.resolution_sql(q.get("hd"))
        if resolution:
            extra += " AND " + resolution
        compatible = app.compatible_sql(q.get("compatible"))
        if compatible:
            extra += " AND " + compatible
        base = "FROM cheers ch JOIN videos v ON v.id=ch.video_id WHERE ch.type IS NOT NULL" + extra
        c = app.db()
        types = {str(r["type"]): {"cheers": r["n"], "videos": r["vids"]} for r in
                 c.execute("SELECT ch.type, COUNT(*) n, COUNT(DISTINCT ch.video_id) vids " + base + " GROUP BY ch.type")}
        out = {"types": types, "sel": None}
        if sel:
            marks = ",".join(map(str, sel))
            r = c.execute("SELECT COUNT(*) n, COUNT(DISTINCT ch.video_id) vids " + base + " AND ch.type IN (%s)" % marks).fetchone()
            allv = c.execute("SELECT COUNT(*) FROM (SELECT ch.video_id " + base + " AND ch.type IN (%s) "
                             "GROUP BY ch.video_id HAVING COUNT(DISTINCT ch.type)=%d)" % (marks, len(sel))).fetchone()[0]
            out["sel"] = {"cheers": r["n"], "any": r["vids"], "all": allv}
        return out

    def cheer_distribution(self, vid):
        app = self.app
        bins = [0] * 100
        for row in app.db().execute(
            "SELECT CAST(ch.t * 100.0 / v.duration AS INTEGER) AS bucket, COUNT(*) AS n "
            "FROM cheers ch JOIN videos v ON v.id=ch.video_id "
            "WHERE v.id<>? AND v.duration>0 AND ch.t>=0 AND ch.t<v.duration "
            "GROUP BY bucket", (app.resolve_vid(vid),)
        ):
            bins[row["bucket"]] = row["n"]
        return {"bins": bins}

    def cheer_pick(self, q):
        """Un cheer al azar que cumpla los filtros y, si se indica, pertenezca a la lista."""
        app = self.app
        ids = [int(x) for x in str(q.get("ct") or "").split(",") if x.strip().isdigit()]
        where = "ch.type IN (%s)" % ",".join(map(str, ids)) if ids else "1=1"
        if q.get("top") == "1":
            where += " AND " + app.TOP_SQL
        if q.get("unrev") == "1":
            where += " AND " + app.UNREV_SQL
        resolution = app.resolution_sql(q.get("hd"))
        if resolution:
            where += " AND " + resolution
        compatible = app.compatible_sql(q.get("compatible"))
        if compatible:
            where += " AND " + compatible
        excl = [x for x in str(q.get("exclude") or "").split(",") if x.strip()]
        restricted = "ids" in q
        allowed = q.get("ids")
        if restricted:
            if not isinstance(allowed, list) or any(not isinstance(vid, str) or not vid for vid in allowed):
                return {"ok": False, "error": "Lista de reproducción no válida"}
            excluded = set(excl)
            allowed = list(dict.fromkeys(vid for vid in allowed if vid not in excluded))
            if not allowed:
                return {"ok": False, "error": "No hay Cheers en esta lista con los filtros actuales"}
        elif excl:
            where += " AND ch.video_id NOT IN (%s)" % ",".join("?" * len(excl))
        sql = ("SELECT ch.video_id, ch.t, RANDOM() AS pick_order "
               "FROM cheers ch JOIN videos v ON v.id=ch.video_id WHERE " + where)
        c = app.db()
        try:
            cur_t = float(q.get("t") or 0)
        except ValueError:
            cur_t = 0.0

        def pick(avoid_current):
            best = None
            # Mantener cada consulta por debajo del límite clásico de 999 variables de SQLite.
            batches = (allowed[i:i + 900] for i in range(0, len(allowed), 900)) if restricted else [None]
            for batch in batches:
                query, args = sql, list(excl) if batch is None else list(batch)
                if batch is not None:
                    query += " AND ch.video_id IN (%s)" % ",".join("?" * len(batch))
                if avoid_current:
                    query += " AND NOT (ch.video_id=? AND ABS(ch.t-?)<2)"
                    args.extend((q.get("vid", ""), cur_t))
                row = c.execute(query + " ORDER BY pick_order LIMIT 1", args).fetchone()
                # El menor valor aleatorio de los bloques equivale a elegir entre todos sus Cheers.
                if row and (best is None or row["pick_order"] < best["pick_order"]):
                    best = row
            return best

        row = pick(True)
        if not row:
            row = pick(False)
        if not row:
            return {"ok": False, "error": ("No hay Cheers en esta lista con los filtros actuales"
                                           if restricted else "no hay cheers de esos tipos")}
        return {"ok": True, "id": row["video_id"], "t": row["t"]}

    def get_moments(self, limit=100, vid=None, top=False, unrev=False, hd=False, compatible=False):
        """Momentos hype agrupados (clicks a menos de 8 s cuentan como el mismo momento)."""
        app = self.app
        c = app.db()
        filters = [condition for condition in (app.resolution_sql(hd), app.compatible_sql(compatible)) if condition]
        if filters:
            where, args = filters, []
            if vid:
                where.append("h.video_id=?")
                args.append(vid)
            if top:
                where.append(app.TOP_SQL)
            if unrev:
                where.append(app.UNREV_SQL)
            rows = c.execute("SELECT h.video_id, h.t FROM hype h JOIN videos v ON v.id=h.video_id WHERE " +
                             " AND ".join(where) + " ORDER BY h.video_id, h.t", args).fetchall()
        else:
            rows = c.execute("SELECT video_id, t FROM hype " + ("WHERE video_id=? " if vid else "") +
                             "ORDER BY video_id, t", (vid,) if vid else ()).fetchall()
        clusters = []
        for r in rows:
            last = clusters[-1] if clusters else None
            if last and last["video_id"] == r["video_id"] and r["t"] - last["end"] <= 8:
                last["n"] += 1
                last["end"] = r["t"]
            else:
                clusters.append({"video_id": r["video_id"], "start": r["t"], "end": r["t"], "n": 1})
        clusters.sort(key=lambda m: -m["n"])
        items = []
        for m in clusters[:limit]:
            r = c.execute(app.BASE_SELECT + "WHERE v.id=?" + (" AND " + app.TOP_SQL if top else "") + (" AND " + app.UNREV_SQL if unrev else ""), (m["video_id"],)).fetchone()
            if r:
                d = app.video_dict(r)
                d["t"] = max(0.0, m["start"] - 2)
                d["n"] = m["n"]
                items.append(d)
        return items

    def video_detail(self, vid, seed, top=False, rsort="", unrev=False, ct="", hd=False, compatible=False,
                     include_related=True, include_score=True):
        app = self.app
        c = app.db()
        vid = app.resolve_vid(vid)
        r = c.execute(app.BASE_SELECT + "WHERE v.id=?", (vid,)).fetchone()
        if not r:
            return None
        related = []
        if include_related:
            resolution = app.resolution_sql(hd)
            compatible_filter = app.compatible_sql(compatible)
            rows = c.execute(app.BASE_SELECT + "WHERE v.id<>? AND v.channel NOT IN (SELECT channel FROM hidden)" +
                             (" AND " + app.TOP_SQL if top else "") +
                             (" AND " + app.UNREV_SQL if unrev else "") +
                             (" AND " + resolution if resolution else "") +
                             (" AND " + compatible_filter if compatible_filter else "") +
                             (" AND " + app.ct_sql(ct) if app.ct_sql(ct) else ""), (vid,)).fetchall()
            keys = {"recent": lambda x: -x["mtime"], "oldest": lambda x: x["mtime"], "views": lambda x: (-x["views"], -x["mtime"]),
                    "hype": lambda x: (-x["hype"], -x["views"]), "bits": lambda x: (-(x["bits"] or 0), -x["views"]),
                    "longest": lambda x: -(x["duration"] or 0),
                    "shortest": lambda x: (not x["duration"], x["duration"] or 0),
                    "leastviews": lambda x: (x["views"], -x["mtime"]),
                    "mostwatched": lambda x: (-x["wsec"], -x["mtime"]), "leastwatched": lambda x: (x["wsec"], -x["mtime"]),
                    "random": lambda x: app._rnd(x["id"], seed)}
            if rsort in keys:
                related = sorted(rows, key=keys[rsort])[:100]
            else:
                related = [x for _, x in app.rank_rows(rows, seed, ctx=r)[:40]]
        ch = c.execute("SELECT COUNT(*) FROM channel_memberships WHERE channel=?", (r["channel"],)).fetchone()[0]
        sub = c.execute("SELECT 1 FROM subs WHERE channel=?", (r["channel"],)).fetchone()
        return {"video": app.video_dict(r, True, include_score), "related": [app.video_dict(x, include_score=include_score) for x in related],
                "moments": app.hype_list(vid), "cheers": app.cheer_list(vid), "ctypes": app.ctype_list(), "ccombos": app.ccombo_list(), "heat": app.heat_list(vid),
                "combo_keys": COMBO_KEYS,
                "channel": {"name": r["channel"], "count": ch, "subscribed": bool(sub)},
                "associated_channels": app.video_channel_associations(vid)["associated"]}

    def video_channel_associations(self, vid):
        """Canal fisico y asociaciones editables de la misma ficha de video."""
        app = self.app
        c = app.db()
        row = c.execute("SELECT channel FROM videos WHERE id=?", (vid,)).fetchone()
        if not row:
            return {"ok": False, "error": "Vídeo no encontrado"}
        associated = [r[0] for r in c.execute(
            "SELECT channel FROM video_channels WHERE video_id=? AND channel<>? ORDER BY channel COLLATE NOCASE",
            (vid, row["channel"]))]
        channels = [r[0] for r in c.execute(
            "SELECT DISTINCT channel FROM channel_memberships ORDER BY channel COLLATE NOCASE")]
        return {"ok": True, "primary": row["channel"], "associated": associated, "channels": channels}

    def save_video_channels(self, vid, channels):
        """Reemplaza las asociaciones sin mover el archivo ni duplicar estadisticas."""
        app = self.app
        current = app.video_channel_associations(vid)
        if not current["ok"]:
            return current
        if not isinstance(channels, list) or any(not isinstance(ch, str) for ch in channels):
            return {"ok": False, "error": "Lista de canales no válida"}
        selected = set(channels)
        if not selected.issubset(set(current["channels"])):
            return {"ok": False, "error": "Alguno de los canales ya no existe"}
        selected.discard(current["primary"])
        c = app.db()
        with c:
            c.execute("DELETE FROM video_channels WHERE video_id=?", (vid,))
            c.executemany("INSERT INTO video_channels(video_id,channel) VALUES(?,?)",
                          [(vid, channel) for channel in sorted(selected)])
        return dict(current, associated=sorted(selected))

    def _move_video_channels(self, c, old_id, new_id):
        c.execute("INSERT OR IGNORE INTO video_channels(video_id,channel) "
                  "SELECT ?,channel FROM video_channels WHERE video_id=?", (new_id, old_id))
        if old_id != new_id:
            c.execute("DELETE FROM video_channels WHERE video_id=?", (old_id,))

    def heat_list(self, vid):
        app = self.app
        a = [0] * 100
        for r in app.db().execute("SELECT b, n FROM heat WHERE video_id=?", (vid,)):
            if 0 <= r["b"] < 100:
                a[r["b"]] = r["n"]
        return a if any(a) else []

    def cheer_list(self, vid):
        app = self.app
        return [{"id": h["id"], "t": h["t"], "type": h["type"]} for h in
                app.db().execute("SELECT id, t, type FROM cheers WHERE video_id=? ORDER BY t", (vid,))]

    def ctype_list(self):
        app = self.app
        return [{"id": r["id"], "name": r["name"], "color": r["color"] or "#3ddc84"} for r in
                app.db().execute("SELECT id, name, color FROM cheer_types ORDER BY pos, id")]

    def ccombo_list(self):
        """Combos de tipos de Cheer; ignora tipos que ya no existen."""
        app = self.app
        c = app.db()
        valid = {r[0] for r in c.execute("SELECT id FROM cheer_types")}
        out = []
        for r in c.execute("SELECT id, name, types, shortcut FROM cheer_combos ORDER BY pos, id"):
            types = [int(t) for t in (r["types"] or "").split(",") if t.isdigit() and int(t) in valid]
            if len(types) >= 2:
                out.append({"id": r["id"], "name": r["name"], "types": types, "shortcut": r["shortcut"]})
        return out

    def hype_list(self, vid):
        app = self.app
        return [{"id": h["id"], "t": h["t"]} for h in
                app.db().execute("SELECT id, t FROM hype WHERE video_id=? ORDER BY t", (vid,))]

    def suggest(self, text):
        app = self.app
        text = text.strip().lower()
        if not text:
            return []
        c = app.db()
        if app.search_fts_enabled and len(text) >= 3 and not any(char in text for char in "%_"):
            phrase = '"' + text.replace('"', '""') + '"'
            chans = [r[0] for r in c.execute(
                "SELECT DISTINCT channel FROM channel_search WHERE channel_search MATCH ? "
                "AND channel NOT IN (SELECT channel FROM hidden) ORDER BY channel LIMIT 3", (phrase,))]
            titles = [r[0] for r in c.execute(
                "SELECT v.title FROM videos v WHERE v.rowid IN "
                "(SELECT rowid FROM video_search WHERE video_search MATCH ?) "
                "AND v.channel NOT IN (SELECT channel FROM hidden) "
                "ORDER BY v.mtime DESC LIMIT 6", (phrase,))]
            return chans + titles
        chans = [r[0] for r in c.execute(
            "SELECT DISTINCT channel FROM videos WHERE LOWER(channel) LIKE ? "
            "AND channel NOT IN (SELECT channel FROM hidden) ORDER BY channel LIMIT 3", ("%" + text + "%",))]
        titles = [r[0] for r in c.execute(
            "SELECT title FROM videos WHERE title_l LIKE ? "
            "AND channel NOT IN (SELECT channel FROM hidden) ORDER BY mtime DESC LIMIT 6", ("%" + text + "%",))]
        return chans + titles

    def update_state(self, vid, **fields):
        app = self.app
        c = app.db()
        c.execute("INSERT OR IGNORE INTO state(video_id) VALUES(?)", (vid,))
        sets = ", ".join("%s=?" % k for k in fields)
        c.execute("UPDATE state SET %s WHERE video_id=?" % sets, list(fields.values()) + [vid])
        c.commit()

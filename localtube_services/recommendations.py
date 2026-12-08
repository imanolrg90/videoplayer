"""Servicios de LocalTube: recommendations."""

import math
import random
import re
import time


class RecommendationService:
    def __init__(self, app):
        self.app = app

    def title_tokens(self, vid, title):
        app = self.app
        t = app._tok_cache.get(vid)
        if t is None:
            t = frozenset(w for w in re.findall(r"[a-zà-ÿ]{4,}", title.lower()) if w not in app.STOP_WORDS)
            app._tok_cache[vid] = t
        return t

    def _squash(self, x, k):
        return 1.0 - math.exp(-max(x, 0.0) / k)

    def build_profile(self):
        """Perfil de gustos basado en canales, historial, me gusta, hype y tipos de Cheers."""
        app = self.app
        c = app.db()
        chan, tok, chan_hype, cheer_types = {}, {}, {}, {}

        def add(d, k, w):
            d[k] = d.get(k, 0.0) + w

        for (ch,) in c.execute("SELECT channel FROM subs"):
            add(chan, ch, 2.0)
        for r in c.execute(
            "SELECT v.channel, SUM(COALESCE(s.views,0)) AS views "
            "FROM state s JOIN videos v ON v.id=s.video_id "
            "GROUP BY v.channel HAVING SUM(COALESCE(s.views,0))>0"
        ).fetchall():
            add(chan, r["channel"], 0.8 * math.log1p(r["views"]))
        rows = c.execute(
            "SELECT v.id, v.channel, v.title FROM state s JOIN videos v ON v.id=s.video_id "
            "WHERE s.last_watched IS NOT NULL ORDER BY s.last_watched DESC LIMIT 40").fetchall()
        for i, r in enumerate(rows):
            w = 2.5 * (0.92 ** i)
            add(chan, r["channel"], w)
            for t in app.title_tokens(r["id"], r["title"]):
                add(tok, t, w * 0.5)
        for r in c.execute("SELECT v.id, v.channel, v.title, s.liked FROM state s JOIN videos v ON v.id=s.video_id "
                           "WHERE s.liked<>0").fetchall():
            if r["liked"] > 0:
                k = 1 + 0.5 * min(r["liked"] - 1, 4)
                add(chan, r["channel"], 1.5 * k)
                for t in app.title_tokens(r["id"], r["title"]):
                    add(tok, t, 1.0 * k)
            else:
                add(chan, r["channel"], -0.7)
        for r in c.execute("SELECT v.id, v.channel, v.title, COUNT(*) AS n FROM hype h JOIN videos v ON v.id=h.video_id "
                           "GROUP BY v.id").fetchall():
            add(chan, r["channel"], 0.8 * (1 + math.log(r["n"])))
            add(chan_hype, r["channel"], r["n"])
            for t in app.title_tokens(r["id"], r["title"]):
                add(tok, t, 0.6 * (1 + math.log(r["n"])))
        for r in c.execute(
            "SELECT type, COUNT(*) AS n FROM cheers WHERE type IS NOT NULL GROUP BY type"
        ).fetchall():
            cheer_types[int(r["type"])] = 1 + math.log(r["n"])
        return {"chan": chan, "tok": tok, "chan_hype": chan_hype, "cheer_types": cheer_types}

    def rank_rows(self, rows, seed, ctx=None, now=None):
        """Devuelve [(score, row)] ordenado de mayor a menor. ctx = fila del video que se esta viendo."""
        app = self.app
        prof = app.build_profile()
        now = now or time.time()
        ctx_tok = app.title_tokens(ctx["id"], ctx["title"]) if ctx is not None else None
        out = []
        for r in rows:
            vid = r["id"]
            s = 0.35 * app._rnd(vid, seed)
            s += 0.2 * (((r["mtime"] or 0) - app.recency["min"]) / app.recency["span"])
            s += 1.4 * app._squash(prof["chan"].get(r["channel"], 0.0), 3.0)
            toks = app.title_tokens(vid, r["title"])
            if toks:
                s += 0.8 * app._squash(sum(prof["tok"].get(t, 0.0) for t in toks), 6.0)
            n = r["hype"]
            if n:
                s += 0.9 * min(1.0, math.log1p(n) / math.log(6))
            s += 0.5 * app._squash(prof["chan_hype"].get(r["channel"], 0.0), 4.0)
            candidate_types = {
                int(t) for t in (r["cheer_types"] or "").split(",") if t.isdigit()
            }
            matching_cheers = sum(prof["cheer_types"].get(t, 0.0) for t in candidate_types)
            s += 0.8 * app._squash(matching_cheers, 3.0)
            if r["liked"] > 0:
                s += 0.3 + 0.15 * min(r["liked"] - 1, 4)
            elif r["liked"] == -1:
                s -= 2.0
            if r["completed"]:
                s -= 0.5
            elif r["views"]:
                s -= 0.1
            if r["last_watched"] and now - r["last_watched"] < 86400:
                s -= 0.4
            if ctx is not None:
                if r["channel"] == ctx["channel"]:
                    s += 1.0
                s += min(1.2, 0.4 * len(toks & ctx_tok))
            out.append((s, r))
        out.sort(key=lambda x: -x[0])
        return out

    def random_video(self, q):
        """Eleccion uniforme; guiado reserva un 20 % al quintil de canales con mas likes."""
        app = self.app
        mode = q.get("mode", "pure")
        if mode not in ("pure", "guided"):
            return {"ok": False, "error": "Modo aleatorio no válido"}
        c = app.db()
        where = ["v.channel NOT IN (SELECT channel FROM hidden)"]
        args = []
        if q.get("exclude"):
            where.append("v.id<>?")
            args.append(q["exclude"])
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
        base = "SELECT v.id FROM videos v WHERE " + " AND ".join(where)
        guided = mode == "guided" and random.random() < 0.20
        row = None
        if guided:
            channels = c.execute(
                "SELECT cm.channel, SUM(MAX(COALESCE(s.liked,0),0)) AS likes "
                "FROM channel_memberships cm LEFT JOIN state s ON s.video_id=cm.video_id "
                "WHERE cm.channel NOT IN (SELECT channel FROM hidden) "
                "GROUP BY cm.channel ORDER BY likes DESC, cm.channel").fetchall()
            favorites = [r["channel"] for r in channels[:max(1, math.ceil(len(channels) * 0.20))]
                         if r["likes"] > 0]
            if favorites:
                marks = ",".join("?" for _ in favorites)
                row = c.execute(base + " AND EXISTS(SELECT 1 FROM channel_memberships cm "
                                "WHERE cm.video_id=v.id AND cm.channel IN (" + marks +
                                ")) ORDER BY RANDOM() LIMIT 1", args + favorites).fetchone()
        if row is None:
            guided = False
            row = c.execute(base + " ORDER BY RANDOM() LIMIT 1", args).fetchone()
        return {"ok": True, "id": row["id"] if row else None, "guided": guided}

    def _best_parts(self, r):
        """Componentes del valor propio: me gusta (lo que más pesa), TOP, cheers, hype y segundos vistos."""
        app = self.app
        liked = r["liked"] or 0
        return {
            "likes": 4.0 * app._squash(liked, 2.0) if liked > 0 else (-2.5 if liked < 0 else 0.0),
            "bits": 0.75 * app._squash(r["bits"] or 0, 3.0),
            "top": 1.5 if " top " in " " + (r["title"] or "").lower() + " " else 0.0,
            "cheers": 1.3 * app._squash(r["cheer_count"] or 0, 3.0),
            "hype": 1.0 * app._squash(r["hype"] or 0, 3.0),
            "seconds": 1.0 * app._squash(r["wsec"] or 0, 900.0),
        }

    def best_scores(self):
        """Puntuación de 'Mejores videos': valor propio + bonus por la calidad del resto de su carpeta."""
        app = self.app
        now = time.time()
        if now - app._best_cache["at"] < 15:
            return app._best_cache["scores"]
        rows = app.db().execute(app.BASE_SELECT).fetchall()
        parts = {r["id"]: app._best_parts(r) for r in rows}
        base = {k: sum(p.values()) for k, p in parts.items()}
        by_channel = {}
        for r in rows:
            by_channel.setdefault(r["channel"], []).append(base[r["id"]])
        top = {ch: sorted(v, reverse=True)[:6] for ch, v in by_channel.items()}
        scores = {}
        for r in rows:
            own = base[r["id"]]
            others = list(top[r["channel"]])
            if own in others:
                others.remove(own)
            # media de los 5 mejores del resto de la carpeta: exige consistencia, no una sola joya
            strength = sum(others[:5]) / 5.0
            parts[r["id"]]["folder"] = 2.0 * app._squash(max(strength, 0.0), 3.0)
            scores[r["id"]] = own + parts[r["id"]]["folder"]
        app._best_cache.update(at=now, scores=scores, parts=parts)
        return scores

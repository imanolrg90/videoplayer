"""Servicios de LocalTube: stats."""

import os
import time


class StatsService:
    def __init__(self, app):
        self.app = app

    def _root_of(self, path):
        app = self.app
        p = os.path.normcase(os.path.normpath(path or ""))
        for root in app.ROOTS:
            r = os.path.normcase(os.path.normpath(str(root)))
            if p == r or p.startswith(r.rstrip("\\/") + os.sep):
                return str(root)
        return ""

    def stats_overview(self, days=84):
        app = self.app
        days = min(366, max(7, int(days)))
        c = app.db()
        t = c.execute(
            "SELECT COUNT(*) AS videos, COALESCE(SUM(duration),0) AS duration, COALESCE(SUM(size),0) AS size, "
            "COUNT(DISTINCT channel) AS channels, "
            "SUM(CASE WHEN rwd(path)=0 THEN 1 ELSE 0 END) AS unrev, "
            "SUM(CASE WHEN (' '||title_l||' ') LIKE '% top %' THEN 1 ELSE 0 END) AS top FROM videos").fetchone()
        s = c.execute(
            "SELECT COALESCE(SUM(s.views),0) AS views, "
            "SUM(CASE WHEN COALESCE(s.views,0)>0 THEN 1 ELSE 0 END) AS seen, "
            "SUM(CASE WHEN s.completed=1 THEN 1 ELSE 0 END) AS completed, "
            "SUM(CASE WHEN COALESCE(s.liked,0)>0 THEN 1 ELSE 0 END) AS liked, "
            "SUM(CASE WHEN COALESCE(s.liked,0)>0 THEN s.liked ELSE 0 END) AS likes, "
            "COALESCE(SUM(s.bits),0) AS bits FROM state s JOIN videos v ON v.id=s.video_id").fetchone()
        wsec = c.execute("SELECT COALESCE(SUM(n),0)*2 FROM heat h JOIN videos v ON v.id=h.video_id").fetchone()[0]
        hypes = c.execute("SELECT COUNT(*) FROM hype").fetchone()[0]
        cheers = c.execute("SELECT COUNT(*) FROM cheers").fetchone()[0]

        start = time.strftime("%Y-%m-%d", time.localtime(time.time() - (days - 1) * 86400))
        daily = {}
        empty = {"sec": 0, "hype": 0, "cheer": 0, "like": 0}
        def bump(rows, key):
            for r in rows:
                daily.setdefault(r[0], dict(empty))[key] += r[1] or 0
        bump(c.execute("SELECT day, SUM(sec) FROM watch_log WHERE day>=? GROUP BY day", (start,)), "sec")
        for table, key, agg in (("hype", "hype", "COUNT(*)"), ("cheers", "cheer", "COUNT(*)"), ("like_log", "like", "SUM(d)")):
            bump(c.execute("SELECT date(ts,'unixepoch','localtime') AS dd, %s FROM %s "
                           "WHERE ts IS NOT NULL AND dd>=? GROUP BY dd" % (agg, table), (start,)), key)
        activity = []
        for i in range(days - 1, -1, -1):
            d = time.strftime("%Y-%m-%d", time.localtime(time.time() - i * 86400))
            a = dict(daily.get(d, empty), day=d)
            a["like"] = max(0, a["like"])
            a["like_ch"] = []
            activity.append(a)
        by_day = {a["day"]: a for a in activity}
        for dd, ch, n in c.execute(
                "SELECT date(l.ts,'unixepoch','localtime') AS dd, v.channel, SUM(l.d) AS n FROM like_log l "
                "JOIN videos v ON v.id=l.video_id WHERE dd>=? GROUP BY dd, v.channel HAVING n>0 "
                "ORDER BY dd, n DESC, v.channel", (start,)):
            if dd in by_day:
                by_day[dd]["like_ch"].append([ch, n])

        hours = [{"sec": 0, "events": 0} for _ in range(24)]
        for h, sec in c.execute("SELECT hour, SUM(sec) FROM watch_log GROUP BY hour"):
            if 0 <= h < 24:
                hours[h]["sec"] = sec or 0
        for table in ("hype", "cheers"):
            for h, n in c.execute("SELECT CAST(strftime('%%H',ts,'unixepoch','localtime') AS INTEGER), COUNT(*) "
                                  "FROM %s WHERE ts IS NOT NULL GROUP BY 1" % table):
                if h is not None and 0 <= h < 24:
                    hours[h]["events"] += n

        top_channels = [dict(r) for r in c.execute(
            "SELECT v.channel AS name, SUM(h.n)*2 AS sec, COUNT(DISTINCT v.id) AS videos "
            "FROM heat h JOIN videos v ON v.id=h.video_id GROUP BY v.channel ORDER BY sec DESC LIMIT 10")]
        top_videos = [dict(r) for r in c.execute(
            "SELECT v.id, v.title, v.channel, SUM(h.n)*2 AS sec "
            "FROM heat h JOIN videos v ON v.id=h.video_id GROUP BY v.id ORDER BY sec DESC LIMIT 8")]
        big_channels = [dict(r) for r in c.execute(
            "SELECT channel AS name, COALESCE(SUM(size),0) AS size, COUNT(*) AS videos "
            "FROM videos GROUP BY channel ORDER BY size DESC LIMIT 10")]

        roots = {}
        for path, size in c.execute("SELECT path, COALESCE(size,0) FROM videos"):
            r = roots.setdefault(app._root_of(path) or "Otros", {"size": 0, "videos": 0})
            r["size"] += size
            r["videos"] += 1
        storage = [dict(v, root=k) for k, v in sorted(roots.items(), key=lambda kv: -kv[1]["size"])]

        res = c.execute(
            "SELECT CASE WHEN COALESCE(height,0)=0 THEN '?' WHEN MIN(width,height)>=2160 THEN '4K' "
            "WHEN MIN(width,height)>=1440 THEN '1440p' WHEN MIN(width,height)>=1080 THEN '1080p' "
            "WHEN MIN(width,height)>=720 THEN '720p' WHEN MIN(width,height)>=480 THEN '480p' ELSE 'SD' END AS k, "
            "COUNT(*) FROM videos GROUP BY k").fetchall()
        order = ["4K", "1440p", "1080p", "720p", "480p", "SD", "?"]
        resolution = sorted(([r[0], r[1]] for r in res), key=lambda x: order.index(x[0]))
        dur = c.execute(
            "SELECT CASE WHEN COALESCE(duration,0)<=0 THEN '?' WHEN duration<60 THEN '<1 min' "
            "WHEN duration<300 THEN '1–5 min' WHEN duration<900 THEN '5–15 min' "
            "WHEN duration<1800 THEN '15–30 min' WHEN duration<3600 THEN '30–60 min' ELSE '>1 h' END AS k, "
            "COUNT(*) FROM videos GROUP BY k").fetchall()
        dorder = ["<1 min", "1–5 min", "5–15 min", "15–30 min", "30–60 min", ">1 h", "?"]
        durations = sorted(([r[0], r[1]] for r in dur), key=lambda x: dorder.index(x[0]))
        lt = time.localtime()
        y, m = (lt.tm_year, lt.tm_mon - 11) if lt.tm_mon > 11 else (lt.tm_year - 1, lt.tm_mon + 1)
        added = [list(r) for r in c.execute(
            "SELECT strftime('%Y-%m', mtime, 'unixepoch', 'localtime') AS m, COUNT(*) FROM videos "
            "WHERE m >= ? GROUP BY m ORDER BY m", ("%04d-%02d" % (y, m),))]

        return {"totals": {"videos": t["videos"], "duration": t["duration"], "size": t["size"],
                           "channels": t["channels"], "unrev": t["unrev"] or 0, "top": t["top"] or 0,
                           "views": s["views"] or 0, "seen": s["seen"] or 0, "completed": s["completed"] or 0,
                           "liked": s["liked"] or 0, "likes": s["likes"] or 0, "bits": s["bits"] or 0,
                           "wsec": wsec or 0, "hypes": hypes, "cheers": cheers},
                "activity": activity, "hours": hours, "top_channels": top_channels, "top_videos": top_videos,
                "big_channels": big_channels, "storage": storage, "resolution": resolution,
                "durations": durations, "added": added, "channels": app._channel_stats(c),
                "log_since": c.execute("SELECT MIN(day) FROM watch_log").fetchone()[0],
                "like_since": c.execute("SELECT date(MIN(ts),'unixepoch','localtime') FROM like_log").fetchone()[0]}

    def _channel_stats(self, c):
        rows = c.execute(
            "SELECT cm.channel AS name, COUNT(*) AS videos, COALESCE(SUM(v.size),0) AS size, "
            "COALESCE(SUM(v.duration),0) AS duration, MAX(v.mtime) AS latest, "
            "SUM(COALESCE(s.views,0)) AS views, "
            "SUM(CASE WHEN COALESCE(s.views,0)>0 THEN 1 ELSE 0 END) AS seen, "
            "SUM(CASE WHEN COALESCE(s.liked,0)>0 THEN s.liked ELSE 0 END) AS likes, "
            "SUM(COALESCE(s.bits,0)) AS bits, SUM(COALESCE(w.sec,0)) AS wsec, "
            "SUM(COALESCE(h.n,0)) AS hypes, SUM(COALESCE(ch.n,0)) AS cheers, "
            "SUM(CASE WHEN rwd(v.path)=0 THEN 1 ELSE 0 END) AS unrev "
            "FROM channel_memberships cm JOIN videos v ON v.id=cm.video_id "
            "LEFT JOIN state s ON s.video_id=v.id "
            "LEFT JOIN (SELECT video_id, SUM(n)*2 AS sec FROM heat GROUP BY video_id) w ON w.video_id=v.id "
            "LEFT JOIN (SELECT video_id, COUNT(*) AS n FROM hype GROUP BY video_id) h ON h.video_id=v.id "
            "LEFT JOIN (SELECT video_id, COUNT(*) AS n FROM cheers GROUP BY video_id) ch ON ch.video_id=v.id "
            "GROUP BY cm.channel").fetchall()
        return [dict(r) for r in rows]

    def channels_info(self):
        app = self.app
        c = app.db()
        rows = c.execute(
            "SELECT cm.channel AS name, COUNT(*) AS count, MAX(v.mtime) AS latest, "
            "SUM(COALESCE(s.views,0)) AS views, SUM(COALESCE(v.duration,0)) AS duration, "
            "SUM(CASE WHEN rwd(v.path)=0 THEN 1 ELSE 0 END) AS unrev, "
            "SUM(CASE WHEN COALESCE(s.liked,0)>0 THEN s.liked ELSE 0 END) AS likes, "
            "SUM(COALESCE(s.bits,0)) AS bits, "
            "SUM(COALESCE(h.n,0)) AS hypes, SUM(COALESCE(w.seconds,0)) AS wsec, "
            "SUM(COALESCE(ch.n,0)) AS cheers "
            "FROM channel_memberships cm JOIN videos v ON v.id=cm.video_id "
            "LEFT JOIN state s ON s.video_id=v.id "
            "LEFT JOIN (SELECT video_id, COUNT(*) AS n FROM hype GROUP BY video_id) h ON h.video_id=v.id "
            "LEFT JOIN (SELECT video_id, SUM(COALESCE(n,0))*2 AS seconds FROM heat GROUP BY video_id) w ON w.video_id=v.id "
            "LEFT JOIN (SELECT video_id, COUNT(*) AS n FROM cheers GROUP BY video_id) ch ON ch.video_id=v.id "
            "GROUP BY cm.channel").fetchall()
        top_cheers = c.execute(
            "SELECT cm.channel AS channel, ct.name AS name, ct.color AS color, COUNT(*) AS count "
            "FROM cheers ch JOIN videos v ON v.id=ch.video_id "
            "JOIN channel_memberships cm ON cm.video_id=v.id "
            "JOIN cheer_types ct ON ct.id=ch.type "
            "GROUP BY cm.channel, ct.id, ct.name, ct.pos "
            "ORDER BY cm.channel, count DESC, ct.pos, ct.id").fetchall()
        top_by_channel = {}
        for r in top_cheers:
            top = top_by_channel.setdefault(r["channel"], [])
            if len(top) < 3:
                top.append({"name": r["name"], "count": r["count"], "color": r["color"] or "#3ddc84"})
        subs = {r[0] for r in c.execute("SELECT channel FROM subs")}
        hid = {r[0] for r in c.execute("SELECT channel FROM hidden")}
        return [{"name": r["name"], "count": r["count"], "latest": r["latest"], "views": r["views"] or 0,
                 "duration": r["duration"] or 0, "unrev": r["unrev"] or 0, "likes": r["likes"] or 0,
                 "bits": r["bits"] or 0,
                 "hypes": r["hypes"] or 0, "wsec": r["wsec"] or 0, "cheers": r["cheers"] or 0,
                 "top_cheers": top_by_channel.get(r["name"], []),
                 "top_cheer": (top_by_channel.get(r["name"]) or [{}])[0].get("name"),
                 "top_cheer_count": (top_by_channel.get(r["name"]) or [{}])[0].get("count", 0),
                 "subscribed": r["name"] in subs, "hidden": r["name"] in hid}
                for r in rows]

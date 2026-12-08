"""Servicios de LocalTube: post."""

import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

from .catalog import COMBO_KEYS


class PostService:
    def __init__(self, app):
        self.app = app

    def handle_post(self, path, body):
        app = self.app
        vid = body.get("id")
        if isinstance(vid, str):
            vid = app.resolve_vid(vid)
        if path == "/api/cheerpick":
            if "ids" not in body:
                return {"ok": False, "error": "Lista de reproducción no válida"}
            return app.cheer_pick(body)
        if path == "/api/playlist-video-cards":
            return app.playlist_video_cards(body.get("ids"))
        if path == "/api/playlists/create":
            return app.create_saved_playlist(body.get("name"))
        if path == "/api/playlists/rename":
            return app.rename_saved_playlist(body.get("playlist_id"), body.get("name"))
        if path == "/api/playlists/delete":
            return app.delete_saved_playlist(body.get("playlist_id"))
        if path == "/api/playlists/add-video":
            return app.add_saved_playlist_video(body.get("playlist_id"), body.get("video_id"))
        if path == "/api/playlists/add-channel":
            return app.add_saved_playlist_channel(body.get("playlist_id"), body.get("channel"))
        if path == "/api/playlists/remove":
            return app.remove_saved_playlist_video(body.get("playlist_id"), body.get("video_id"))
        if path == "/api/playlists/move":
            return app.move_saved_playlist_video(body.get("playlist_id"), body.get("video_id"), body.get("direction"))
        if path == "/api/video-channels":
            return app.save_video_channels(vid, body.get("channels"))
        if path == "/api/capture":
            return app.capture_ico(vid, body.get("t"), body.get("box"))
        if path == "/api/icon-delete":
            return app.delete_icon(body)
        if path == "/api/icon-smart-start":
            return app.icon_smart_start()
        if path == "/api/icon-smart-stop":
            app.icon_face["stop"] = True
            return {"ok": True}
        if path == "/api/player-state":
            return app.set_playback_state(body.get("client"), bool(body.get("playing")))
        elif path == "/api/duplicate-pause":
            app.status["duplicate_paused"] = bool(body.get("paused"))
            return {"ok": True, "paused": app.status["duplicate_paused"]}
        elif path == "/api/duplicate-workers":
            return app.set_duplicate_workers(body.get("workers"))
        elif path == "/api/duplicate-delete":
            survivors = body.get("survivors")
            return app.duplicate_delete(str(body.get("id") or ""),
                                    survivors if isinstance(survivors, list) else [])
        elif path == "/api/duplicate-dismiss":
            ids = body.get("ids")
            return app.duplicate_dismiss(ids if isinstance(ids, list) else [])
        elif path == "/api/duplicate-keep":
            ids = body.get("ids")
            return app.duplicate_keep(ids if isinstance(ids, list) else [])
        elif path == "/api/duplicate-restore":
            return app.duplicate_restore_dismissed()
        elif path == "/api/duplicate-reprocess":
            ids = body.get("ids")
            return app.duplicate_reprocess(ids if isinstance(ids, list) else [])
        elif path == "/api/duplicate-review-start":
            return app.duplicate_review_start()
        elif path == "/api/duplicate-review-stop":
            return app.duplicate_review_stop()
        elif path == "/api/duplicate-hash":
            return app.duplicate_hash(str(body.get("id") or ""))
        elif path == "/api/duplicate-rescan-folder":
            return app.duplicate_rescan_folder(body.get("folder"))
        c = app.db()
        if path == "/api/view":
            state = c.execute(
                "SELECT COALESCE(views,0), last_watched FROM state WHERE video_id=?", (vid,)
            ).fetchone() or [0, None]
            now = time.time()
            fields = {"views": state[0] + 1, "last_watched": now}
            if app._progress_expired(state[1], now):
                fields["progress"] = 0
            app.update_state(vid, **fields)
        elif path == "/api/split_file":
            return app.split_file(body)
        elif path == "/api/splits_cfg":
            cfg = {"n": min(9, max(1, int(body.get("n") or 4))), "dur": min(120, max(1, int(body.get("dur") or 4))),
                   "sort": body.get("sort") if body.get("sort") in ("least", "most") else "random",
                   "top": [x if x in ("only", "no") else ("only" if x is True else "") for x in (body.get("top") or [])][:9],
                   "hype": [x if x in ("only", "no") else ("only" if x is True else "") for x in (body.get("hype") or [])][:9],
                   "like": [x if x in ("only", "no") else ("only" if x is True else "") for x in (body.get("like") or [])][:9],
                   "kind": [x if x in ("i", "v") else "all" for x in (body.get("kind") or [])][:9],
                   "short": [x is not False for x in (body.get("short") or [])][:9],
                   "long": [x is not False for x in (body.get("long") or [])][:9],
                   "any": [x is True for x in (body.get("any") or [])][:9],
                   "cells": [[str(x) for x in cell] for cell in (body.get("cells") or [])][:9]}
            c.execute("INSERT OR REPLACE INTO kv(k,v) VALUES('splits',?)", (json.dumps(cfg),))
            c.commit()
            return {"ok": True}
        elif path == "/api/heat":
            b = min(99, max(0, int(body.get("b", 0))))
            c.execute("INSERT INTO heat(video_id,b,n) VALUES(?,?,1) ON CONFLICT(video_id,b) DO UPDATE SET n=n+1", (vid, b))
            now = time.localtime()
            c.execute("INSERT INTO watch_log(day,hour,video_id,sec) VALUES(?,?,?,2) "
                      "ON CONFLICT(day,hour,video_id) DO UPDATE SET sec=sec+2",
                      (time.strftime("%Y-%m-%d", now), now.tm_hour, vid))
            c.commit()
        elif path == "/api/progress":
            t, d = float(body.get("t") or 0), float(body.get("d") or 0)
            done = 1 if d > 0 and t >= d * 0.95 else 0
            app.update_state(vid, progress=0 if done else t, completed=done, last_watched=time.time())
        elif path == "/api/duration":
            c.execute("UPDATE videos SET duration=? WHERE id=? AND COALESCE(duration,0)=0", (float(body.get("d") or 0), vid))
            c.commit()
        elif path == "/api/like":
            cur = (c.execute("SELECT COALESCE(liked,0) FROM state WHERE video_id=?", (vid,)).fetchone() or [0])[0]
            want = int(body.get("v", 0))
            if want > 0:
                new = 1 if cur < 0 else cur + 1
            elif cur > 0:
                new = cur - 1
            else:
                new = 0 if cur < 0 else -1
            app.update_state(vid, liked=new)
            delta = max(new, 0) - max(cur, 0)
            if delta:
                c.execute("INSERT INTO like_log(video_id,ts,d) VALUES(?,?,?)", (vid, time.time(), delta))
                c.commit()
        elif path == "/api/bits":
            cur = (c.execute("SELECT COALESCE(bits,0) FROM state WHERE video_id=?", (vid,)).fetchone() or [0])[0]
            app.update_state(vid, bits=cur + 1)
            app._best_cache["at"] = 0
        elif path == "/api/later":
            cur = (c.execute("SELECT COALESCE(later,0) FROM state WHERE video_id=?", (vid,)).fetchone() or [0])[0]
            app.update_state(vid, later=0 if cur else 1)
        elif path == "/api/seen":
            app.update_state(vid, completed=1 if body.get("v", 1) else 0, progress=0)
        elif path == "/api/hype":
            t = max(0.0, float(body.get("t") or 0))
            c.execute("INSERT INTO hype(video_id, t, ts) VALUES(?,?,?)", (vid, t, time.time()))
            c.commit()
        elif path == "/api/cheer":
            t = max(0.0, float(body.get("t") or 0))
            raw_type = body.get("type")
            if raw_type is not None:
                if not str(raw_type).isdigit() or not c.execute(
                    "SELECT 1 FROM cheer_types WHERE id=?", (int(raw_type),)
                ).fetchone():
                    return {"ok": False, "error": "El tipo de Cheer ya no existe"}
                raw_type = int(raw_type)
            c.execute("INSERT INTO cheers(video_id, t, ts, type) VALUES(?,?,?,?)", (vid, t, time.time(), raw_type))
            c.commit()
        elif path == "/api/cheer_type":
            c.execute("UPDATE cheers SET type=? WHERE id=? AND video_id=?",
                      (int(body["type"]) if body.get("type") is not None else None, int(body.get("hid") or 0), vid))
            c.commit()
        elif path == "/api/cheer_edit":
            cheer_id = int(body.get("hid") or 0)
            cheer_time = float(body.get("t"))
            if not math.isfinite(cheer_time) or cheer_time < 0:
                return {"ok": False, "error": "El segundo del Cheer no es válido"}
            raw_type = body.get("type")
            cheer_type = int(raw_type) if raw_type not in (None, "") else None
            if cheer_type is not None and not c.execute(
                "SELECT 1 FROM cheer_types WHERE id=?", (cheer_type,)
            ).fetchone():
                return {"ok": False, "error": "El tipo de Cheer ya no existe"}
            cur = c.execute(
                "UPDATE cheers SET t=?, type=? WHERE id=? AND video_id=?",
                (cheer_time, cheer_type, cheer_id, vid),
            )
            if not cur.rowcount:
                return {"ok": False, "error": "No se encontró ese Cheer en este vídeo"}
            c.commit()
        elif path == "/api/ctypes":
            items = [t for t in (body.get("types") or []) if str(t.get("name", "")).strip()][:10]
            keep = [int(t["id"]) for t in items if t.get("id")]
            old = [r[0] for r in c.execute("SELECT id FROM cheer_types")]
            for oid in old:
                if oid not in keep:
                    c.execute("DELETE FROM cheer_types WHERE id=?", (oid,))
                    c.execute("UPDATE cheers SET type=NULL WHERE type=?", (oid,))
            for i, t in enumerate(items):
                name = str(t["name"]).strip()[:30]
                color = str(t.get("color") or "")
                color = color if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else "#3ddc84"
                if t.get("id") and int(t["id"]) in old:
                    c.execute("UPDATE cheer_types SET name=?, pos=?, color=? WHERE id=?", (name, i, color, int(t["id"])))
                else:
                    c.execute("INSERT INTO cheer_types(name, pos, color) VALUES(?,?,?)", (name, i, color))
            c.commit()
            return {"ok": True, "ctypes": app.ctype_list()}
        elif path == "/api/ccombos":
            valid = {r[0] for r in c.execute("SELECT id FROM cheer_types")}
            items = []
            used_keys = set()
            for x in (body.get("combos") or []):
                name = str(x.get("name", "")).strip()[:30]
                types = []
                for t in x.get("types") or []:
                    if isinstance(t, int) and t in valid and t not in types:
                        types.append(t)
                if name and len(types) >= 2:
                    shortcut = x.get("shortcut", "")
                    if not isinstance(shortcut, str):
                        return {"ok": False, "error": "La tecla del combo no es válida"}
                    shortcut = shortcut.lower()
                    if shortcut and shortcut not in COMBO_KEYS:
                        return {"ok": False, "error": "Esa tecla está reservada o no se puede asignar"}
                    if shortcut and shortcut in used_keys:
                        return {"ok": False, "error": "Esa tecla ya está asignada a otro combo"}
                    if shortcut:
                        used_keys.add(shortcut)
                    items.append((x.get("id"), name, ",".join(map(str, types)), shortcut))
            old = {r[0] for r in c.execute("SELECT id FROM cheer_combos")}
            keep = {int(i) for i, _, _, _ in items if isinstance(i, int) and i in old}
            for oid in old - keep:
                c.execute("DELETE FROM cheer_combos WHERE id=?", (oid,))
            for pos, (cid, name, types, shortcut) in enumerate(items):
                if cid in keep:
                    c.execute("UPDATE cheer_combos SET name=?, types=?, pos=?, shortcut=? WHERE id=?", (name, types, pos, shortcut, cid))
                else:
                    c.execute("INSERT INTO cheer_combos(name, types, pos, shortcut) VALUES(?,?,?,?)", (name, types, pos, shortcut))
            c.commit()
            return {"ok": True, "ccombos": app.ccombo_list()}
        elif path == "/api/cheer_combo":
            combo = next((x for x in app.ccombo_list() if x["id"] == int(body.get("combo") or 0)), None)
            if not combo:
                return {"ok": False, "error": "Ese combo ya no existe"}
            types = combo["types"]
            if body.get("hid"):
                row = c.execute("SELECT t FROM cheers WHERE id=? AND video_id=?", (int(body["hid"]), vid)).fetchone()
                if not row:
                    return {"ok": False, "error": "No se encontró ese Cheer en este vídeo"}
                t = row[0]
                c.execute("UPDATE cheers SET type=? WHERE id=?", (types[0], int(body["hid"])))
                types = types[1:]
            else:
                t = float(body.get("t") or 0)
                if not math.isfinite(t) or t < 0:
                    return {"ok": False, "error": "El segundo del Cheer no es válido"}
            now = time.time()
            c.executemany("INSERT INTO cheers(video_id, t, ts, type) VALUES(?,?,?,?)", [(vid, t, now, ty) for ty in types])
            c.commit()
        elif path == "/api/cheer_del":
            c.execute("DELETE FROM cheers WHERE id=? AND video_id=?", (int(body.get("hid") or 0), vid))
            c.commit()
        elif path == "/api/hype_del":
            c.execute("DELETE FROM hype WHERE id=? AND video_id=?", (int(body.get("hid") or 0), vid))
            c.commit()
        elif path == "/api/hide":
            name = body.get("channel")
            if c.execute("SELECT 1 FROM hidden WHERE channel=?", (name,)).fetchone():
                c.execute("DELETE FROM hidden WHERE channel=?", (name,))
                hidden = False
            else:
                c.execute("INSERT INTO hidden(channel, ts) VALUES(?,?)", (name, time.time()))
                c.execute("DELETE FROM subs WHERE channel=?", (name,))
                hidden = True
            c.commit()
            return {"ok": True, "hidden": hidden}
        elif path == "/api/sub":
            name = body.get("channel")
            if c.execute("SELECT 1 FROM subs WHERE channel=?", (name,)).fetchone():
                c.execute("DELETE FROM subs WHERE channel=?", (name,))
            else:
                c.execute("INSERT INTO subs(channel, ts) VALUES(?,?)", (name, time.time()))
            c.commit()
        elif path in ("/api/top", "/api/reviewed", "/api/hypename", "/api/rename"):
            row = c.execute("SELECT id, path FROM videos WHERE id=?", (vid,)).fetchone()
            if not row:
                return {"ok": False, "error": "Vídeo no encontrado"}
            folder, fname = os.path.split(row["path"])
            if path == "/api/rename":
                stem = str(body.get("name") or "").strip().rstrip(". ")
                if not stem or re.search(r'[<>:"/\\|?*\x00-\x1f]', stem):
                    return {"ok": False, "error": "Nombre no válido"}
                fname_new = stem + os.path.splitext(fname)[1]
                if fname_new == fname:
                    return {"ok": True, "new_id": vid, "changed": False}
            elif path == "/api/reviewed":
                if "rwd" in fname.lower():
                    return {"ok": True, "new_id": vid, "changed": False}
                stem, ext = os.path.splitext(fname)
                fname_new = stem + "_rwd" + ext
            elif path == "/api/hypename":
                fname_new = app.toggle_hype_name(fname)
            else:
                fname_new = fname[4:] if fname.upper().startswith("TOP ") else "TOP " + fname
            newp = os.path.join(folder, fname_new)
            if os.path.exists(newp):
                return {"ok": False, "error": "Ya existe un archivo con ese nombre"}
            err = None
            for _ in range(15):
                try:
                    os.rename(row["path"], newp)
                    err = None
                    break
                except PermissionError as exc:
                    err = exc
                    time.sleep(0.3)
                except OSError as exc:
                    err = exc
                    break
            if err:
                return {"ok": False, "error": "No se pudo renombrar (archivo en uso): %s" % err}
            nid = app.vid_id(newp)
            title = app.clean_title(Path(newp).stem)
            c.execute("DELETE FROM videos WHERE id=?", (nid,))
            c.execute("UPDATE videos SET id=?, path=?, title=?, title_l=? WHERE id=?", (nid, newp, title, title.lower(), vid))
            if c.execute("SELECT 1 FROM state WHERE video_id=?", (vid,)).fetchone():
                c.execute("DELETE FROM state WHERE video_id=?", (nid,))
            c.execute("UPDATE state SET video_id=? WHERE video_id=?", (nid, vid))
            c.execute("UPDATE hype SET video_id=? WHERE video_id=?", (nid, vid))
            c.execute("UPDATE cheers SET video_id=? WHERE video_id=?", (nid, vid))
            c.execute("UPDATE OR REPLACE heat SET video_id=? WHERE video_id=?", (nid, vid))
            app._merge_video_logs(c, vid, nid)
            app._move_video_channels(c, vid, nid)
            app._move_playlist_video(c, vid, nid)
            c.commit()
            app._invalidate_duplicate_groups()
            try:
                os.replace(app.THUMB_DIR / (vid + ".jpg"), app.THUMB_DIR / (nid + ".jpg"))
            except OSError:
                pass
            app.moved_ids[vid] = nid
            return {"ok": True, "new_id": nid, "changed": True, "top": fname_new.upper().startswith("TOP ")}
        elif path == "/api/move":
            row = c.execute("SELECT id, path FROM videos WHERE id=?", (vid,)).fetchone()
            if not row:
                return {"ok": False, "error": "V\u00eddeo no encontrado"}
            try:
                root = app.ROOTS[int(body.get("ri"))]
            except (ValueError, TypeError, IndexError):
                return {"ok": False, "error": "Destino no v\u00e1lido"}
            rel = str(body.get("rel") or "").replace("\\", "/").strip("/")
            parts = [p for p in rel.split("/") if p]
            if not parts or any(p in (".", "..") or app.is_ico_bak(p) for p in parts):
                return {"ok": False, "error": "Destino no v\u00e1lido"}
            dest_dir = os.path.abspath(os.path.join(root, *parts))
            if not dest_dir.lower().startswith(os.path.abspath(root).lower() + os.sep) or not os.path.isdir(dest_dir):
                return {"ok": False, "error": "La carpeta de destino no existe"}
            src = row["path"]
            newp = os.path.join(dest_dir, os.path.basename(src))
            if os.path.normcase(os.path.abspath(newp)) == os.path.normcase(os.path.abspath(src)):
                return {"ok": False, "error": "El v\u00eddeo ya est\u00e1 en esa carpeta"}
            try:
                newp = app.move_target_path(dest_dir, src)
            except OSError as exc:
                return {"ok": False, "error": "No se pudo generar un nombre \u00fanico en el destino: %s" % exc}
            err = None
            for _ in range(15):
                try:
                    shutil.move(src, newp)
                    err = None
                    break
                except PermissionError as exc:
                    err = exc
                    time.sleep(0.3)
                except OSError as exc:
                    err = exc
                    break
            if err:
                return {"ok": False, "error": "No se pudo mover (archivo en uso): %s" % err}
            nid = app.vid_id(newp)
            channel = parts[0]
            c.execute("DELETE FROM videos WHERE id=?", (nid,))
            c.execute("UPDATE videos SET id=?, path=?, channel=? WHERE id=?", (nid, newp, channel, vid))
            if c.execute("SELECT 1 FROM state WHERE video_id=?", (vid,)).fetchone():
                c.execute("DELETE FROM state WHERE video_id=?", (nid,))
            c.execute("UPDATE state SET video_id=? WHERE video_id=?", (nid, vid))
            c.execute("UPDATE hype SET video_id=? WHERE video_id=?", (nid, vid))
            c.execute("UPDATE cheers SET video_id=? WHERE video_id=?", (nid, vid))
            c.execute("UPDATE OR REPLACE heat SET video_id=? WHERE video_id=?", (nid, vid))
            app._move_video_channels(c, vid, nid)
            app._move_playlist_video(c, vid, nid)
            c.execute(
                "INSERT OR REPLACE INTO move_history(ri, rel, moved_at) VALUES(?, ?, ?)",
                (int(body.get("ri")), "/".join(parts), time.time()),
            )
            c.commit()
            app._invalidate_duplicate_groups()
            try:
                os.replace(app.THUMB_DIR / (vid + ".jpg"), app.THUMB_DIR / (nid + ".jpg"))
            except OSError:
                pass
            app.moved_ids[vid] = nid
            return {"ok": True, "new_id": nid, "channel": channel,
                    "renamed": os.path.basename(newp) != os.path.basename(src),
                    "filename": os.path.basename(newp)}
        elif path == "/api/delete":
            row = c.execute("SELECT id, path FROM videos WHERE id=?", (vid,)).fetchone()
            if not row:
                return {"ok": False, "error": "Vídeo no encontrado"}
            transfer_to = str(body.get("transfer_to") or "")
            transfer_path = ""
            if transfer_to and (transfer_to == vid or not c.execute(
                    "SELECT 1 FROM videos WHERE id=?", (transfer_to,)).fetchone()):
                return {"ok": False, "error": "Vídeo superviviente no válido"}
            if transfer_to:
                target = c.execute("SELECT path FROM videos WHERE id=?", (transfer_to,)).fetchone()
                transferred = app._transfer_split_filename_marks(row["path"], target["path"], transfer_to)
                if not transferred["ok"]:
                    return transferred
                transfer_to = transferred["video_id"]
                transfer_path = transferred["path"]
            err = None
            for _ in range(15):
                try:
                    app.to_recycle_bin(row["path"])
                    err = None
                    break
                except PermissionError as exc:
                    err = exc
                    time.sleep(0.3)
                except OSError as exc:
                    err = exc
                    break
            if err:
                return {"ok": False, "error": "No se pudo borrar (archivo en uso): %s" % err}
            if transfer_to:
                app._merge_video_history(c, vid, transfer_to)
                app._merge_split_path_metadata(c, row["path"], transfer_path)
            app._remove_playlist_video(c, vid)
            for sql in ("DELETE FROM videos WHERE id=?", "DELETE FROM state WHERE video_id=?",
                        "DELETE FROM hype WHERE video_id=?", "DELETE FROM cheers WHERE video_id=?",
                        "DELETE FROM heat WHERE video_id=?", "DELETE FROM video_channels WHERE video_id=?"):
                c.execute(sql, (vid,))
            c.commit()
            app._invalidate_duplicate_groups()
            try:
                (app.THUMB_DIR / (vid + ".jpg")).unlink()
            except OSError:
                pass
            return {"ok": True, "deleted": True}
        elif path == "/api/rescan":
            threading.Thread(target=lambda: (app.scan(), app.import_legacy()), daemon=True).start()
            return {"ok": True}
        else:
            return None
        if vid:
            r = c.execute(app.BASE_SELECT + "WHERE v.id=?", (vid,)).fetchone()
            return {"ok": True, "video": app.video_dict(r) if r else None,
                    "moments": app.hype_list(vid) if path.startswith("/api/hype") else None,
                    "cheers": app.cheer_list(vid) if path.startswith("/api/cheer") else None}
        return {"ok": True}

"""
LocalTube - un "YouTube" local para tus carpetas de vídeo.

    python localtube.py                 -> http://localhost:5010
    python localtube.py --port 8080 --lan
    python localtube.py --root "E:\\otros" --root "D:\\mas"

Cada subcarpeta de primer nivel dentro de una raíz es un "canal".
Solo usa la librería estándar. Necesita ffmpeg/ffprobe para miniaturas,
duraciones y convertir formatos que el navegador no soporta (por ejemplo,
vid, mkv, flv, avi o wmv).
La búsqueda usa el índice FTS5 de SQLite si está disponible y conserva LIKE como alternativa.
"""

import argparse
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import socket
import threading
import time
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path

from localtube_services.library import LibraryService
from localtube_services.duplicate_scan import DuplicateScanService
from localtube_services.duplicate_match import DuplicateMatchService
from localtube_services.duplicate_review import DuplicateReviewService
from localtube_services.duplicate_actions import DuplicateActionsService
from localtube_services.icons import IconService
from localtube_services.recommendations import RecommendationService
from localtube_services.catalog import CatalogService
from localtube_services.playlists import PlaylistService
from localtube_services.stats import StatsService
from localtube_services.splits import SplitService
from localtube_services.post import PostService
from localtube_services.http import LocalTubeHandler

BASE_DIR = Path(__file__).resolve().parent
UI_DIR = BASE_DIR / "localtube_ui"
DATA_DIR = BASE_DIR / "localtube_data"
THUMB_DIR = DATA_DIR / "thumbs"
FRAGMENT_FILE = DATA_DIR / "video_fragments.json"
DB_PATH = DATA_DIR / "localtube.db"
LEGACY_DB = BASE_DIR / "videos.db"

DEFAULT_ROOTS = [r"F:\ORACLE\NET", r"D:\ORACLE\network"]
VIDEO_EXT = {
    ".3g2", ".3gp", ".asf", ".avi", ".divx", ".f4v", ".flv", ".m1v", ".m2t", ".m2ts",
    ".m2v", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".mpe", ".mxf", ".mts",
    ".nut", ".ogm", ".ogv", ".rm", ".rmvb", ".ts", ".vid", ".vob", ".webm", ".wmv", ".wtv",
}
ALWAYS_TRANSCODE = VIDEO_EXT - {".m4v", ".mov", ".mp4", ".webm"}
CONTINUE_WATCHING_TTL = 3 * 24 * 60 * 60
NO_CHANNEL = "(Sin canal)"
ICO_BAK = "ico bak"


def is_ico_bak(name):
    """Carpeta de iconos antiguos: invisible para todo salvo los iconos de canal."""
    return str(name or "").strip().lower() == ICO_BAK
NOFLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

ROOTS = list(DEFAULT_ROOTS)
AUTO_SCAN_INTERVAL = 30
moved_ids = {}
scan_lock = threading.Lock()
duplicate_scan_lock = threading.Lock()
duplicate_folder_request_lock = threading.Lock()
thumb_sem = threading.Semaphore(3)
status = {"scanning": False, "count": 0, "last_scan": 0, "legacy": False,
          "library_version": 0, "last_changes": {},
          "duplicate_scanning": False, "duplicate_scanned": 0, "duplicate_total": 0,
          "duplicate_last_scan": 0, "duplicate_error": "", "duplicate_phase": "",
          "duplicate_current_file": "", "duplicate_current_kind": "",
          "duplicate_current_step": "", "duplicate_current_percent": None,
          "duplicate_paused": True,
          "duplicate_folder_scan": {"running": False, "queued": False, "folder": "",
                                    "scanned": 0, "total": 0, "phase": "", "error": "",
                                    "finished": 0},
          "review_running": False, "review_stop": False, "review_total": 0, "review_done": 0,
          "review_found": 0, "review_rejected": 0, "review_skipped": 0,
          "review_current": "", "review_step": "", "review_error": "",
          "review_finished": 0, "review_matches": [], "review_nonmatches": [], "reprocess": {}}
review_lock = threading.Lock()
recency = {"min": 0.0, "span": 1.0}
playback_clients = {}
playback_clients_lock = threading.Lock()
duplicate_groups_cache = None
duplicate_groups_cache_version = 0
duplicate_groups_cache_lock = threading.Lock()
duplicate_view_cache = {"at": 0.0, "version": -1, "value": None}
duplicate_view_cache_lock = threading.Lock()
fragment_state = {"ids": None, "key": None, "computing": False, "done_at": 0.0, "loaded": False}
fragment_lock = threading.Lock()
preview_sem = threading.BoundedSemaphore(2)
search_fts_enabled = False
avatar_misses = {}
avatar_cache_lock = threading.Lock()


def _invalidate_duplicate_groups():
    global duplicate_groups_cache, duplicate_groups_cache_version
    with duplicate_groups_cache_lock:
        duplicate_groups_cache = None
        duplicate_groups_cache_version += 1
    with duplicate_view_cache_lock:
        duplicate_view_cache.update(at=0.0, version=-1, value=None)


def find_tool(name):
    found = shutil.which(name)
    if found:
        return found
    for cand in (Path(r"D:\projects\FINANZAS\tools") / (name + ".exe"), BASE_DIR / (name + ".exe")):
        if cand.exists():
            return str(cand)
    return None


FFMPEG = find_tool("ffmpeg")
FFPROBE = find_tool("ffprobe")

# ----------------------------------------------------------------------------
# Base de datos
# ----------------------------------------------------------------------------
_local = threading.local()


def _rnd(vid, seed):
    return (zlib.crc32(("%s:%s" % (vid, seed)).encode()) & 0xFFFFFFFF) / 0xFFFFFFFF


def _score(vid, mtime, completed, seed):
    rec = ((mtime or 0) - recency["min"]) / recency["span"]
    return _rnd(vid, seed) + 0.6 * rec - (0.5 if completed else 0.0)


def db():
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(str(DB_PATH), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.create_function("rnd", 2, _rnd)
        conn.create_function("rwd", 1, lambda p: 1 if "rwd" in os.path.basename(p or "").lower() else 0)
        conn.create_function("score", 4, _score)
        conn.create_function("path_name", 1, lambda p: os.path.basename(p or ""))
        conn.create_function("path_parent_name", 1, lambda p: os.path.basename(os.path.dirname(p or "")))
        _local.conn = conn
    return conn


def init_db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    c = db()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS videos(
            id TEXT PRIMARY KEY, path TEXT NOT NULL, channel TEXT NOT NULL,
            title TEXT NOT NULL, title_l TEXT NOT NULL, size INTEGER, mtime REAL,
            duration REAL, width INTEGER, height INTEGER);
        CREATE INDEX IF NOT EXISTS ix_v_channel ON videos(channel);
        CREATE INDEX IF NOT EXISTS ix_v_mtime ON videos(mtime);
        CREATE INDEX IF NOT EXISTS ix_v_path_nocase ON videos(path COLLATE NOCASE);
        CREATE TABLE IF NOT EXISTS video_channels(
            video_id TEXT NOT NULL, channel TEXT NOT NULL,
            PRIMARY KEY(video_id, channel));
        CREATE INDEX IF NOT EXISTS ix_video_channels_channel ON video_channels(channel);
        CREATE TABLE IF NOT EXISTS playlists(
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            created_at REAL NOT NULL, revision INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS playlist_items(
            playlist_id INTEGER NOT NULL, video_id TEXT NOT NULL, position INTEGER NOT NULL,
            PRIMARY KEY(playlist_id, video_id));
        CREATE INDEX IF NOT EXISTS ix_playlist_items_order ON playlist_items(playlist_id, position, video_id);
        CREATE INDEX IF NOT EXISTS ix_playlist_items_video ON playlist_items(video_id);
        CREATE VIEW IF NOT EXISTS channel_memberships AS
            SELECT id AS video_id, channel FROM videos
            UNION
            SELECT vc.video_id, vc.channel FROM video_channels vc
            JOIN videos v ON v.id=vc.video_id;
        CREATE TABLE IF NOT EXISTS state(
            video_id TEXT PRIMARY KEY, views INTEGER DEFAULT 0, progress REAL DEFAULT 0,
            last_watched REAL, liked INTEGER DEFAULT 0, later INTEGER DEFAULT 0,
            completed INTEGER DEFAULT 0, bits INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS subs(channel TEXT PRIMARY KEY, ts REAL);
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS hidden(channel TEXT PRIMARY KEY, ts REAL);
        CREATE TABLE IF NOT EXISTS hype(
            id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL, t REAL NOT NULL, ts REAL);
        CREATE INDEX IF NOT EXISTS ix_hype_v ON hype(video_id);
        CREATE TABLE IF NOT EXISTS cheers(
            id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL, t REAL NOT NULL, ts REAL);
        CREATE INDEX IF NOT EXISTS ix_cheers_v ON cheers(video_id);
        CREATE TABLE IF NOT EXISTS heat(video_id TEXT NOT NULL, b INTEGER NOT NULL, n INTEGER DEFAULT 0, PRIMARY KEY(video_id, b));
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS smviews(path TEXT PRIMARY KEY, views INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS smlikes(path TEXT PRIMARY KEY, ts REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS cheer_types(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, pos INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS cheer_combos(
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, types TEXT NOT NULL, pos INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS duplicate_files(
            file_id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
            size INTEGER NOT NULL, mtime REAL NOT NULL, sha256 TEXT NOT NULL,
            dhash TEXT, checked_at REAL NOT NULL, vhashes TEXT NOT NULL DEFAULT '');
        CREATE INDEX IF NOT EXISTS ix_duplicate_sha ON duplicate_files(sha256);
        CREATE TABLE IF NOT EXISTS duplicate_dismissed(key TEXT PRIMARY KEY, ts REAL);
        CREATE TABLE IF NOT EXISTS duplicate_nonmatches(key TEXT PRIMARY KEY, ts REAL);
        CREATE TABLE IF NOT EXISTS move_history(
            ri INTEGER NOT NULL, rel TEXT NOT NULL, moved_at REAL NOT NULL,
            PRIMARY KEY(ri, rel));
        CREATE TABLE IF NOT EXISTS icon_faces(
            path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime REAL NOT NULL, score REAL, ts REAL);
        CREATE TABLE IF NOT EXISTS watch_log(
            day TEXT NOT NULL, hour INTEGER NOT NULL, video_id TEXT NOT NULL, sec INTEGER DEFAULT 0,
            PRIMARY KEY(day, hour, video_id));
        CREATE TABLE IF NOT EXISTS like_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL, ts REAL NOT NULL, d INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS ix_like_log_ts ON like_log(ts);
        CREATE TABLE IF NOT EXISTS media_dur(path TEXT PRIMARY KEY, size INTEGER, mtime REAL, duration REAL);
    """)
    migrations = (
        (1, "duplicate_files", "vhashes", "TEXT NOT NULL DEFAULT ''"),
        (2, "icon_faces", "emb", "TEXT"),
        (3, "cheers", "type", "INTEGER"),
        (4, "cheer_types", "color", "TEXT"),
        (5, "state", "bits", "INTEGER DEFAULT 0"),
        (6, "cheer_combos", "shortcut", "TEXT NOT NULL DEFAULT ''"),
    )
    version = c.execute("PRAGMA user_version").fetchone()[0]
    for migration_version, table, column, definition in migrations:
        if version >= migration_version:
            continue
        columns = {row["name"] for row in c.execute("PRAGMA table_info(%s)" % table)}
        if column not in columns:
            c.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, column, definition))
        c.execute("PRAGMA user_version=%d" % migration_version)
        c.commit()
        version = migration_version
    _setup_search_index(c)
    c.commit()
    update_recency()


def _setup_search_index(conn):
    global search_fts_enabled
    try:
        conn.executescript("""
            CREATE VIRTUAL TABLE IF NOT EXISTS video_search
                USING fts5(title_l, tokenize='trigram');
            CREATE VIRTUAL TABLE IF NOT EXISTS channel_search
                USING fts5(video_id UNINDEXED, channel, tokenize='trigram');
            CREATE TRIGGER IF NOT EXISTS videos_search_insert AFTER INSERT ON videos BEGIN
                INSERT INTO video_search(rowid, title_l) VALUES (new.rowid, new.title_l);
                INSERT INTO channel_search(video_id, channel) VALUES (new.id, new.channel);
            END;
            CREATE TRIGGER IF NOT EXISTS videos_search_delete AFTER DELETE ON videos BEGIN
                DELETE FROM video_search WHERE rowid=old.rowid;
                DELETE FROM channel_search WHERE video_id=old.id;
            END;
            CREATE TRIGGER IF NOT EXISTS videos_search_update AFTER UPDATE OF id, title_l, channel ON videos BEGIN
                DELETE FROM video_search WHERE rowid=old.rowid;
                INSERT INTO video_search(rowid, title_l) VALUES (new.rowid, new.title_l);
                DELETE FROM channel_search WHERE video_id=old.id;
                INSERT INTO channel_search(video_id, channel) VALUES (new.id, new.channel);
                INSERT INTO channel_search(video_id, channel)
                    SELECT video_id, channel FROM video_channels
                    WHERE video_id=new.id AND channel<>new.channel;
            END;
            CREATE TRIGGER IF NOT EXISTS video_channels_search_insert AFTER INSERT ON video_channels BEGIN
                INSERT INTO channel_search(video_id, channel)
                    SELECT new.video_id, new.channel
                    WHERE NOT EXISTS (
                        SELECT 1 FROM channel_search
                        WHERE video_id=new.video_id AND channel=new.channel);
            END;
            CREATE TRIGGER IF NOT EXISTS video_channels_search_delete AFTER DELETE ON video_channels BEGIN
                DELETE FROM channel_search WHERE video_id=old.video_id AND channel=old.channel
                    AND old.channel<>(SELECT channel FROM videos WHERE id=old.video_id);
            END;
        """)
        conn.execute(
            "INSERT INTO video_search(rowid,title_l) "
            "SELECT rowid,title_l FROM videos v WHERE NOT EXISTS "
            "(SELECT 1 FROM video_search s WHERE s.rowid=v.rowid)")
        conn.execute(
            "INSERT INTO channel_search(video_id,channel) "
            "SELECT id,channel FROM videos v WHERE NOT EXISTS "
            "(SELECT 1 FROM channel_search s WHERE s.video_id=v.id AND s.channel=v.channel)")
        conn.execute(
            "INSERT INTO channel_search(video_id,channel) "
            "SELECT vc.video_id,vc.channel FROM video_channels vc "
            "JOIN videos v ON v.id=vc.video_id WHERE vc.channel<>v.channel "
            "AND NOT EXISTS (SELECT 1 FROM channel_search s "
            "WHERE s.video_id=vc.video_id AND s.channel=vc.channel)")
        search_fts_enabled = True
    except sqlite3.OperationalError as exc:
        search_fts_enabled = False
        print("Aviso: búsqueda FTS5 no disponible; se usará LIKE:", exc)


def update_recency():
    row = db().execute("SELECT MIN(mtime), MAX(mtime), COUNT(*) FROM videos").fetchone()
    lo, hi = row[0] or 0.0, row[1] or 1.0
    recency["min"], recency["span"] = lo, max(hi - lo, 1.0)
    status["count"] = row[2]


# ----------------------------------------------------------------------------
# Escaneo de carpetas
# ----------------------------------------------------------------------------


def auto_scan_worker(interval=AUTO_SCAN_INTERVAL):
    """Vuelve a mirar las carpetas periódicamente para detectar vídeos nuevos o movidos."""
    while True:
        time.sleep(interval)
        try:
            scan()
        except Exception as exc:
            print("Aviso: fallo en el escaneo automático:", exc)


IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
ICO_EXT = ".ico"
AVATAR_DIR = DATA_DIR / "avatars"


def set_playback_state(client_id, playing):
    if not isinstance(client_id, str) or not client_id or len(client_id) > 80:
        return {"ok": False, "error": "Identificador de reproductor no válido"}
    with playback_clients_lock:
        if playing:
            playback_clients[client_id] = time.time()
        else:
            playback_clients.pop(client_id, None)
    return {"ok": True}


def is_video_playing():
    now = time.time()
    with playback_clients_lock:
        expired = [key for key, ts in playback_clients.items() if now - ts > 90]
        for key in expired:
            del playback_clients[key]
        return bool(playback_clients)


def _wait_until_idle():
    while is_video_playing() or status["duplicate_paused"]:
        status["duplicate_phase"] = (
            "Pausado por ti" if status["duplicate_paused"]
            else "Pausado: hay un vídeo reproduciéndose")
        time.sleep(1 if not status["duplicate_paused"] else 0.3)
    if status["duplicate_phase"].startswith("Pausado") and not (
            is_video_playing() or status["duplicate_paused"]):
        status["duplicate_phase"] = "Analizando archivos"


DUPLICATE_WORKERS = int(os.environ.get('LOCALTUBE_DUP_WORKERS', '4'))
if not 1 <= DUPLICATE_WORKERS <= 32:
    raise ValueError("LOCALTUBE_DUP_WORKERS debe estar entre 1 y 32")


DEEP_BITS = 24  # de 256 bits (el mismo ~9 % de margen que el análisis normal, pero con 4 veces más detalle)


class _Stopped(Exception):
    pass


_hashing_ids = set()
_hashing_lock = threading.Lock()


_ico_cache = {}


ICON_FACE_MODEL = "Facenet512"
ICON_FACE_MIN_WOMAN = 60.0
ICON_FACE_MIN_CONF = 0.9
ICON_FACE_MIN_PX = 30
# Distancia coseno mediana de un icono al resto de su carpeta a partir de la cual se considera otra persona.
ICON_FACE_OTHER_DIST = 0.85
# Si la mediana de la carpeta supera esto, la carpeta mezcla personas y no se decide nada.
ICON_FACE_MIXED_DIST = 0.70
ICON_FACE_MIN_GROUP = 4
ICO_BAK_MAX = 10
icon_face = {"running": False, "stop": False, "phase": "", "total": 0, "done": 0, "deleted": 0, "kept": 0,
             "skipped": 0, "cached": 0, "dupes": 0, "nofaces": 0, "others": 0, "excess": 0,
             "current": "", "error": "", "finished": 0, "removed": []}
icon_face_lock = threading.Lock()


# ----------------------------------------------------------------------------
# Consultas
# ----------------------------------------------------------------------------
BASE_SELECT = (
    "SELECT v.id, v.title, v.channel, v.size, v.mtime, v.duration, v.width, v.height, v.path, "
    "COALESCE(s.views,0) AS views, COALESCE(s.progress,0) AS progress, s.last_watched AS last_watched, "
    "COALESCE(s.liked,0) AS liked, COALESCE(s.later,0) AS later, COALESCE(s.completed,0) AS completed, "
    "COALESCE(s.bits,0) AS bits, "
    "(SELECT COUNT(*) FROM hype h WHERE h.video_id=v.id) AS hype, "
    "(SELECT COUNT(*) FROM cheers c2 WHERE c2.video_id=v.id) AS cheer_count, "
    "(SELECT group_concat(DISTINCT ch.type) FROM cheers ch "
    "WHERE ch.video_id=v.id AND ch.type IS NOT NULL) AS cheer_types, "
    "(SELECT COALESCE(SUM(n),0)*2 FROM heat t WHERE t.video_id=v.id) AS wsec "
    "FROM videos v LEFT JOIN state s ON s.video_id=v.id ")


STOP_WORDS = {"rwd", "full", "video", "with", "from", "that", "this", "para", "como", "pero", "sobre", "para"}
_tok_cache = {}


_best_cache = {"at": 0.0, "scores": {}, "parts": {}}


TOP_SQL = "((' '||v.title_l||' ') LIKE '% top %')"
UNREV_SQL = "rwd(v.path)=0"
HD_SQL = "(v.width>=1080 AND v.height>=1080)"
UHD_SQL = "(v.width>=2160 AND v.height>=2160)"


def resolution_sql(level):
    if level == "4k":
        return UHD_SQL
    if level in ("1", True):
        return HD_SQL
    return ""


def compatible_sql(enabled):
    if enabled not in ("1", True):
        return ""
    extensions = sorted(VIDEO_EXT - ALWAYS_TRANSCODE)
    return "(" + " OR ".join("lower(v.path) LIKE '%" + ext + "'" for ext in extensions) + ")"


def to_recycle_bin(path):
    """Envia el archivo a la papelera de Windows (recuperable); si no es posible, lo borra."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCT(ctypes.Structure):
            _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                        ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                        ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]
        op = SHFILEOPSTRUCT(None, 3, os.path.abspath(path) + "\0\0", None, 0x40 | 0x10 | 0x4 | 0x400, False, None, None)
        res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        if res == 0 and not os.path.exists(path):
            return
    os.remove(path)


SPLIT_CH = "tnsnames"
SPLIT_CACHE_TTL = 300
_split_dir_cache = {}
_split_cache_lock = threading.Lock()


HYPE_RE = re.compile(r"^(TOP )?HYPE ", re.I)


# ----------------------------------------------------------------------------
# Servidor HTTP
# ----------------------------------------------------------------------------
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8", ".svg": "image/svg+xml",
                ".png": "image/png", ".webmanifest": "application/manifest+json; charset=utf-8"}
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)


# La fachada conserva las funciones públicas y comparte el estado de la aplicación.
_app = sys.modules[__name__]
_library_service = LibraryService(_app)
vid_id = _library_service.vid_id
move_target_path = _library_service.move_target_path
clean_title = _library_service.clean_title
_walk = _library_service._walk
resolve_vid = _library_service.resolve_vid
_transfer_moved_video = _library_service._transfer_moved_video
_match_moved = _library_service._match_moved
scan = _library_service.scan
import_legacy = _library_service.import_legacy
probe = _library_service.probe
meta_worker = _library_service.meta_worker
thumb_worker = _library_service.thumb_worker

_duplicate_scan_service = DuplicateScanService(_app)
_duplicate_file_id = _duplicate_scan_service._duplicate_file_id
_duplicate_kind = _duplicate_scan_service._duplicate_kind
duplicate_workers = _duplicate_scan_service.duplicate_workers
set_duplicate_workers = _duplicate_scan_service.set_duplicate_workers
_walk_duplicate_media = _duplicate_scan_service._walk_duplicate_media
_sha256_file = _duplicate_scan_service._sha256_file
_image_dhash = _duplicate_scan_service._image_dhash
_video_frame_hashes = _duplicate_scan_service._video_frame_hashes
_path_is_within = _duplicate_scan_service._path_is_within
scan_duplicate_pass = _duplicate_scan_service.scan_duplicate_pass
_duplicate_folder_scan_worker = _duplicate_scan_service._duplicate_folder_scan_worker
_auto_delete_identical_icons = _duplicate_scan_service._auto_delete_identical_icons
_auto_delete_identical_videos = _duplicate_scan_service._auto_delete_identical_videos
duplicate_worker = _duplicate_scan_service.duplicate_worker

_duplicate_match_service = DuplicateMatchService(_app)
_hamming_components = _duplicate_match_service._hamming_components
_shingle_key = _duplicate_match_service._shingle_key
_video_fragment_groups = _duplicate_match_service._video_fragment_groups
_video_fingerprint = _duplicate_match_service._video_fingerprint
_fragment_worker = _duplicate_match_service._fragment_worker
_fragment_job = _duplicate_match_service._fragment_job
_ensure_video_fragments = _duplicate_match_service._ensure_video_fragments
duplicate_groups = _duplicate_match_service.duplicate_groups
_pair_key = _duplicate_match_service._pair_key
duplicate_groups_view = _duplicate_match_service.duplicate_groups_view
duplicate_dismiss = _duplicate_match_service.duplicate_dismiss
duplicate_keep = _duplicate_match_service.duplicate_keep
duplicate_restore_dismissed = _duplicate_match_service.duplicate_restore_dismissed

_duplicate_review_service = DuplicateReviewService(_app)
_deep_hashes = _duplicate_review_service._deep_hashes
_deep_compare = _duplicate_review_service._deep_compare
_deep_pair = _duplicate_review_service._deep_pair
_save_duplicate_review = _duplicate_review_service._save_duplicate_review
_review_worker = _duplicate_review_service._review_worker
duplicate_review_start = _duplicate_review_service.duplicate_review_start
duplicate_review_stop = _duplicate_review_service.duplicate_review_stop
_pack_id = _duplicate_review_service._pack_id
duplicate_dismissed_packs = _duplicate_review_service.duplicate_dismissed_packs
_set_reprocess = _duplicate_review_service._set_reprocess
_remove_missing_duplicate_files = _duplicate_review_service._remove_missing_duplicate_files
_reprocess_worker = _duplicate_review_service._reprocess_worker
duplicate_reprocess = _duplicate_review_service.duplicate_reprocess
list_duplicate_folders = _duplicate_review_service.list_duplicate_folders
duplicate_rescan_folder = _duplicate_review_service.duplicate_rescan_folder

_duplicate_actions_service = DuplicateActionsService(_app)
list_duplicate_files = _duplicate_actions_service.list_duplicate_files
duplicate_hash = _duplicate_actions_service.duplicate_hash
_find_exact_duplicate_survivor = _duplicate_actions_service._find_exact_duplicate_survivor
_transfer_split_filename_marks = _duplicate_actions_service._transfer_split_filename_marks
_merge_split_path_metadata = _duplicate_actions_service._merge_split_path_metadata
_merge_video_logs = _duplicate_actions_service._merge_video_logs
_merge_video_history = _duplicate_actions_service._merge_video_history
duplicate_delete = _duplicate_actions_service.duplicate_delete
_path_in_roots = _duplicate_actions_service._path_in_roots

_icons_service = IconService(_app)
channel_icos = _icons_service.channel_icos
list_icons = _icons_service.list_icons
icon_path = _icons_service.icon_path
_icon_keep_rank = _icons_service._icon_keep_rank
delete_repeated_icons = _icons_service.delete_repeated_icons
_icon_face_image = _icons_service._icon_face_image
_icon_face_worker = _icons_service._icon_face_worker
_icon_full = _icons_service._icon_full
_icon_rel = _icons_service._icon_rel
_icon_removed = _icons_service._icon_removed
_icon_face_medians = _icons_service._icon_face_medians
_icon_other_faces = _icons_service._icon_other_faces
_icon_bak_excess = _icons_service._icon_bak_excess
_icon_smart_job = _icons_service._icon_smart_job
icon_smart_start = _icons_service.icon_smart_start
delete_icon = _icons_service.delete_icon
pick_channel_ico = _icons_service.pick_channel_ico
make_avatar = _icons_service.make_avatar
make_thumb = _icons_service.make_thumb

_recommendations_service = RecommendationService(_app)
title_tokens = _recommendations_service.title_tokens
_squash = _recommendations_service._squash
build_profile = _recommendations_service.build_profile
rank_rows = _recommendations_service.rank_rows
random_video = _recommendations_service.random_video
_best_parts = _recommendations_service._best_parts
best_scores = _recommendations_service.best_scores

_catalog_service = CatalogService(_app)
_progress_expired = _catalog_service._progress_expired
video_dict = _catalog_service.video_dict
list_videos = _catalog_service.list_videos
channel_best_moments = _catalog_service.channel_best_moments
playlist_video_cards = _catalog_service.playlist_video_cards
ct_sql = _catalog_service.ct_sql
cheer_stats = _catalog_service.cheer_stats
cheer_distribution = _catalog_service.cheer_distribution
cheer_pick = _catalog_service.cheer_pick
get_moments = _catalog_service.get_moments
video_detail = _catalog_service.video_detail
video_channel_associations = _catalog_service.video_channel_associations
save_video_channels = _catalog_service.save_video_channels
_move_video_channels = _catalog_service._move_video_channels
heat_list = _catalog_service.heat_list
cheer_list = _catalog_service.cheer_list
ctype_list = _catalog_service.ctype_list
ccombo_list = _catalog_service.ccombo_list
hype_list = _catalog_service.hype_list
suggest = _catalog_service.suggest
update_state = _catalog_service.update_state

_playlist_service = PlaylistService(_app)
saved_playlists = _playlist_service.saved_playlists
saved_playlist = _playlist_service.saved_playlist
create_saved_playlist = _playlist_service.create_saved_playlist
rename_saved_playlist = _playlist_service.rename_saved_playlist
delete_saved_playlist = _playlist_service.delete_saved_playlist
add_saved_playlist_video = _playlist_service.add_saved_playlist_video
add_saved_playlist_channel = _playlist_service.add_saved_playlist_channel
remove_saved_playlist_video = _playlist_service.remove_saved_playlist_video
move_saved_playlist_video = _playlist_service.move_saved_playlist_video
_move_playlist_video = _playlist_service._move_playlist_video
_remove_playlist_video = _playlist_service._remove_playlist_video
_touch_playlist_videos = _playlist_service._touch_playlist_videos

_stats_service = StatsService(_app)
_root_of = _stats_service._root_of
stats_overview = _stats_service.stats_overview
_channel_stats = _stats_service._channel_stats
channels_info = _stats_service.channels_info

_splits_service = SplitService(_app)
split_dirs = _splits_service.split_dirs
split_dirs_by_root = _splits_service.split_dirs_by_root
split_folders = _splits_service.split_folders
_split_folder_dirs = _splits_service._split_folder_dirs
split_icons = _splits_service.split_icons
toggle_hype_name = _splits_service.toggle_hype_name
_split_forget = _splits_service._split_forget
_split_scan = _splits_service._split_scan
_split_durations = _splits_service._split_durations
split_media = _splits_service.split_media
split_resolve = _splits_service.split_resolve
split_file = _splits_service.split_file
move_dests = _splits_service.move_dests
split_config = _splits_service.split_config
capture_ico = _splits_service.capture_ico

_post_service = PostService(_app)
handle_post = _post_service.handle_post

class Handler(LocalTubeHandler):
    app = _app


def main():
    global ROOTS
    ap = argparse.ArgumentParser(description="LocalTube - YouTube local")
    ap.add_argument("--port", type=int, default=5010)
    ap.add_argument("--lan", action="store_true", help="escuchar en toda la red local (por defecto solo localhost)")
    ap.add_argument("--root", action="append", help="carpeta raiz (repetible); sustituye a las de por defecto")
    ap.add_argument("--fragment-worker", help=argparse.SUPPRESS)
    ap.add_argument("--icon-face-worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.icon_face_worker:
        _icon_face_worker(args.icon_face_worker)
        return
    if args.fragment_worker:
        _fragment_worker(args.fragment_worker)
        return
    if args.root:
        ROOTS = args.root
    init_db()
    print("LocalTube | raices:", ", ".join(ROOTS))
    if not FFMPEG:
        print("AVISO: ffmpeg no encontrado -> sin miniaturas ni conversion de formatos.")
    threading.Thread(target=lambda: (scan(), import_legacy()), daemon=True).start()
    threading.Thread(target=auto_scan_worker, daemon=True).start()
    threading.Thread(target=meta_worker, daemon=True).start()
    threading.Thread(target=thumb_worker, daemon=True).start()
    threading.Thread(target=duplicate_worker, daemon=True).start()
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    class Srv(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            if not isinstance(sys.exc_info()[1], (ConnectionError, OSError)):
                super().handle_error(request, client_address)

    srv = Srv((host, args.port), Handler)
    srv.daemon_threads = True
    # "localhost" resuelve primero a ::1; sin escucha IPv6 cada conexion pierde ~200 ms
    try:
        class Srv6(Srv):
            address_family = socket.AF_INET6
        srv6 = Srv6(("::" if args.lan else "::1", args.port), Handler)
        srv6.daemon_threads = True
        threading.Thread(target=srv6.serve_forever, daemon=True).start()
    except OSError:
        pass
    print("Abre http://localhost:%d  (Ctrl+C para salir)" % args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

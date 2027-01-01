import os
import json
import logging
from datetime import datetime, timezone

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
TELEMETRY_PATH = os.path.join(LOG_DIR, "telemetry.jsonl")


def get_quarkie_logger(name="quarkie", prefix="session"):
    """Creates or returns a file + stream logger writing INFO and DEBUG logs to logs/."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"quarkie_{prefix}_{timestamp}.log")
    debug_log_path = os.path.join(LOG_DIR, f"quarkie_{prefix}_DEBUG_{timestamp}.log")

    logger = logging.getLogger(f"{name}_{timestamp}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.handlers.clear()

    std_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    dbg_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh_info = logging.FileHandler(log_path, encoding="utf-8")
    fh_info.setLevel(logging.INFO)
    fh_info.setFormatter(std_fmt)
    logger.addHandler(fh_info)

    fh_dbg = logging.FileHandler(debug_log_path, encoding="utf-8")
    fh_dbg.setLevel(logging.DEBUG)
    fh_dbg.setFormatter(dbg_fmt)
    logger.addHandler(fh_dbg)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(std_fmt)
    logger.addHandler(ch)

    return logger, log_path, debug_log_path


def log_telemetry_event(category, message, payload=None, level="INFO"):
    """Appends a structured JSONL telemetry record to logs/telemetry.jsonl."""
    record = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level": level,
        "category": category,
        "message": message,
        "payload": payload or {},
    }
    try:
        with open(TELEMETRY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass
    return record


def list_recent_logs(limit=25):
    """Returns metadata for recent log files in LOG_DIR, newest first."""
    if not os.path.isdir(LOG_DIR):
        return []
    entries = []
    for fname in os.listdir(LOG_DIR):
        fpath = os.path.join(LOG_DIR, fname)
        if os.path.isfile(fpath) and (fname.endswith(".log") or fname.endswith(".jsonl")):
            stat = os.stat(fpath)
            entries.append({
                "File": fname,
                "Path": fpath,
                "Size_KB": round(stat.st_size / 1024.0, 2),
                "Modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            })
    entries.sort(key=lambda x: x["Modified"], reverse=True)
    return entries[:limit]


def read_log_tail(path, max_lines=200):
    """Reads the last max_lines from a log file safely."""
    if not path or not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return "".join(lines[-max_lines:])

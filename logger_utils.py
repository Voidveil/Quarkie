import os
import logging
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

def get_quarkie_logger(name="quarkie", prefix="session"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"quarkie_{prefix}_{timestamp}.log")
    debug_log_path = os.path.join(LOG_DIR, f"quarkie_{prefix}_DEBUG_{timestamp}.log")

    logger = logging.getLogger(f"{name}_{timestamp}")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    std_fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    dbg_fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(funcName)s:%(lineno)d | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # Standard Info Log
    fh_info = logging.FileHandler(log_path, encoding="utf-8")
    fh_info.setLevel(logging.INFO)
    fh_info.setFormatter(std_fmt)
    logger.addHandler(fh_info)

    # Verbose Debug Log (HTTP headers, status codes, raw JSON snippets, tracebacks)
    fh_dbg = logging.FileHandler(debug_log_path, encoding="utf-8")
    fh_dbg.setLevel(logging.DEBUG)
    fh_dbg.setFormatter(dbg_fmt)
    logger.addHandler(fh_dbg)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(std_fmt)
    logger.addHandler(ch)

    return logger, log_path, debug_log_path

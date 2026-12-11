"""Plan log: every planning run is appended as one JSON line to a gzip file per local day
(<config>/heat_planner/plans/<entry_id>/plans-YYYY-MM-DD.jsonl.gz); files older than the retention are removed.
Read with e.g. `zcat plans-2026-11-25.jsonl.gz | jq .`

Every write opens the file in append mode, so each line is its own gzip member: `read_recent` finds the last member
from the end of the file and decompresses only that one (the running blocks of the last plan after an HA restart)."""
from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
import math
import os
import zlib

import numpy as np

_LOGGER = logging.getLogger(__name__)

RESTORE_MAX_AGE_MINUTES = 30      # a logged plan is used as the previous plan after a restart only when at most this old
RESTORE_FUTURE_SECONDS = 120      # tolerance for a plan 'created' slightly after now (clock adjustments)
TAIL_BYTES = 256 * 1024           # end of a day file read first (a plan line is ~6 kB compressed); the whole file if needed
MAX_CANDIDATES = 200              # gzip header candidates tried from the end
_GZ_MAGIC = b"\x1f\x8b\x08"


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (dt.datetime, dt.date)):
        return o.isoformat()
    return str(o)


def write(folder: str, now: dt.datetime, record: dict, keep_days: int) -> None:
    """append `record` to today's file and prune old files (blocking: run in the executor)"""
    os.makedirs(folder, exist_ok=True)
    line = json.dumps(record, default=_default, ensure_ascii=False, separators=(",", ":")) + "\n"
    with gzip.open(os.path.join(folder, f"plans-{now.date().isoformat()}.jsonl.gz"), "at", encoding="utf-8") as f:
        f.write(line)
    oldest = (now.date() - dt.timedelta(days=keep_days)).isoformat()
    for name in os.listdir(folder):
        if name.startswith("plans-") and name.endswith(".jsonl.gz") and name[6:16] < oldest:
            try:
                os.remove(os.path.join(folder, name))
            except OSError:
                pass


def _last_member(data: bytes) -> tuple[str, bytes | None]:
    """("ok", decompressed content) of the last gzip member of `data` (the tail of a plan file); ("damaged", None) when
    the end of the file is not one complete, valid member (truncated or corrupt last write; the gzip trailer CRC is
    checked by zlib); ("none", None) when no member start was found in `data`"""
    pos = len(data)
    for _ in range(MAX_CANDIDATES):
        pos = data.rfind(_GZ_MAGIC, 0, pos)
        if pos < 0:
            return "none", None
        d = zlib.decompressobj(wbits=31)
        try:
            out = d.decompress(data[pos:])
        except zlib.error:
            continue            # not a member start (the magic bytes occur inside compressed data)
        if not d.eof:
            continue
        if d.unused_data:
            return "damaged", None   # a complete member followed by bytes that are not one: the last write is damaged
        return "ok", out
    return "none", None


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _blocks_ok(blocks, width: int) -> bool:
    if not isinstance(blocks, list):
        return False
    for b in blocks:
        if not isinstance(b, (list, tuple)) or len(b) < width:
            return False
        if not (_num(b[0]) and _num(b[1])):
            return False
    return True


def _dhw_block(b) -> list:
    """[start, end, kind, confirmed, due since] with the optional fields normalised (wrong types -> defaults)"""
    kind = b[2] if len(b) > 2 and isinstance(b[2], str) else None
    confirmed = b[3] if len(b) > 3 and isinstance(b[3], bool) else False
    since = float(b[4]) if len(b) > 4 and _num(b[4]) else None
    return [float(b[0]), float(b[1]), kind, confirmed, since]


def read_recent(folder: str, now: dt.datetime, max_age_minutes: float = RESTORE_MAX_AGE_MINUTES) -> dict | None:
    """the running-block state of the last logged plan when it was created at most `max_age_minutes` before `now`:
    {"_heat_blocks", "_dhw_blocks", "created", "_restored": True}, else None (no folder / file, empty or damaged file,
    missing or invalid fields, too old). Only the block lists are returned, nothing else of the old plan.
    Today's file is tried first, then yesterday's (a restart shortly after midnight). Blocking: run in the executor;
    never raises."""
    try:
        for day in (now.date(), now.date() - dt.timedelta(days=1)):
            path = os.path.join(folder, f"plans-{day.isoformat()}.jsonl.gz")
            if not os.path.isfile(path):
                continue
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                if size == 0:
                    continue
                f.seek(max(0, size - TAIL_BYTES))
                state, text = _last_member(f.read())
                if state == "none" and size > TAIL_BYTES:      # a very long last line: read the whole file
                    f.seek(0)
                    state, text = _last_member(f.read())
            if state != "ok":
                _LOGGER.warning("plan log %s: last entry unreadable, running blocks not restored", path)
                return None
            lines = [x for x in text.decode("utf-8", errors="strict").splitlines() if x.strip()]
            if not lines:
                _LOGGER.warning("plan log %s: last entry empty, running blocks not restored", path)
                return None
            rec = json.loads(lines[-1])
            return _restorable(rec, now, max_age_minutes, path)
        _LOGGER.debug("no plan log in %s: running blocks not restored", folder)
    except Exception as err:  # noqa: BLE001 - a missing or damaged log only means: behave as before (no previous plan)
        _LOGGER.warning("plan log in %s not readable (%s): running blocks not restored", folder, err)
    return None


def _restorable(rec, now: dt.datetime, max_age_minutes: float, path: str) -> dict | None:
    if not isinstance(rec, dict):
        _LOGGER.warning("plan log %s: last entry is not a plan, running blocks not restored", path)
        return None
    try:
        created = dt.datetime.fromisoformat(str(rec["created"]))
        hb, db = rec["_heat_blocks"], rec["_dhw_blocks"]
    except (KeyError, TypeError, ValueError):
        _LOGGER.warning("plan log %s: last entry misses created/_heat_blocks/_dhw_blocks, running blocks not restored", path)
        return None
    if created.tzinfo is None or not _blocks_ok(hb, 2) or not _blocks_ok(db, 2):
        _LOGGER.warning("plan log %s: last entry has invalid fields, running blocks not restored", path)
        return None
    age = (now - created).total_seconds()
    if not -RESTORE_FUTURE_SECONDS <= age <= max_age_minutes * 60:
        _LOGGER.debug("plan log %s: last plan created %s is %.0f min old, running blocks not restored", path,
                      rec["created"], age / 60)
        return None
    return {"_heat_blocks": [[float(b[0]), float(b[1])] for b in hb], "_dhw_blocks": [_dhw_block(b) for b in db],
            "created": str(rec["created"]), "_restored": True}

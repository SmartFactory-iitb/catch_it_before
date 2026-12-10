#!/usr/bin/env python3
"""
apply_db_patch_gear.py  --  makes the gear dashboard store every gear in the PostgreSQL table gear_detection.
 
Usage (on the server, in the folder with your Triton version of the dashboard):
    python apply_db_patch_gear.py gd4_triton.py
  -> writes gd4_triton_db.py next to it. Your file is NOT changed.
Every edit must match exactly once, otherwise nothing is written.
 
How it works
  * the dashboard page and its live counts work exactly as before (they use the in-memory list)
  * ONE row per gear is written to gear_detection when that gear has left the camera
    (gear absent for GAP_RESET_SEC, a different gear type confirmed, Clear log, or the program stops).
    The row keeps the best confidence seen while the gear was in view.
  * order_id = the NEWEST row of table orders (ORDER BY created_at DESC LIMIT 1), read when the gear
    first appears.  Change ORDER_STATUS_FILTER to only use orders with a given status.
  * column names are matched ignoring upper/lower case and spaces ("Gear Type" = gear_type)
  * if the database is down, rows wait in a queue and are retried every few seconds; the page shows
    a DATABASE PROBLEM message. A row the database refuses is saved to gear_unsaved_rows.csv.
  * "Clear log" only clears the dashboard's in-memory list, never the database
"""
import sys
from pathlib import Path
 
DB_BLOCK = r'''# ====================== DATABASE: one row per gear in table gear_detection ======================
import time
import queue
import atexit
import csv
import psycopg2
from psycopg2 import sql
 
DB_URL = "postgresql://USER:PASSWORD@HOST:5432/DBNAME"   # <-- PUT YOUR DATABASE CREDENTIALS HERE (same as the kitting app)
GEAR_TABLE = "gear_detection"
ORDERS_TABLE = "orders"
ORDER_STATUS_FILTER = None     # None = newest order of any status; e.g. "in_progress" = newest open order only
DB_RETRY_SEC = 5               # wait between retries while the database is unreachable
UNSAVED_CSV = os.path.join(BASE_DIR, "gear_unsaved_rows.csv")
 
# logical name -> column name you gave me (matching ignores case and spaces)
GEAR_COLUMNS = [("timestamp", "Timestamp"), ("gear_type", "Gear Type"), ("status", "Status"),
                ("corrective_action", "Corrective Action"), ("gear_conf", "Gear Confidence"),
                ("defect_conf", "Defect Confidence"), ("order_id", "order_id")]
 
SAVE_QUEUE = queue.Queue()
DB_STATE = {"ok": True, "error": ""}
_ORDER_CACHE = {"id": None, "t": 0.0}
_ACTUAL = {}                   # logical name -> real column name in the table (filled at start-up)
 
 
def _norm(name):
    return str(name).lower().replace(" ", "_")
 
 
def db_connect():
    return psycopg2.connect(DB_URL, connect_timeout=3)
 
 
def set_db_error(e):
    msg = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
    if DB_STATE["ok"] or DB_STATE["error"] != msg:
        print("[DB ERROR]", msg)
    DB_STATE.update(ok=False, error=msg)
 
 
def db_status():
    return {"ok": DB_STATE["ok"], "error": DB_STATE["error"], "pending": SAVE_QUEUE.qsize()}
 
 
def resolve_columns(conn):
    """Find the real column names of gear_detection. Raises RuntimeError if one is missing."""
    with conn.cursor() as cur:
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = %s", (GEAR_TABLE,))
        real = [r[0] for r in cur.fetchall()]
    if not real:
        raise RuntimeError(f"table {GEAR_TABLE} not found (or no permission to see it)")
    by_norm = {_norm(c): c for c in real}
    missing = []
    for logical, wanted in GEAR_COLUMNS:
        if _norm(wanted) in by_norm:
            _ACTUAL[logical] = by_norm[_norm(wanted)]
        else:
            missing.append(wanted)
    if missing:
        raise RuntimeError(f"table {GEAR_TABLE} has no column(s) {missing}. It has: {real}")
 
 
def startup_db_check():
    try:
        conn = db_connect()
    except Exception as e:
        set_db_error(e)
        print("[WARN] Database not reachable now - rows will wait in a queue and be saved when it is.")
        return
    try:
        resolve_columns(conn)
        print(f"[DB] Connected. Rows go to table {GEAR_TABLE}, columns: {list(_ACTUAL.values())}")
    except RuntimeError as e:
        raise SystemExit(f"[ERROR] {e}")
    finally:
        conn.close()
 
 
def current_order_id():
    """order_id of the newest order (cached for 2 s so the database is not asked on every frame)."""
    now = time.time()
    if now - _ORDER_CACHE["t"] < 2.0:
        return _ORDER_CACHE["id"]
    _ORDER_CACHE["t"] = now
    try:
        conn = db_connect()
        try:
            q = sql.SQL("SELECT order_id FROM {} ").format(sql.Identifier(ORDERS_TABLE))
            params = []
            if ORDER_STATUS_FILTER:
                q += sql.SQL("WHERE status = %s ")
                params.append(ORDER_STATUS_FILTER)
            q += sql.SQL("ORDER BY created_at DESC LIMIT 1")
            with conn.cursor() as cur:
                cur.execute(q, params)
                r = cur.fetchone()
        finally:
            conn.close()
        _ORDER_CACHE["id"] = r[0] if r else None
    except Exception as e:
        set_db_error(e)
    return _ORDER_CACHE["id"]
 
 
def queue_save(st):
    """Hand a finished gear (its TRACK entry) to the database writer. Safe to call twice."""
    if st.get("saved"):
        return
    st["saved"] = True
    r = st["row"]
    SAVE_QUEUE.put({"timestamp": st["started"], "gear_type": r["Gear Type"], "status": r["Status"],
                    "corrective_action": r["Corrective Action"], "gear_conf": r["Gear Confidence"],
                    "defect_conf": r["Defect Confidence"], "order_id": r.get("order_id")})
 
 
def _insert(conn, item):
    names = [_ACTUAL[k] for k, _ in GEAR_COLUMNS]
    q = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
        sql.Identifier(GEAR_TABLE),
        sql.SQL(", ").join(sql.Identifier(n) for n in names),
        sql.SQL(", ").join([sql.Placeholder()] * len(names)))
    with conn.cursor() as cur:
        cur.execute(q, [item[k] for k, _ in GEAR_COLUMNS])
    conn.commit()
 
 
def _save_to_csv(item, why):
    new = not os.path.isfile(UNSAVED_CSV)
    with open(UNSAVED_CSV, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow([n for _, n in GEAR_COLUMNS] + ["why not saved"])
        w.writerow([item[k] for k, _ in GEAR_COLUMNS] + [why])
    print(f"[DB] Row could not be saved ({why}); written to {UNSAVED_CSV}")
 
 
def _writer_loop():
    conn = None
    while True:
        item = SAVE_QUEUE.get()
        try:
            while True:
                try:
                    if conn is None or conn.closed:
                        conn = db_connect()
                        resolve_columns(conn)
                    _insert(conn, item)
                    DB_STATE.update(ok=True, error="")
                    break
                except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:   # database unreachable: retry
                    set_db_error(e)
                    try:
                        if conn is not None:
                            conn.close()
                    except Exception:
                        pass
                    conn = None
                    time.sleep(DB_RETRY_SEC)
                except Exception as e:                      # the database refused this row: keep it in a CSV
                    set_db_error(e)
                    try:
                        conn.rollback()
                    except Exception:
                        conn = None
                    _save_to_csv(item, str(e).strip().splitlines()[0] if str(e).strip() else repr(e))
                    break
        finally:
            SAVE_QUEUE.task_done()
 
 
def _idle_flusher():
    """A gear that left the camera and never came back is saved after GAP_RESET_SEC."""
    while True:
        time.sleep(1.0)
        now = dt.datetime.now()
        with log_lock:
            for client in list(TRACK):
                st = TRACK[client]
                if (now - st["last_seen"]).total_seconds() > GAP_RESET_SEC:
                    queue_save(st)
                    del TRACK[client]
 
 
def flush_all():
    """On program exit: save the gear that is still in view and wait a few seconds for the queue."""
    try:
        with log_lock:
            for st in TRACK.values():
                queue_save(st)
    except Exception:
        pass
    end = time.time() + 8
    while SAVE_QUEUE.unfinished_tasks and time.time() < end:
        time.sleep(0.2)
 
 
def start_db_threads():
    threading.Thread(target=_writer_loop, daemon=True).start()
    threading.Thread(target=_idle_flusher, daemon=True).start()
    atexit.register(flush_all)
 
 
startup_db_check()
# ================================================================================================
 
'''
 
EDITS = [
("A", 'Install:  pip install flask "tritonclient[http]" opencv-python pandas openpyxl cryptography\n',
      'Install:  pip install flask "tritonclient[http]" opencv-python pandas openpyxl cryptography psycopg2-binary\n'),
 
("B", 'app = Flask(__name__)\n', DB_BLOCK + 'app = Flask(__name__)\n'),
 
("C", 'def run_model(model, img, conf):\n',
      'start_db_threads()\n\n\ndef run_model(model, img, conf):\n'),
 
("D", '        with log_lock:\n            st = TRACK.get(client)\n',
      '        order_id = current_order_id()      # newest order, looked up once when the gear appears\n'
      '        with log_lock:\n            st = TRACK.get(client)\n'),
 
("E", '            if st is not None and (now - st["last_seen"]).total_seconds() > GAP_RESET_SEC:\n'
      '                st = None\n',
      '            if st is not None and (now - st["last_seen"]).total_seconds() > GAP_RESET_SEC:\n'
      '                queue_save(st)\n'
      '                st = None\n'),
 
("F", '                if st["pending"] >= CHANGE_CONFIRM_FRAMES:\n                    st = None\n',
      '                if st["pending"] >= CHANGE_CONFIRM_FRAMES:\n                    queue_save(st)\n                    st = None\n'),
 
("G", '                    "Device": client,\n                }\n',
      '                    "Device": client,\n                    "order_id": order_id,\n                }\n'),
 
("H", '                TRACK[client] = {"row": row, "last_seen": now, "pending": 0, "action": new_action}\n',
      '                TRACK[client] = {"row": row, "last_seen": now, "pending": 0, "action": new_action,\n'
      '                                 "started": now, "saved": False}\n'),
 
("I", '"healthy_action": HEALTHY_ACTION})\n',
      '"healthy_action": HEALTHY_ACTION,\n                    "db": db_status()})\n'),
 
("J", '        LOG.clear()\n        TRACK.clear()\n',
      '        for _st in TRACK.values():      # gears still in view are saved to the database first\n'
      '            queue_save(_st)\n'
      '        LOG.clear()\n        TRACK.clear()\n'),
 
("K", "      else { $('msg').textContent=''; render(d); }\n",
      "      else { render(d); $('msg').textContent=(d.db&&!d.db.ok)?('DATABASE PROBLEM - '+d.db.pending+' row(s) waiting to be saved: '+d.db.error):''; }\n"),
]
 
 
def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python apply_db_patch_gear.py gd4_triton.py [output.py]")
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_db.py")
    text = src.read_text(encoding="utf-8")
    crlf = "\r\n" in text
    text = text.replace("\r\n", "\n")
    for key, old, new in EDITS:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"Edit {key} failed: expected this text exactly once, found {n} times:\n{old}\n"
                             f"Your file differs from the version I patched. Nothing was written.")
        text = text.replace(old, new)
    if crlf:
        text = text.replace("\n", "\r\n")
    out.write_text(text, encoding="utf-8", newline="")
    print(f"OK: wrote {out} ({len(EDITS)} edits). Original {src.name} was not changed.")
 
 
if __name__ == "__main__":
    main()
 
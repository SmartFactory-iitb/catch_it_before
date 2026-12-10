#!/usr/bin/env python3
"""
apply_triton_patch_gear.py  --  makes the gear dashboard (gear_dashboard.py) run its YOLO model on Triton.

Usage (on the PC that runs the dashboard, in the folder with gear_dashboard.py and triton_yolo.py):
    python apply_triton_patch_gear.py gear_dashboard.py
  -> writes gear_dashboard_triton.py next to it. Your original file is NOT changed.
Every edit must match your file exactly once, otherwise nothing is written.

The phone camera part is NOT changed: the page already opens the phone's camera in the browser
(getUserMedia), sends JPEG frames to this Flask server, and this server now forwards each frame to
Triton instead of running best.pt locally.

Edits
  A. install line in the header: tritonclient instead of ultralytics
  B. `from ultralytics import YOLO` -> `from triton_yolo import TritonYOLO, ServerOffline`
  C. new settings TRITON_URL / TRITON_MODEL / TRITON_NAMES_FILE
  D. the "Gear model exists" print (best.pt is no longer used)
  E. gear_model = TritonYOLO(...)
  F. predict() passes iou=0.7 (the Ultralytics default your script used before)
  G. normalised boxes are computed from the pixel boxes (the page expects 0..1 values)
  H. if Triton is unreachable /detect answers 503 instead of crashing
  I. the page shows "INFERENCE SERVER OFFLINE" when it gets that 503
"""
import sys
from pathlib import Path

EDITS = [
("A", 'Install:  pip install flask ultralytics opencv-python pandas openpyxl cryptography\n',
      'Install:  pip install flask "tritonclient[http]" opencv-python pandas openpyxl cryptography\n'),

("B", 'from ultralytics import YOLO\n',
      'from triton_yolo import TritonYOLO, ServerOffline\n'),

("C", 'PORT = 5000\n',
      '''# ---- Triton inference server: the gear model runs on the server's GPU ----------------------
TRITON_URL = "192.168.0.109:8000"       # host:port of the Triton HTTP service
TRITON_MODEL = "gear_detector"          # model name in Triton (check: ls ~/triton/model_repository)
TRITON_TIMEOUT = 3.0                    # seconds to wait for the server
TRITON_NAMES_FILE = os.path.join(BASE_DIR, f"{TRITON_MODEL}_classes.txt")   # copied from the server
# ----------------------------------------------------------------------------------------------
PORT = 5000
'''),

("D", 'print("Gear model exists:", os.path.exists(GEAR_MODEL_PATH))\n',
      'print("(Inference runs on the Triton server; the local best.pt is not used.)")\n'),

("E", 'gear_model = YOLO(GEAR_MODEL_PATH)\n',
      '''if not os.path.isfile(TRITON_NAMES_FILE):
    raise SystemExit(f"[ERROR] Class names file not found: {TRITON_NAMES_FILE}\\n"
                     f"        Copy {TRITON_MODEL}_classes.txt from the server's ~/triton folder.")
try:
    gear_model = TritonYOLO(TRITON_MODEL, TRITON_NAMES_FILE, TRITON_URL, timeout=TRITON_TIMEOUT)
except Exception as e:
    raise SystemExit(f"[ERROR] Cannot use Triton model '{TRITON_MODEL}' at {TRITON_URL}:\\n        {e}")
'''),

("F", '        res = model.predict(img, conf=conf, imgsz=IMG_SIZE, verbose=False)[0]\n',
      '        res = model.predict(img, conf=conf, iou=0.7, imgsz=IMG_SIZE, verbose=False)[0]\n'),

("G", '    xyxyn = res.boxes.xyxyn.cpu().numpy()\n',
      '    ih, iw = img.shape[:2]\n'
      '    xyxyn = res.boxes.xyxy.cpu().numpy() / np.array([iw, ih, iw, ih], dtype=np.float32)   # 0..1\n'),

("H", '    gears = run_model(gear_model, img, gear_conf)\n',
      '    try:\n'
      '        gears = run_model(gear_model, img, gear_conf)\n'
      '    except ServerOffline as e:\n'
      '        print("[ERROR] Triton server offline:", e)\n'
      '        return jsonify({"error": "inference server offline"}), 503\n'),

("I", '      render(await res.json());\n',
      "      const d=await res.json();\n"
      "      if(res.status===503){ $('msg').textContent='INFERENCE SERVER OFFLINE - not detecting'; setBanner('SERVER OFFLINE','bad'); }\n"
      "      else { $('msg').textContent=''; render(d); }\n"),
]


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python apply_triton_patch_gear.py gear_dashboard.py [output.py]")
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_triton.py")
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

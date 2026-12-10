"""
Gear Type + Defect Detection Dashboard
--------------------------------------
Run:      python gear_dashboard.py
Install:  pip install flask "tritonclient[http]" opencv-python pandas openpyxl cryptography

Open on this PC :  https://localhost:5000
Open on phone   :  https://<your-PC-LAN-IP>:5000   (same Wi-Fi; accept the certificate warning once)

Why HTTPS?  Phone browsers only allow camera access on secure (https) pages,
so the server starts with a self-signed certificate.
"""
import os
import socket
import random
import threading
import datetime as dt
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_file, Response
from triton_yolo import TritonYOLO, ServerOffline

# ====================== CONFIG: EDIT THESE ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GEAR_MODEL_PATH = os.path.join(
    BASE_DIR,
    "gear detection run", "runs", "detect", "runs",
    "gear", "yolo11", "weights", "best.pt"
)

# Defect/YOLO26 mode disabled.
# DEFECT_MODEL_PATH = os.path.join(
#     BASE_DIR,
#     "defect_yolo26s", "runs", "detect", "runs",
#     "gear", "yolo26", "weights", "best.pt"
# )
print("Running file:", os.path.abspath(__file__))
print("Gear model:", GEAR_MODEL_PATH)
print("(Inference runs on the Triton server; the local best.pt is not used.)")

# print("Defect model:", DEFECT_MODEL_PATH)
# print("Defect model exists:", os.path.exists(DEFECT_MODEL_PATH))
# ---- Triton inference server: the gear model runs on the server's GPU ----------------------
TRITON_URL = "192.168.0.109:8000"       # host:port of the Triton HTTP service
TRITON_MODEL = "gear_detector"          # model name in Triton (check: ls ~/triton/model_repository)
TRITON_TIMEOUT = 3.0                    # seconds to wait for the server
TRITON_NAMES_FILE = os.path.join(BASE_DIR, f"{TRITON_MODEL}_classes.txt")   # copied from the server
# ----------------------------------------------------------------------------------------------
PORT = 5000
GAP_RESET_SEC = 5                    # gear must be absent this long before the next appearance counts as a NEW gear
CHANGE_CONFIRM_FRAMES = 5              # frames a different gear type must persist to count as a new gear
IMG_SIZE = 640                         # inference size

# Corrective actions: when a defect is detected, ONE of these is picked at random
# (once per faulty gear) and shown next to the status.
CORRECTIVE_ACTIONS = [
    "Rework the cracked gear with epoxy resin to fill the fractures and reinforce the weak structural bonds.",
    "Replace the failed part by printing a new gear using optimized slicing settings.",
    "Scrap the cracked gear immediately because printed PLA cannot be repaired or structurally glued.",
]
# Corrective action shown when a HEALTHY gear is detected.
HEALTHY_ACTION = "Approve the gear and maintain the printer to keep the process running smoothly."
# ================================================================

app = Flask(__name__)

print("Loading models ...")
if not os.path.isfile(TRITON_NAMES_FILE):
    raise SystemExit(f"[ERROR] Class names file not found: {TRITON_NAMES_FILE}\n"
                     f"        Copy {TRITON_MODEL}_classes.txt from the server's ~/triton folder.")
try:
    gear_model = TritonYOLO(TRITON_MODEL, TRITON_NAMES_FILE, TRITON_URL, timeout=TRITON_TIMEOUT)
except Exception as e:
    raise SystemExit(f"[ERROR] Cannot use Triton model '{TRITON_MODEL}' at {TRITON_URL}:\n        {e}")
# defect_model = YOLO(DEFECT_MODEL_PATH)
infer_lock = threading.Lock()
log_lock = threading.Lock()
LOG = []            # list of dicts (the Excel data)
TRACK = {}          # per-device state of the gear currently in front of the camera


def run_model(model, img, conf):
    """Return list of dicts with normalized box coords."""
    with infer_lock:
        res = model.predict(img, conf=conf, iou=0.7, imgsz=IMG_SIZE, verbose=False)[0]
    out = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    ih, iw = img.shape[:2]
    xyxyn = res.boxes.xyxy.cpu().numpy() / np.array([iw, ih, iw, ih], dtype=np.float32)   # 0..1
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    for b, c, k in zip(xyxyn, confs, clss):
        out.append({
            "label": str(model.names[int(k)]),
            "conf": round(float(c), 3),
            "box": [float(x) for x in b],
        })
    return out


def make_stats():
    with log_lock:
        total = len(LOG)
        healthy = sum(1 for r in LOG if r["Status"] == "Healthy")
        faulty = total - healthy
        by_gear = {}
        for r in LOG:
            g = by_gear.setdefault(r["Gear Type"], {"healthy": 0, "faulty": 0})
            g["healthy" if r["Status"] == "Healthy" else "faulty"] += 1
        recent = LOG[-8:][::-1]
    return {"total": total, "healthy": healthy, "faulty": faulty,
            "by_gear": by_gear, "recent": recent}


@app.route("/detect", methods=["POST"])
def detect():
    gear_conf = float(request.args.get("gear_conf", 0.5))
    # defect_conf = float(request.args.get("defect_conf", 0.5))
    client = request.args.get("client", "dev")

    img = cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "bad image"}), 400

    try:
        gears = run_model(gear_model, img, gear_conf)
    except ServerOffline as e:
        print("[ERROR] Triton server offline:", e)
        return jsonify({"error": "inference server offline"}), 503
    defects = []
    # Defect/YOLO26 inference disabled:
    # defects = run_model(defect_model, img, defect_conf)

    status = "NONE"
    gear_name = None
    if gears:
        gear_name = max(gears, key=lambda g: g["conf"])["label"]
    if gears:
        status = "HEALTHY"

    action = None       # index of the randomly chosen corrective action (None if no defect)

    # ---- real-time logging: ONE row per gear appearance (not per frame) ----
    if status != "NONE":
        now = dt.datetime.now()
        g_conf = max((g["conf"] for g in gears), default=None)
        d_conf = max((d["conf"] for d in defects), default=None)
        with log_lock:
            st = TRACK.get(client)

            # gear was away long enough -> next detection is a new gear
            if st is not None and (now - st["last_seen"]).total_seconds() > GAP_RESET_SEC:
                st = None

            # a different gear type replaced the current one (needs a few frames to confirm)
            changed = False
            if (st is not None and gear_name != "Unknown"
                    and st["row"]["Gear Type"] not in ("Unknown", gear_name)):
                st["pending"] += 1
                changed = True
                if st["pending"] >= CHANGE_CONFIRM_FRAMES:
                    st = None
                    changed = False
            elif st is not None:
                st["pending"] = 0

            if st is None:
                # new gear appeared -> record it once
                # new_action = random.randrange(len(CORRECTIVE_ACTIONS)) if status == "FAULTY" else None
                new_action = None
                row = {
                    "Timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "Gear Type": gear_name,
                    "Status": "Faulty" if status == "FAULTY" else "Healthy",
                    "Corrective Action": CORRECTIVE_ACTIONS[new_action] if new_action is not None else HEALTHY_ACTION,
                    "Gear Confidence": g_conf,
                    "Defect Confidence": d_conf,
                    "Device": client,
                }
                LOG.append(row)
                TRACK[client] = {"row": row, "last_seen": now, "pending": 0, "action": new_action}
            else:
                # same gear still in view -> no new row, only refresh the existing one
                st["last_seen"] = now
                if not changed:
                    row = st["row"]
                    # Defect/YOLO26 status updates disabled:
                    # if status == "FAULTY":
                    #     row["Status"] = "Faulty"
                    #     if st.get("action") is None:
                    #         st["action"] = random.randrange(len(CORRECTIVE_ACTIONS))
                    #         row["Corrective Action"] = CORRECTIVE_ACTIONS[st["action"]]
                    if row["Gear Type"] == "Unknown" and gear_name != "Unknown":
                        row["Gear Type"] = gear_name
                    if g_conf is not None and (row["Gear Confidence"] is None or g_conf > row["Gear Confidence"]):
                        row["Gear Confidence"] = g_conf
                    if d_conf is not None and (row["Defect Confidence"] is None or d_conf > row["Defect Confidence"]):
                        row["Defect Confidence"] = d_conf

            # Defect/YOLO26 action disabled:
            # if status == "FAULTY":
            #     action = TRACK[client].get("action")

    return jsonify({"gears": gears, "defects": defects, "status": status,
                    "gear_name": gear_name, "stats": make_stats(),
                    "action": action, "actions": CORRECTIVE_ACTIONS,
                    "healthy_action": HEALTHY_ACTION})


@app.route("/stats")
def stats():
    return jsonify(make_stats())


@app.route("/clear", methods=["POST"])
def clear():
    with log_lock:
        LOG.clear()
        TRACK.clear()
    return jsonify({"ok": True})


@app.route("/download")
def download():
    try:
        with log_lock:
            rows = [dict(r) for r in LOG]
        cols = ["Timestamp", "Gear Type", "Status", "Corrective Action",
                "Gear Confidence", "Defect Confidence"]
        df = pd.DataFrame(rows, columns=cols)
        buf = BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            df.to_excel(xw, sheet_name="Log", index=False)
            ws = xw.sheets["Log"]
            for col, width in zip("ABCDEF", (20, 14, 10, 90, 16, 18)):
                ws.column_dimensions[col].width = width
            if df.empty:
                summary = pd.DataFrame({"Gear Type": [], "Faulty": [], "Healthy": []})
            else:
                summary = df.groupby(["Gear Type", "Status"]).size().unstack(fill_value=0)
            summary.to_excel(xw, sheet_name="Summary")
        buf.seek(0)
        name = f"gear_log_{dt.datetime.now():%Y%m%d_%H%M%S}.xlsx"
        resp = send_file(buf, as_attachment=True, download_name=name,
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        resp.headers["Cache-Control"] = "no-store"
        return resp
    except Exception as e:
        print("Download error:", repr(e))
        return Response(f"Could not build Excel file: {e}", status=500, mimetype="text/plain")


@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SML Gear Inspection Dashboard</title>
<style>
 :root{--bg:#0f172a;--card:#1e293b;--tx:#e2e8f0;--mut:#94a3b8;--ok:#16a34a;--bad:#dc2626;--acc:#38bdf8}
 *{box-sizing:border-box} body{margin:0;font-family:system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--tx)}
 header{padding:12px 16px;font-size:20px;font-weight:700;background:#0b1220}
 .wrap{display:grid;gap:12px;padding:12px;grid-template-columns:1fr;max-width:1300px;margin:auto}
 @media(min-width:900px){.wrap{grid-template-columns:1.5fr 1fr}}
 .card{background:var(--card);border-radius:12px;padding:12px}
 .video-box{position:relative;width:100%;background:#000;border-radius:8px;overflow:hidden}
 video{width:100%;display:block} canvas#ov{position:absolute;left:0;top:0;width:100%;height:100%}
 #banner{margin-top:10px;padding:14px;border-radius:10px;text-align:center;font-size:22px;font-weight:800;background:#334155}
 #banner.ok{background:var(--ok)} #banner.bad{background:var(--bad);animation:blink .6s infinite alternate}
 @keyframes blink{to{opacity:.55}}
 label{display:block;margin:8px 0 4px;color:var(--mut);font-size:14px}
 select,button{width:100%;padding:10px;border-radius:8px;border:0;font-size:15px}
 select{background:#0f172a;color:var(--tx)}
 button{background:var(--acc);color:#001018;font-weight:700;cursor:pointer;margin-top:8px}
 button.red{background:#f87171} button.gray{background:#475569;color:#fff} button.on{background:#facc15;color:#1a1300}
 input[type=range]{width:100%}
 .row{display:flex;gap:8px} .row>*{flex:1}
 .stat{text-align:center;padding:8px;border-radius:8px;background:#0f172a}
 .stat b{display:block;font-size:26px}
 table{width:100%;border-collapse:collapse;font-size:13px} th,td{padding:5px;text-align:left;border-bottom:1px solid #334155}
 .h{color:#4ade80}.f{color:#f87171}
 #msg{color:#fbbf24;font-size:14px;margin-top:6px}
</style></head><body>
<header>&#9881; SML Gear Inspection Dashboard</header>
<div class="wrap">
 <div>
  <div class="card">
   <div class="video-box"><video id="video" autoplay playsinline muted></video><canvas id="ov"></canvas></div>
   <div id="banner">Camera not started</div>
   <div id="msg"></div>
  </div>
  <div class="card" style="margin-top:12px">
   <b>Recent log</b>
   <table><thead><tr><th>Time</th><th>Gear</th><th>Status</th><th>Corrective action</th></tr></thead><tbody id="recent"></tbody></table>
  </div>
 </div>
 <div>
  <div class="card">
   <label>Camera</label><select id="cams"></select>
   <div class="row"><button id="startBtn">&#9654; Start</button><button id="stopBtn" class="gray">&#9632; Stop</button></div>
   <button id="torchBtn" class="gray">&#128294; Flashlight: OFF</button>
   <label>Gear model confidence: <b id="gv">0.50</b></label>
   <input type="range" id="gc" min="0.05" max="0.95" step="0.05" value="0.5">
   <!-- Defect/YOLO26 confidence control disabled -->
   <!-- <label>Defect model confidence: <b id="dv">0.50</b></label>
   <input type="range" id="dc" min="0.05" max="0.95" step="0.05" value="0.5"> -->
   <!-- Defect alarm controls disabled:
   <label><input type="checkbox" id="alarmOn" checked> Voice / beep alarm on defect</label>
   <button id="testBtn" class="gray">Test alarm</button> -->
  </div>
  <div class="card" style="margin-top:12px">
   <div class="row">
    <div class="stat">Total<b id="sT">0</b></div>
    <div class="stat">Healthy<b id="sH" class="h">0</b></div>
    <div class="stat">Faulty<b id="sF" class="f">0</b></div>
   </div>
   <table style="margin-top:8px"><thead><tr><th>Gear</th><th>Healthy</th><th>Faulty</th></tr></thead><tbody id="byGear"></tbody></table>
   <button id="dlBtn">&#11015; Download Excel</button>
   <button class="red" id="clearBtn">Clear log</button>
  </div>
 </div>
</div>
<canvas id="grab" style="display:none"></canvas>

<script>
const $=id=>document.getElementById(id);
const video=$('video'), ov=$('ov'), grab=$('grab');
const clientId=Math.random().toString(36).slice(2,8);
let stream=null, running=false, torchOn=false, lastAlarm=0;

$('gc').oninput=e=>$('gv').textContent=(+e.target.value).toFixed(2);
// $('dc').oninput=e=>$('dv').textContent=(+e.target.value).toFixed(2);

// ---------- camera permission + device list ----------
async function init(){
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
    $('msg').textContent='Camera needs a secure (https) page. Open the https:// link of this server.'; return;
  }
  try{
    const s=await navigator.mediaDevices.getUserMedia({video:true});  // asks permission
    s.getTracks().forEach(t=>t.stop());
    const devs=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
    const sel=$('cams'); sel.innerHTML='';
    devs.forEach((d,i)=>{const o=document.createElement('option');o.value=d.deviceId;o.textContent=d.label||('Camera '+(i+1));sel.appendChild(o);});
    const back=devs.find(d=>/back|rear|environment/i.test(d.label)); if(back) sel.value=back.deviceId;
    $('banner').textContent='Select camera and press Start';
  }catch(e){ $('msg').textContent='Camera permission denied or unavailable: '+e.message; }
}

async function startCam(){
  stopCam();
  try{
    stream=await navigator.mediaDevices.getUserMedia({video:{deviceId:{exact:$('cams').value},width:{ideal:1280},height:{ideal:720}}});
    video.srcObject=stream; await video.play();
    torchOn=false; updateTorch();
    running=true; $('msg').textContent=''; loop();
  }catch(e){ $('msg').textContent='Could not open camera: '+e.message; }
}
function stopCam(){
  running=false; if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}
  video.srcObject=null; torchOn=false; updateTorch(); ov.getContext('2d').clearRect(0,0,ov.width,ov.height);
  setBanner('Camera stopped','');
}
// ---------- flashlight ON / OFF toggle ----------
function updateTorch(){
  const b=$('torchBtn');
  b.innerHTML='&#128294; Flashlight: '+(torchOn?'ON':'OFF');
  b.className=torchOn?'on':'gray';
}
$('torchBtn').onclick=async()=>{
  if(!stream){ $('msg').textContent='Start the camera first, then use the flashlight.'; return; }
  const next=!torchOn;
  try{
    await stream.getVideoTracks()[0].applyConstraints({advanced:[{torch:next}]});
    torchOn=next; updateTorch(); $('msg').textContent='';
  }catch(e){ $('msg').textContent='Flashlight not supported on this camera (select the back camera on your phone).'; }
};

// ---------- detection loop ----------
async function loop(){
  if(!running) return;
  const t0=performance.now();
  if(video.videoWidth){
    const w=Math.min(640,video.videoWidth), h=Math.round(w*video.videoHeight/video.videoWidth);
    grab.width=w; grab.height=h; grab.getContext('2d').drawImage(video,0,0,w,h);
    const blob=await new Promise(r=>grab.toBlob(r,'image/jpeg',0.7));
    try{
      const url=`/detect?gear_conf=${$('gc').value}&client=${clientId}`;
      const res=await fetch(url,{method:'POST',body:blob});
      const d=await res.json();
      if(res.status===503){ $('msg').textContent='INFERENCE SERVER OFFLINE - not detecting'; setBanner('SERVER OFFLINE','bad'); }
      else { $('msg').textContent=''; render(d); }
    }catch(e){ $('msg').textContent='Server connection problem...'; }
  }
  setTimeout(loop,Math.max(0,80-(performance.now()-t0)));
}

// sub = optional second line (corrective action) shown inside the banner, next to the status
function setBanner(t,c,sub){
  const b=$('banner'); b.textContent=t; b.className=c;
  if(sub){ const s=document.createElement('div'); s.style.cssText='font-size:15px;font-weight:600;margin-top:6px'; s.textContent='Corrective action: '+sub; b.appendChild(s); }
}

function render(d){
  if(d.error) return;
  ov.width=video.clientWidth; ov.height=video.clientHeight;
  const c=ov.getContext('2d'); c.clearRect(0,0,ov.width,ov.height); c.lineWidth=3; c.font='bold 14px sans-serif';
  const draw=(list,color)=>list.forEach(o=>{
    const [x1,y1,x2,y2]=o.box, X=x1*ov.width, Y=y1*ov.height, W=(x2-x1)*ov.width, H=(y2-y1)*ov.height;
    c.strokeStyle=color; c.strokeRect(X,Y,W,H);
    const t=`${o.label} ${(o.conf*100).toFixed(0)}%`, tw=c.measureText(t).width+8;
    c.fillStyle=color; c.fillRect(X,Math.max(0,Y-20),tw,20); c.fillStyle='#000'; c.fillText(t,X+4,Math.max(14,Y-5));
  });
  draw(d.gears,'#22c55e');
  // draw(d.defects,'#ef4444'); // Defect/YOLO26 overlay disabled

  // Defect/YOLO26 status and alarm disabled:
  // if(d.status==='FAULTY'){ setBanner(`FAULTY GEAR - ${d.gear_name} - DEFECT DETECTED`,'bad',(d.action!=null&&d.actions)?d.actions[d.action]:''); alarm(); }
  if(d.status==='HEALTHY') setBanner(`HEALTHY - ${d.gear_name}`,'ok',d.healthy_action);
  else setBanner('No gear detected','');

  const s=d.stats; $('sT').textContent=s.total; $('sH').textContent=s.healthy; $('sF').textContent=s.faulty;
  $('byGear').innerHTML=Object.entries(s.by_gear).map(([g,v])=>`<tr><td>${g}</td><td class="h">${v.healthy}</td><td class="f">${v.faulty}</td></tr>`).join('');
  $('recent').innerHTML=s.recent.map(r=>`<tr><td>${r.Timestamp.slice(11)}</td><td>${r['Gear Type']}</td><td class="${r.Status==='Healthy'?'h':'f'}">${r.Status}</td><td>${r['Corrective Action']==='None'?'-':r['Corrective Action']}</td></tr>`).join('');
}

// ---------- defect alarm disabled ----------
// function beep(){
//   try{const a=new (window.AudioContext||window.webkitAudioContext)();const o=a.createOscillator(),g=a.createGain();
//   o.type='square';o.frequency.value=880;g.gain.value=0.15;o.connect(g);g.connect(a.destination);o.start();o.stop(a.currentTime+0.3);}catch(e){}
// }
// function alarm(force){
//   if(!force && !$('alarmOn').checked) return;
//   const now=Date.now(); if(!force && now-lastAlarm<3000) return; lastAlarm=now;
//   beep();
//   if('speechSynthesis' in window){ speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance('Defect detected')); }
// }
// $('testBtn').onclick=()=>alarm(true);

// ---------- Excel download (fetched as a blob so it is not blocked on the self-signed https page) ----------
$('dlBtn').onclick=async()=>{
  try{
    const r=await fetch('/download');
    if(!r.ok) throw new Error(await r.text());
    const blob=await r.blob();
    const u=URL.createObjectURL(blob);
    const a=document.createElement('a'); a.href=u; a.download='gear_log_'+Date.now()+'.xlsx';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(u),10000);
    $('msg').textContent='';
  }catch(e){ $('msg').textContent='Download failed: '+e.message; }
};

$('startBtn').onclick=startCam; $('stopBtn').onclick=stopCam;
$('clearBtn').onclick=async()=>{ if(confirm('Clear all logged data?')){await fetch('/clear',{method:'POST'});
  render({gears:[],defects:[],status:'NONE',stats:{total:0,healthy:0,faulty:0,by_gear:{},recent:[]}});} };
init();
</script></body></html>
"""


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    ip = lan_ip()
    print("\n=====================================================")
    print(f" This PC : https://localhost:{PORT}")
    print(f" Phone / other device (any Wi-Fi or mobile data): https://{ip}:{PORT}")
    print(" (Browser will warn about the certificate - choose Advanced > Proceed)")
    print("=====================================================\n")
    app.run(host="0.0.0.0", port=PORT, ssl_context="adhoc", threaded=True)
# Gear Inspection Dashboard (YOLO11 + Flask)

## Files you must provide
Place these three files in the same folder:
- `app.py` (provided)
- `gear_best.pt` — your trained YOLO gear-type model
- `defect_best.pt` — your trained YOLO surface-defect model

If your weight files have other names/locations, set `GEAR_MODEL` and `DEFECT_MODEL` environment variables instead.

## Install and run in VS Code (Windows PowerShell)
Open a terminal in this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` on the laptop.

## Use on a phone
1. For same-Wi-Fi testing, find the laptop IPv4 address with `ipconfig`.
2. Open `http://LAPTOP_IP:5000` on the phone while both devices are on the same Wi-Fi.
3. Browser camera APIs generally require HTTPS except for localhost. Therefore, use an HTTPS tunnel (for example, a properly configured tunnel service) or deploy to a server with HTTPS for camera permission to work on the phone.
4. Allow camera access, then choose the camera from the list and start inspection.
5. To share outside your Wi-Fi, deploy this app to a server with HTTPS or use a secure HTTPS tunnel. Keep the server running while people use it.

## Notes
- The gear model should detect the five gear classes (Gear [1] through Gear [5]).
- The defect model should return bounding boxes for surface defects. Any defect box overlapping a gear box marks that gear faulty.
- The same confidence threshold is applied to both models.
- Event counting uses bounding-box IoU matching and expires tracks after two seconds without a match. This is a prototype heuristic; conveyor/production counting is more reliable with a tracker and calibrated entry/exit line.
- Inspection records are held in memory and are cleared when the Python server restarts. Download Excel periodically if records must be retained. For persistent production records, use SQLite or another database.
- Run only on a trusted network unless you add authentication and HTTPS. Flask's built-in server is for development/testing, not a hardened public deployment.
- Inference speed depends on your CPU/GPU and image resolution. If the server is CPU-only, reduce `YOLO_IMGSZ` or lower the camera request rate if needed.

# Smart Traffic Counting

YOLOv8 + ByteTrack. One fixed camera at an intersection / road:
detect vehicles, keep their IDs, count each one the moment it is
first detected, and show a live dashboard with counts per type.
No counting line by default.

Computer Vision course project — discussion 12–14 December 2026.
Uses YOLO (course requirement). No training needed — pretrained
COCO already knows car, truck, bus and motorcycle.

## Files

| File | What it is |
|---|---|
| `main.py` | Full pipeline: YOLO detection + ByteTrack + counting + dashboard + CSV export |
| `vehicle_counter.py` | Counting logic only (no YOLO/OpenCV). Pure Python, fully testable |
| `test_vehicle_counter.py` | 10 tests for the counting logic — run without any video or model |
| `make_synthetic_traffic.py` | Makes a test video, so you can check the overlay without a real clip |
| `requirements.txt` | `ultralytics`, `opencv-python`, `numpy` |

## Footage — free, Pexels, download these

These are normal road cars, big and slow, so COCO YOLO detects
them with no fine-tuning. Pick the first one for the demo:

1. **Urban Intersection with Passing Traffic — 1:50, 4K (best, longest)**
   https://www.pexels.com/video/urban-intersection-with-passing-traffic-37701052/
2. **Ordinary Day In The City — 1:10, cars at an intersection**
   https://www.pexels.com/video/ordinary-day-in-the-city-1388365/
3. **Bustling City Intersection with Varied Traffic — 0:30**
   https://www.pexels.com/video/bustling-city-intersection-with-varied-traffic-33745418/
4. **Motor Vehicles Traffic In London Street — 0:32**
   https://www.pexels.com/video/motor-vehicles-traffic-in-london-street-5150581/

Save the downloaded file as `traffic.mp4` in this folder.

## Setup (Windows — same as before)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

First run downloads `yolov8n.pt` automatically (~6 MB).

## Run it — test first, then install

```bash
# 1. Test the counting logic first, no pip install needed
python test_vehicle_counter.py
# All 10 tests should pass.

# 2. Run on a traffic video
python main.py --source traffic.mp4

# 3. Save the annotated video + results
python main.py --source traffic.mp4 --output out.mp4 --save-csv results.csv

# 4. Optional — count only when vehicles cross a line instead
python main.py --source traffic.mp4 --orientation vertical --line-frac 0.5

# 5. Better detection for small / far vehicles
python main.py --source traffic.mp4 --model yolov8s.pt --conf 0.3
```

Press **Q** in the preview window to stop. Results print at the end
and go to CSV if you asked for one.

## How counting works

No counting line. A vehicle counts the moment YOLO + ByteTrack
first detect it, once per track ID:

1. YOLO detects a car / truck / bus / motorcycle, ByteTrack gives it an ID.
2. First time that ID is seen: Total +1, and that type +1.
3. The same ID seen again in later frames: no double count.
4. **If ByteTrack loses a car and gives it a new ID** (it goes
   behind another car, or YOLO misses it for a few frames),
   the counter checks position: a new ID within 3 seconds,
   close to where a counted car was last seen (or with a
   heavily overlapping box) is the same car — not counted again.
   A different car far away, or the same spot 10 seconds later,
   still counts.

Line counting is still in the code (`--orientation horizontal /
vertical / cross`) if you ever want it, but it is not used by default.
In line modes, a vehicle counts only when its centre crosses the line
(in either direction by default), with a `--cooldown` (default 2s)
after a crossing so box jitter cannot make phantom counts, and each
vehicle is still counted once, ever.

See `vehicle_counter.py` for the exact code, and
`test_vehicle_counter.py` for the 10 cases that prove it.

## Dashboard

Top-left, live:
```
TRAFFIC  |  LIVE COUNT
Total: 23
Car: 17
Truck: 3
Bus: 2
Motorcycle: 1
```
Boxes are coloured per type: Car blue, Truck orange, Bus green,
Motorcycle magenta.

## Demo that will not fail in the discussion

1. **Primary — recorded clip, processed live.** The 1:50 Pexels
   intersection video, fixed camera, no cuts. Run `main.py` on it.
2. **Insurance — backup video.** Record a perfect run once,
   save `out.mp4`, keep it on a USB. If the live run glitches,
   play the backup. Everything is local — no Wi-Fi needed.

## Troubleshooting

| Problem | Fix |
|---|---|
| No vehicles detected | Lower `--conf` to 0.3, try `--model yolov8s.pt`, check vehicles are large/clear |
| Same vehicle counted twice | ByteTrack gave it a new ID after losing it — lower `--conf` so the track holds, or use a closer video |
| Counts are low | Lower `--conf` to 0.3, try `--model yolov8s.pt` — vehicles too small / far are missed, not uncounted |
| Video is too slow | Use `yolov8n.pt`, add `--no-show`, or process at lower resolution |
| `Could not open source` | Check the path, use quotes if it has spaces, use `0` for webcam |

## Team split (suggestion)

- **Member 1:** YOLO + tracking (`main.py` detection loop)
- **Member 2:** Counting logic + dashboard (`vehicle_counter.py`, tests)
- **Member 3:** Demo video + presentation + discussion Q&A prep

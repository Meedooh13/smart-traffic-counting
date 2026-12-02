"""
Smart Traffic Counting
======================
YOLOv8 + ByteTrack, camera sabta wahda fe ta2ato3 / taree2.

Bye3mel eh:
  1. YOLO byekteshef el 3arabeyat fe kol frame (COCO pretrained:
     car, truck, bus, motorcycle - men gheir training).
  2. ByteTrack beyedy kol 3arabeya ID sabet.
  3. El 3arabeya betet3add awel marra tetshaf, marra
     wahda bas le kol track ID - MAFEESH counting line
     (shof vehicle_counter.py).
     El line counting lessa mawgoud be --orientation
     horizontal / vertical / cross law 7ad 3ayzo.
  4. Dashboard live byewary Total + el 3add le kol no3 3arabeya.

Tashgheel:
  pip install -r requirements.txt
  python main.py --source traffic.mp4
  python main.py --source 0                    # webcam
  python main.py --source traffic.mp4 --output out.mp4 --save-csv results.csv

Video ely yeshtaghal (free, Pexels, 3arabeyat taree2 3adya):
  * Urban Intersection with Passing Traffic, 1:50, 4K
    https://www.pexels.com/video/urban-intersection-with-passing-traffic-37701052/
  * Ordinary Day In The City, 1:10
    https://www.pexels.com/video/ordinary-day-in-the-city-1388365/
  * Bustling City Intersection with Varied Traffic, 0:30
    https://www.pexels.com/video/bustling-city-intersection-with-varied-traffic-33745418/

Mal7ouzat le el discussion:
  * Ebda2 be yolov8n.pt (pretrained). Howa aslan 3aref el 4
    anwa3 el 3arabeyat, fa el demo yeshtaghal men awel youm.
  * El 3add el default howa --orientation detect: mafeesh khat,
    el 3arabeya betet3add awel marra tetshaf, marra le kol track ID.
  * Bas le line modes: --orientation vertical law el 3arabeyat
    bet3ady men el shemal le el yemeen, horizontal law bet3ady
    men fo2 le ta7t; 7arrek el khat be --line-frac
    (0.0 = fo2/shemal, 1.0 = ta7t/yemeen).
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

from vehicle_counter import VehicleCounter, VEHICLE_CLASSES

# Loon el box le kol no3 3arabeya (BGR)
TYPE_COLOURS = {
    "Car": (255, 0, 0),        # azra2
    "Truck": (0, 165, 255),    # orange
    "Bus": (0, 255, 0),        # akhdar
    "Motorcycle": (255, 0, 255),  # magenta
}


def _scale(frame):
    """Kol el text byekbar ma3a 3ard el frame - text 0.6
    mayet2rash khales 3ala video 4K (3840px), w da
    howa el clip beta3 Pexels."""
    return max(1.0, frame.shape[1] / 1280.0)


def draw_dashboard(frame, counter):
    """Panel el 3add el live fe el corner el fo2any el shemal -
    kabeer w wadeh, be 7agm el video."""
    h, w = frame.shape[:2]
    s = _scale(frame)
    counts = counter.get_counts()
    panel_w = int(w * 0.45)
    if panel_w < int(520 * s):
        panel_w = int(520 * s)
    if panel_w > w - 20:
        panel_w = w - 20
    row_h = int(42 * s)
    panel_h = int(70 * s) + row_h * (len(counts) + 1)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    x = int(24 * s)
    cv2.putText(frame, "TRAFFIC  |  LIVE COUNT", (x, int(48 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (255, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)
    y = int(96 * s)
    cv2.putText(frame, f"Total: {counter.total}", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (0, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)
    y += row_h
    for name in ["Car", "Truck", "Bus", "Motorcycle"]:
        cv2.putText(frame, f"{name}: {counts.get(name, 0)}", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (255, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)
        y += row_h
    return frame


def draw_counting_line(frame, orientation, line_pos, line_pos_v=None):
    h, w = frame.shape[:2]
    s = _scale(frame)
    thick_w = max(4, int(8 * s))
    thick_g = max(2, int(4 * s))
    font = 0.9 * s
    th = max(2, int(2 * s))
    if orientation in ("horizontal", "cross"):
        cv2.line(frame, (0, int(line_pos)), (w, int(line_pos)), (255, 255, 255), thick_w)
        cv2.line(frame, (0, int(line_pos)), (w, int(line_pos)), (0, 255, 0), thick_g)
        cv2.putText(frame, "COUNT LINE", (12, int(line_pos) - int(14 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 0), th)
    if orientation in ("vertical", "cross"):
        xv = int(line_pos_v) if line_pos_v is not None else int(line_pos)
        cv2.line(frame, (xv, 0), (xv, h), (255, 255, 255), thick_w)
        cv2.line(frame, (xv, 0), (xv, h), (0, 255, 0), thick_g)
        cv2.putText(frame, "COUNT LINE", (xv + int(12 * s), int(34 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 0), th)
    return frame


def draw_box_label(frame, x1, y1, text, colour):
    """Label el box be background eswed 3ashan yet2ra 3ala ay 3arabeya."""
    s = _scale(frame)
    font_scale = 0.7 * s
    th = max(2, int(2 * s))
    (tw, th_text), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, th)
    lx, ly = int(x1), int(y1) - 8
    if ly < th_text + 10:
        ly = int(y1) + th_text + 12
    cv2.rectangle(frame, (lx, ly - th_text - 8), (lx + tw + 10, ly + 6), (0, 0, 0), -1)
    cv2.putText(frame, text, (lx + 5, ly),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, colour, th, cv2.LINE_AA)


def parse_args():
    p = argparse.ArgumentParser(description="Smart Traffic Counting (YOLOv8 + ByteTrack)")
    p.add_argument("--source", required=True,
                   help="Video file, 0 le webcam, aw stream URL. Mesal: traffic.mp4")
    p.add_argument("--model", default="yolov8n.pt",
                   help="YOLO weights. El default yolov8n.pt (COCO pretrained). Estakhdem yolov8s.pt le 3arabeyat soghayara / be3eeda aktar.")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold (default 0.35)")
    p.add_argument("--line-frac", type=float, default=0.5,
                   help="Bas le line modes: makan el khat ka nesba men 7agm el frame. Default 0.5 = el nos.")
    p.add_argument("--orientation", choices=["detect", "horizontal", "vertical", "cross"], default="detect",
                   help="Mode el 3add. Default detect: MAFEESH counting line, el 3arabeya betet3add awel marra tetshaf. Estakhdem horizontal / vertical / cross le line counting.")
    p.add_argument("--cooldown", type=float, default=2.0,
                   help="Seconds yetgahel feha ay 3add tany ba3d el 3add (debounce). Default 2.0")
    p.add_argument("--one-direction", action="store_true",
                   help="3add el 3oboor el amamy bas (fo2->ta7t / shemal->yemeen). El default bye3ed el etegahein - estakhdem da bas le taree2 etegah wahed.")
    p.add_argument("--output", default=None, help="7afez el video el annotated fe el path da, mesal out.mp4")
    p.add_argument("--save-csv", default=None, help="7afez el 3add el neha2y fe CSV, mesal results.csv")
    p.add_argument("--no-show", action="store_true", help="Mateftahsh preview window (le el runs el headless).")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Inference image size. Default 640 - saree3 3ala CPU w kefaya le 3arabeyat el taree2 el 3adya.")
    return p.parse_args()


def main():
    args = parse_args()
    source = 0 if str(args.source) == "0" else args.source

    print(f"[INFO] Loading model: {args.model}")
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"[ERROR] Could not load model '{args.model}': {e}")
        sys.exit(1)
    print(f"[INFO] Model classes: {getattr(model, 'names', {})}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open source: {args.source}")
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    print(f"[INFO] Video {width}x{height} @ {fps:.1f} fps")

    line_pos = args.line_frac * height
    line_pos_v = args.line_frac * width
    counter = VehicleCounter(line_position=line_pos, orientation=args.orientation,
                             cooldown_seconds=args.cooldown,
                             count_both_directions=not args.one_direction,
                             line_position_v=line_pos_v)

    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        print(f"[INFO] Saving annotated video to {args.output}")

    frame_no = 0
    start_wall = time.time()
    # Bas el 4 classes beta3et el traffic, be tartib COCO.
    classes = sorted(VEHICLE_CLASSES.keys())

    results = model.track(
        source=source, persist=True, tracker="bytetrack.yaml",
        conf=args.conf, classes=classes, imgsz=args.imgsz,
        verbose=False, stream=True,
    )
    print("[INFO] Running - press Q in the preview window to stop (or Ctrl+C).")
    try:
        for result in results:
            frame = result.orig_img
            if frame is None:
                continue
            frame_no += 1
            timestamp = frame_no / fps
            if frame_no % 300 == 0:
                print(f"[INFO] frame {frame_no}, total counted so far: {counter.total}")

            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()

                for track_id, box, c, conf in zip(ids, xyxy, cls, confs):
                    vtype = VEHICLE_CLASSES.get(int(c), "Car")
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    # Detect mode: 3add awel marra tetshaf, mafeesh khat.
                    # Eb3at el centre/box normalised 3ashan el counter
                    # ye3raf yefare2 ben 3arabeya zaharet tany
                    # (ID gedid, nafs el makan) w 3arabeya gedida begad.
                    # Line modes: 3add lamma el centre ye3ady el khat.
                    if args.orientation == "detect":
                        ev = counter.update(
                            int(track_id), (cx / width, cy / height),
                            float(timestamp), vtype,
                            box=(x1 / width, y1 / height, x2 / width, y2 / height))
                    elif args.orientation == "cross":
                        ev = counter.update(int(track_id), (float(cx), float(cy)), float(timestamp), vtype)
                    elif args.orientation == "horizontal":
                        ev = counter.update(int(track_id), float(cy), float(timestamp), vtype)
                    else:
                        ev = counter.update(int(track_id), float(cx), float(timestamp), vtype)
                    if ev:
                        print(f"[COUNT] #{counter.total} {vtype} (id {track_id}) at {ev['time']:.2f}s")
                    colour = TYPE_COLOURS.get(vtype, (255, 0, 0))
                    # El label howa el no3 + el confidence, mesal "Car 0.44" -
                    # mafeesh track ID 3ala el box.
                    label = f"{vtype} {conf:.2f}"
                    s = _scale(frame)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, max(2, int(2 * s)))
                    draw_box_label(frame, x1, y1, label, colour)

            if args.orientation != "detect":
                frame = draw_counting_line(frame, args.orientation, line_pos, line_pos_v)
            frame = draw_dashboard(frame, counter)

            if writer is not None:
                writer.write(frame)
            if not args.no_show:
                display = frame
                if frame.shape[1] > 1280:
                    display = cv2.resize(frame, (1280, int(frame.shape[0] * 1280 / frame.shape[1])))
                cv2.imshow("Smart Traffic Counting  (Q to quit)", display)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    print("[INFO] Stopped by user (Q).")
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user (Ctrl+C).")
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    print("\n===== FINAL COUNTS =====")
    for name, n in counter.get_counts().items():
        print(f"{name}: {n}")
    print(f"Total: {counter.total}")
    if args.save_csv:
        counter.to_csv(args.save_csv)
        print(f"[INFO] Results saved to {args.save_csv}")
    print(f"[INFO] Processed {frame_no} frames in {time.time() - start_wall:.1f}s")


if __name__ == "__main__":
    main()

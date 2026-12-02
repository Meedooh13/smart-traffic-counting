"""
Beye3mel video traffic test be mostateelat melawana betet7arrek.
3ashan te-check el video pipeline / overlay bas - YOLO MESH
hayekteshef el mostateelat 3ala enaha 3arabeyat. Estakhdem
clip traffic 7a2ee2y le test el detection (shof el links
beta3et Pexels fe el README).
"""
import cv2
import numpy as np

W, H, FPS, FRAMES = 1280, 720, 30, 300
out = cv2.VideoWriter("synthetic_traffic.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
cars = [
    {"x": -100, "y": 150, "w": 120, "h": 60, "v": 6, "c": (255, 0, 0)},
    {"x": -300, "y": 300, "w": 180, "h": 70, "v": 5, "c": (0, 165, 255)},
    {"x": -600, "y": 500, "w": 100, "h": 50, "v": 7, "c": (0, 255, 0)},
]
for _ in range(FRAMES):
    frame = np.full((H, W, 3), 60, dtype=np.uint8)
    cv2.rectangle(frame, (0, 100), (W, 620), (80, 80, 80), -1)  # el taree2
    for car in cars:
        cv2.rectangle(frame, (car["x"], car["y"]), (car["x"] + car["w"], car["y"] + car["h"]), car["c"], -1)
        car["x"] += car["v"]
        if car["x"] > W + 50:
            car["x"] = -200
    out.write(frame)
out.release()
print("Wrote synthetic_traffic.mp4 (pipeline test only, YOLO will not detect the rectangles)")

"""
El logic beta3 el 3add - Python bas, men gheir YOLO aw OpenCV.
Da el goz2 el doctor hayes2al 3ano, 3ashan keda howa
mafroud 3an code el video w momken tetestouh lewahdo.

Ezay byeshtaghal
----------------
* El mode el asasy howa "detect": MAFEESH counting line.
  El 3arabeya betet3add awel marra tetshaf, marra wahda
  bas le kol track ID. Da ely el project byesta3melo
  delwa2ty - el user talab keda: law 3arabeya etshafet,
  zawedha 3ala el counter.
* Leh 3arabeya momken tet3add martein, w el 7al:
  "marra le kol track ID" kwayesa 3ala ad ByteTrack.
  Lamma 3arabeya testakhabba wara 3arabeya tanya / 3amoud /
  el tram, aw YOLO mayeshoufhoush kam frame, ByteTrack
  beydaya3 el ID w beyedy nafs el 3arabeya ID gedid
  lamma tezhar tany - w el ID el gedid da hayet3add tany.
  3ashan keda el detect mode kaman bey3mel re-ID bel makan:
  ID gedid yezhar fe akal men 3 seconds, orayeb men
  makan 3arabeya et3addet abl keda (el centre fe 7oudoud
  0.12 men el frame, aw el box overlap IoU > 0.3),
  beyet3amel 3ala eno nafs el 3arabeya w MESH hayet3add tany.
  3arabeya tanya be3eeda khales, aw nafs el makan ba3d
  10 seconds, lessa betet3add 3ady.
* "line" mode lessa mawgoud (orientation="horizontal",
  "vertical" aw "cross"): el 3arabeya betet3add lamma
  te3ady el khat, fe ay etegah. 7ot count_both_directions=False
  law 3ayez etegah wahed bas.
* Cooldown / debounce: ba3d el 3add, ay 3add tany
  beyetgahel le modet `cooldown_seconds` (default 2s).
  Da beyemna3 el 3arabeya tet3add martein law el box
  beyetra3esh 3ala el khat.
* El 3add beyet7afez le kol no3 3arabeya (car / truck / bus /
  motorcycle) w total. Kol 3arabeya met3adda kaman
  beyet7afez ma3aha el wa2t beta3ha, 3ashan momken
  te3mel men el CSV 3arabeyat fe el de2ee2a ba3den.

Leh da byeshtaghal 3ala el traffic el 3ady, mesh zay
clip el F1:
  COCO aslan 3aref el car, truck, bus wel motorcycle.
  Dol 3arabeyat taree2 3adya, kebar w botee2a fe video
  el ta2ato3, fa YOLOv8 el pretrained byeshoufhom
  men gheir ay training.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field


# COCO class id -> esm el no3 (bas el 4 anwa3 el traffic ely bene3edhom)
VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}


@dataclass
class VehicleState:
    track_id: int
    vehicle_type: str = "Car"
    last_side = None  # int le khat wahed, (side_h, side_v) le cross
    last_cross_time: float | None = None
    counted: bool = False
    count_time: float | None = None
    # Re-ID: akher makan ma3rouf, normalised 0-1, w akher wa2t etshafet feh.
    last_centre: tuple | None = None  # (cx, cy) normalised
    last_box: tuple | None = None     # (x1, y1, x2, y2) normalised
    last_seen: float | None = None


class VehicleCounter:
    def __init__(
        self,
        line_position: float = 0.0,
        orientation: str = "detect",
        cooldown_seconds: float = 2.0,
        count_both_directions: bool = True,
        line_position_v: float | None = None,
        reid_window_seconds: float = 3.0,
        reid_distance: float = 0.12,
        reid_iou: float = 0.3,
    ):
        if orientation not in ("detect", "horizontal", "vertical", "cross"):
            raise ValueError("orientation must be 'detect', 'horizontal', 'vertical' or 'cross'")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")
        self.line_position = float(line_position)
        self.line_position_v = float(line_position_v) if line_position_v is not None else float(line_position)
        self.orientation = orientation
        self.cooldown_seconds = float(cooldown_seconds)
        self.count_both_directions = bool(count_both_directions)
        # Re-ID: el 3arabeya el met3adda betetfeker le modet ad eh,
        # w el ID el gedid lazem yeb2a orayeb ad eh 3ashan
        # ne3taberha nafs el 3arabeya.
        self.reid_window_seconds = float(reid_window_seconds)
        self.reid_distance = float(reid_distance)
        self.reid_iou = float(reid_iou)
        self.vehicles: dict = {}
        self.counts: dict = {name: 0 for name in VEHICLE_CLASSES.values()}
        self.total = 0
        self.events: list = []  # {"track_id", "type", "time"} be tartib el 3add

    @staticmethod
    def _iou(a, b) -> float:
        if a is None or b is None:
            return 0.0
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        return inter / max(area_a + area_b - inter, 1e-9)

    def _is_same_car(self, new_state, timestamp: float) -> bool:
        """El ID el gedid da howa 3arabeya et3addet abl keda
        w daya3et el ID beta3ha?
        True law 3arabeya met3adda etshafet orayeb, fe makan
        orayeb, w nafs el no3 - aw el box overlap kabeer
        7ata law YOLO ghayar el no3 (Car <-> Truck betehsal)."""
        if new_state.last_centre is None:
            return False
        for other in self.vehicles.values():
            if other is new_state or not other.counted:
                continue
            if other.last_seen is None:
                continue
            if timestamp - other.last_seen > self.reid_window_seconds:
                continue
            # Nafs el 3arabeya, lessa 3ala el shasha be ID tany?
            # Aw zaharet tany ba3d estekhba2 soghayar? El etnein duplicate.
            dist = None
            if other.last_centre is not None:
                dx = new_state.last_centre[0] - other.last_centre[0]
                dy = new_state.last_centre[1] - other.last_centre[1]
                dist = (dx * dx + dy * dy) ** 0.5
            iou = self._iou(new_state.last_box, other.last_box)
            same_type = other.vehicle_type == new_state.vehicle_type
            if iou >= self.reid_iou:
                return True
            if same_type and dist is not None and dist <= self.reid_distance:
                return True
        return False

    def _side(self, centre: float, line_pos: float) -> int:
        return -1 if centre < line_pos else +1

    def _is_crossing(self, prev, new) -> bool:
        # prev/new ya int (khat wahed) ya (h, v) tuple (cross).
        if isinstance(prev, tuple):
            # 3addet ay khat men el etnein, fe ay etegah (law masmou7).
            for p, n in zip(prev, new):
                if p == -1 and n == +1:
                    return True
                if self.count_both_directions and p == +1 and n == -1:
                    return True
            return False
        if prev == -1 and new == +1:
            return True
        if self.count_both_directions and prev == +1 and new == -1:
            return True
        return False

    def update(self, track_id: int, centre=None, timestamp: float = 0.0,
               vehicle_type: str = "Car", box=None) -> dict | None:
        """
        Da5el detection wahed le 3arabeya wahda fe frame wahed.
        centre: float (y le horizontal, x le vertical) aw
                (cx, cy) tuple le cross / detect mode. Fe detect
                mode centre/box lazem yeb2ou NORMALISED 0-1 3ashan
                el re-ID distance yeshtaghal 3ala ay 7agm video.
        box: (x1, y1, x2, y2) normalised, le re-ID overlap.
        Bteraga3 {"track_id", "type", "time"} lamma 3arabeya
        tet3add, aw None law ma et3addetsh.
        """
        v = self.vehicles.get(track_id)
        if v is None:
            v = VehicleState(track_id=track_id, vehicle_type=vehicle_type)
            self.vehicles[track_id] = v
        v.vehicle_type = vehicle_type
        # 7afez el makan le el re-ID, fe kol el modes.
        if isinstance(centre, (tuple, list)) and len(centre) == 2:
            v.last_centre = (float(centre[0]), float(centre[1]))
        if box is not None:
            v.last_box = tuple(float(x) for x in box)
        v.last_seen = float(timestamp)

        if self.orientation == "detect":
            # Mafeesh khat: 3add awel marra tetshaf, marra le kol track ID.
            if v.counted:
                return None
            # Nafs el 3arabeya el 7a2ee2eya, be ID gedid men ByteTrack
            # ba3d estekhba2 aw frame daya3? Ya3ny et3addet abl keda.
            if self._is_same_car(v, float(timestamp)):
                v.counted = True  # erbotha, 3ashan mate3edesh tany abadan
                v.count_time = float(timestamp)
                return None
            v.counted = True
            v.count_time = float(timestamp)
            self.counts[vehicle_type] = self.counts.get(vehicle_type, 0) + 1
            self.total += 1
            event = {"track_id": track_id, "type": vehicle_type, "time": float(timestamp)}
            self.events.append(event)
            return event

        if self.orientation == "cross":
            cx, cy = float(centre[0]), float(centre[1])
            new_side = (self._side(cy, self.line_position),
                        self._side(cx, self.line_position_v))
        elif self.orientation == "horizontal":
            new_side = self._side(float(centre), self.line_position)
        else:
            new_side = self._side(float(centre), self.line_position)

        if v.last_side is None:
            v.last_side = new_side
            return None
        if not self._is_crossing(v.last_side, new_side):
            v.last_side = new_side
            return None
        # 3add 3ala el khat - cooldown + check enaha et3addet abl keda.
        if v.counted:
            v.last_side = new_side
            return None
        if (v.last_cross_time is not None
                and (timestamp - v.last_cross_time) < self.cooldown_seconds):
            v.last_side = new_side
            return None

        v.last_side = new_side
        v.last_cross_time = float(timestamp)
        v.counted = True
        v.count_time = float(timestamp)
        self.counts[vehicle_type] = self.counts.get(vehicle_type, 0) + 1
        self.total += 1
        event = {"track_id": track_id, "type": vehicle_type, "time": float(timestamp)}
        self.events.append(event)
        return event

    def get_counts(self) -> dict:
        return dict(self.counts)

    def to_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["track_id", "type", "time_s"])
            for e in self.events:
                w.writerow([e["track_id"], e["type"], f"{e['time']:.2f}"])
            w.writerow([])
            w.writerow(["type", "count"])
            for name, n in self.counts.items():
                w.writerow([name, n])
            w.writerow(["Total", self.total])

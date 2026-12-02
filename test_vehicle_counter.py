"""
Tests le vehicle_counter.py - shaghal men gheir YOLO / OpenCV / video:
    python test_vehicle_counter.py

Dol el 7alat el mo7adada ely tewaryha fe el discussion
law etsa2elt "enta 3aref menein en el 3add sa7?"
"""
from vehicle_counter import VehicleCounter


def test_detect_counts_on_first_sight():
    # Mafeesh khat: el 3arabeya betet3add awel marra tetshaf.
    c = VehicleCounter(orientation="detect")
    ev = c.update(1, None, 0.5, "Car")
    assert ev == {"track_id": 1, "type": "Car", "time": 0.5}, ev
    assert c.total == 1
    print("PASS test_detect_counts_on_first_sight")


def test_detect_counts_each_car_once():
    c = VehicleCounter(orientation="detect")
    c.update(1, None, 0.0, "Car")
    c.update(1, None, 1.0, "Car")
    c.update(1, None, 2.0, "Car")
    c.update(2, None, 1.0, "Truck")
    assert c.total == 2 and c.get_counts()["Car"] == 1 and c.get_counts()["Truck"] == 1
    print("PASS test_detect_counts_each_car_once")


def test_detect_reid_new_id_same_place_not_counted():
    # 3arabeya id 1 et3addet, estakhabet wara 3arabeya tanya le modet 2s,
    # zaharet tany ka id 7 fe nafs el makan ta2reeban -> nafs el 3arabeya, mafeesh 3add tany.
    c = VehicleCounter(orientation="detect")
    c.update(1, (0.50, 0.60), 0.0, "Car", box=(0.40, 0.50, 0.60, 0.70))
    c.update(1, (0.51, 0.59), 1.0, "Car", box=(0.41, 0.49, 0.61, 0.69))
    ev = c.update(7, (0.52, 0.58), 3.0, "Car", box=(0.42, 0.48, 0.62, 0.68))
    assert ev is None, ev
    assert c.total == 1
    print("PASS test_detect_reid_new_id_same_place_not_counted")


def test_detect_reid_different_car_far_away_counts():
    c = VehicleCounter(orientation="detect")
    c.update(1, (0.20, 0.60), 0.0, "Car", box=(0.10, 0.50, 0.30, 0.70))
    ev = c.update(2, (0.80, 0.60), 1.0, "Car", box=(0.70, 0.50, 0.90, 0.70))
    assert ev is not None, ev
    assert c.total == 2
    print("PASS test_detect_reid_different_car_far_away_counts")


def test_detect_reid_same_spot_after_long_gap_counts():
    # Nafs el makan, bas ba3d 10s: el 3arabeya el awlaneya meshet men zaman,
    # dy 3arabeya gedida, fa betet3add.
    c = VehicleCounter(orientation="detect")
    c.update(1, (0.50, 0.60), 0.0, "Car", box=(0.40, 0.50, 0.60, 0.70))
    ev = c.update(9, (0.50, 0.60), 10.0, "Car", box=(0.40, 0.50, 0.60, 0.70))
    assert ev is not None, ev
    assert c.total == 2
    print("PASS test_detect_reid_same_spot_after_long_gap_counts")


def test_detect_duplicate_active_id_not_counted():
    # IDen fe nafs el wa2t, boxes metdakhla = 3arabeya wahda
    # etketeshefet martein. El ID el tany mafeesh ye3ed.
    c = VehicleCounter(orientation="detect")
    c.update(1, (0.50, 0.60), 0.0, "Car", box=(0.40, 0.50, 0.60, 0.70))
    ev = c.update(2, (0.51, 0.61), 0.1, "Car", box=(0.41, 0.51, 0.61, 0.71))
    assert ev is None, ev
    assert c.total == 1
    print("PASS test_detect_duplicate_active_id_not_counted")


def test_one_car_counted():
    c = VehicleCounter(line_position=100, orientation="horizontal", cooldown_seconds=2.0)
    assert c.update(1, 50, 0.0, "Car") is None
    ev = c.update(1, 150, 5.0, "Car")
    assert ev == {"track_id": 1, "type": "Car", "time": 5.0}, ev
    assert c.total == 1 and c.get_counts()["Car"] == 1
    print("PASS test_one_car_counted")


def test_backwards_counts_by_default():
    # Traffic el ta2ato3 byemshy fe el etegahein - ta7t -> fo2 betet3add kaman.
    c = VehicleCounter(line_position=100, orientation="horizontal")
    c.update(2, 150, 0.0, "Truck")
    ev = c.update(2, 50, 5.0, "Truck")
    assert ev is not None and ev["type"] == "Truck", ev
    assert c.total == 1
    print("PASS test_backwards_counts_by_default")


def test_backwards_does_not_count_one_direction():
    c = VehicleCounter(line_position=100, orientation="horizontal",
                       count_both_directions=False)
    c.update(2, 150, 0.0, "Truck")
    assert c.update(2, 50, 5.0, "Truck") is None
    assert c.total == 0
    print("PASS test_backwards_does_not_count_one_direction")


def test_same_car_not_counted_twice():
    c = VehicleCounter(line_position=100, orientation="horizontal", cooldown_seconds=2.0)
    c.update(3, 50, 0.0, "Bus")
    c.update(3, 150, 5.0, "Bus")   # et3addet
    c.update(3, 50, 6.0, "Bus")
    assert c.update(3, 150, 7.0, "Bus") is None  # et3addet abl keda
    assert c.total == 1
    print("PASS test_same_car_not_counted_twice")


def test_counts_per_type():
    c = VehicleCounter(line_position=100, orientation="horizontal")
    for tid, typ in [(1, "Car"), (2, "Car"), (3, "Truck"), (4, "Bus"), (5, "Motorcycle")]:
        c.update(tid, 50, 0.0, typ)
        c.update(tid, 150, 5.0, typ)
    counts = c.get_counts()
    assert counts == {"Car": 2, "Motorcycle": 1, "Bus": 1, "Truck": 1}, counts
    assert c.total == 5
    print("PASS test_counts_per_type")


def test_cross_tram_counts():
    # El tram byemshy shemal->yemeen, el y mabeyetghayarsh: bas el khat el ra2sy howa ely ye3edou.
    c = VehicleCounter(line_position=100, orientation="cross", line_position_v=200)
    assert c.update(7, (100, 50), 0.0, "Bus") is None
    ev = c.update(7, (300, 50), 3.0, "Bus")
    assert ev is not None and ev["type"] == "Bus", ev
    assert c.total == 1
    print("PASS test_cross_tram_counts")


def test_cross_car_driving_away_counts():
    # 3arabeya beteb3ed (ta7t->fo2): bas el khat el ofo2y howa ely ye3edha.
    c = VehicleCounter(line_position=100, orientation="cross", line_position_v=200)
    assert c.update(8, (150, 150), 0.0, "Car") is None
    ev = c.update(8, (150, 50), 4.0, "Car")
    assert ev is not None, ev
    # Lamma te3ady el khat el tany kaman, ba3den, MESH lazem tet3add martein.
    assert c.update(8, (300, 50), 6.0, "Car") is None
    assert c.total == 1
    print("PASS test_cross_car_driving_away_counts")


def test_vertical_line():
    c = VehicleCounter(line_position=200, orientation="vertical")
    assert c.update(6, 100, 0.0, "Car") is None
    ev = c.update(6, 300, 3.0, "Car")
    assert ev is not None and ev["type"] == "Car"
    print("PASS test_vertical_line")


if __name__ == "__main__":
    test_detect_counts_on_first_sight()
    test_detect_counts_each_car_once()
    test_detect_reid_new_id_same_place_not_counted()
    test_detect_reid_different_car_far_away_counts()
    test_detect_reid_same_spot_after_long_gap_counts()
    test_detect_duplicate_active_id_not_counted()
    test_one_car_counted()
    test_backwards_counts_by_default()
    test_backwards_does_not_count_one_direction()
    test_same_car_not_counted_twice()
    test_counts_per_type()
    test_vertical_line()
    test_cross_tram_counts()
    test_cross_car_driving_away_counts()
    print("\nAll 14 vehicle-counter tests passed.")

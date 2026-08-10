import math
from collections import deque


class AccidentDetector:
    """
    Detects possible vehicle collisions using:
    - ByteTrack IDs
    - Vehicle trajectories
    - Relative motion
    - Bounding-box overlap
    - Distance between vehicles
    - Sudden speed changes
    """

    VEHICLE_CLASSES = {
        "car",
        "truck",
        "bus",
        "motorcycle"
    }

    def __init__(self):
        # Track history:
        # {
        #     track_id: {
        #         "positions": deque(...),
        #         "speeds": deque(...)
        #     }
        # }
        self.tracks = {}

        # IDs of vehicle pairs that have already triggered
        self.detected_collisions = set()

        # Latest accident event
        self.latest_event = None

    # ========================================================
    # Utility Functions
    # ========================================================

    @staticmethod
    def distance(p1, p2):
        return math.sqrt(
            (p1[0] - p2[0]) ** 2 +
            (p1[1] - p2[1]) ** 2
        )

    @staticmethod
    def calculate_iou(box1, box2):
        """
        Calculate Intersection over Union between two boxes.
        """

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])

        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection_width = max(0, x2 - x1)
        intersection_height = max(0, y2 - y1)

        intersection = (
            intersection_width *
            intersection_height
        )

        if intersection == 0:
            return 0.0

        area1 = (
            (box1[2] - box1[0]) *
            (box1[3] - box1[1])
        )

        area2 = (
            (box2[2] - box2[0]) *
            (box2[3] - box2[1])
        )

        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    # ========================================================
    # Update Track
    # ========================================================

    def update_track(self, track_id, center):

        if track_id not in self.tracks:

            self.tracks[track_id] = {
                "positions": deque(maxlen=10),
                "speeds": deque(maxlen=10)
            }

        positions = self.tracks[track_id]["positions"]
        speeds = self.tracks[track_id]["speeds"]

        # Calculate movement speed
        if len(positions) > 0:

            previous = positions[-1]

            speed = self.distance(
                center,
                previous
            )

            speeds.append(speed)

        positions.append(center)

    # ========================================================
    # Detect Collision
    # ========================================================

    def check_collision(
        self,
        vehicle_a,
        vehicle_b
    ):
        """
        vehicle_a / vehicle_b:

        {
            "id": int,
            "class": str,
            "box": [x1, y1, x2, y2],
            "center": [x, y]
        }
        """

        id_a = vehicle_a["id"]
        id_b = vehicle_b["id"]

        # Make pair order-independent
        pair = tuple(sorted((id_a, id_b)))

        # Already detected?
        if pair in self.detected_collisions:
            return None

        center_a = vehicle_a["center"]
        center_b = vehicle_b["center"]

        box_a = vehicle_a["box"]
        box_b = vehicle_b["box"]

        # ----------------------------------------------------
        # Distance
        # ----------------------------------------------------

        distance = self.distance(
            center_a,
            center_b
        )

        # ----------------------------------------------------
        # Bounding-box overlap
        # ----------------------------------------------------

        iou = self.calculate_iou(
            box_a,
            box_b
        )

        # ----------------------------------------------------
        # Need trajectory history
        # ----------------------------------------------------

        track_a = self.tracks.get(id_a)
        track_b = self.tracks.get(id_b)

        if not track_a or not track_b:
            return None

        positions_a = track_a["positions"]
        positions_b = track_b["positions"]

        if len(positions_a) < 2 or len(positions_b) < 2:
            return None

        # ----------------------------------------------------
        # Velocity vectors
        # ----------------------------------------------------

        prev_a = positions_a[-2]
        prev_b = positions_b[-2]

        velocity_a = (
            center_a[0] - prev_a[0],
            center_a[1] - prev_a[1]
        )

        velocity_b = (
            center_b[0] - prev_b[0],
            center_b[1] - prev_b[1]
        )

        # ----------------------------------------------------
        # Relative position
        # ----------------------------------------------------

        relative_position = (
            center_b[0] - center_a[0],
            center_b[1] - center_a[1]
        )

        relative_velocity = (
            velocity_b[0] - velocity_a[0],
            velocity_b[1] - velocity_a[1]
        )

        # ----------------------------------------------------
        # Are vehicles approaching each other?
        #
        # Negative dot product = distance is decreasing
        # ----------------------------------------------------

        approach_value = (
            relative_position[0] * relative_velocity[0] +
            relative_position[1] * relative_velocity[1]
        )

        approaching = approach_value < 0

        # ----------------------------------------------------
        # Are vehicles moving in opposite directions?
        # Useful for head-on collisions.
        # ----------------------------------------------------

        speed_a = math.sqrt(
            velocity_a[0] ** 2 +
            velocity_a[1] ** 2
        )

        speed_b = math.sqrt(
            velocity_b[0] ** 2 +
            velocity_b[1] ** 2
        )

        opposite_direction = False

        if speed_a > 0.5 and speed_b > 0.5:

            dot_product = (
                velocity_a[0] * velocity_b[0] +
                velocity_a[1] * velocity_b[1]
            )

            cosine = dot_product / (
                speed_a * speed_b
            )

            opposite_direction = cosine < -0.4

        # ----------------------------------------------------
        # Sudden slowdown
        # ----------------------------------------------------

        sudden_stop = False

        speeds_a = track_a["speeds"]
        speeds_b = track_b["speeds"]

        if len(speeds_a) >= 3 and len(speeds_b) >= 3:

            old_speed_a = speeds_a[-2]
            old_speed_b = speeds_b[-2]

            current_speed_a = speeds_a[-1]
            current_speed_b = speeds_b[-1]

            slowdown_a = (
                old_speed_a > 2 and
                current_speed_a < old_speed_a * 0.35
            )

            slowdown_b = (
                old_speed_b > 2 and
                current_speed_b < old_speed_b * 0.35
            )

            sudden_stop = (
                slowdown_a or slowdown_b
            )

        # ====================================================
        # ACCIDENT SCORING
        # ====================================================

        score = 0.0

        # Very close vehicles
        if distance < 80:
            score += 0.25

        if distance < 50:
            score += 0.15

        # Bounding box overlap
        if iou > 0.05:
            score += 0.20

        if iou > 0.20:
            score += 0.15

        # Moving towards each other
        if approaching:
            score += 0.10

        # Opposite directions = head-on evidence
        if opposite_direction:
            score += 0.10

        # Sudden stop/change
        if sudden_stop:
            score += 0.15

        # ====================================================
        # COLLISION THRESHOLD
        # ====================================================

        if score >= 0.70:

            collision_type = "COLLISION"

            if opposite_direction:
                collision_type = "HEAD-ON COLLISION"

            event = {
                "type": collision_type,
                "vehicle_a": id_a,
                "vehicle_b": id_b,
                "class_a": vehicle_a["class"],
                "class_b": vehicle_b["class"],
                "distance": round(distance, 2),
                "iou": round(iou, 3),
                "score": round(score, 2)
            }

            self.detected_collisions.add(pair)

            self.latest_event = event

            return event

        return None
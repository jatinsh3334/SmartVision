import json
from pathlib import Path
from datetime import datetime


# ============================================================
# Results file
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_FILE = BASE_DIR / "results.json"


# ============================================================
# JSON Logger
# ============================================================

class JSONLogger:

    def __init__(self, video_id):

        self.video_id = video_id

        # One entry per unique tracking ID
        self.objects = {}

        self.frame_number = 0

        self.data = {
            "video_id": video_id,
            "started_at": datetime.now().isoformat(),
            "total_objects": 0,
            "objects": []
        }

    # ========================================================
    # Process frame
    # ========================================================

    def next_frame(self):

        self.frame_number += 1

    # ========================================================
    # Update object
    # ========================================================

    def log_detection(
        self,
        track_id,
        object_type,
        confidence,
        color=None
    ):

        track_id = int(track_id)
        confidence = float(confidence)

        # ====================================================
        # NEW OBJECT
        # ====================================================

        if track_id not in self.objects:

            self.objects[track_id] = {

                "track_id": track_id,

                "object_type": object_type,

                "first_seen_frame": self.frame_number,

                "last_seen_frame": self.frame_number,

                "frames_seen": 1,

                "confidence_avg": confidence,

                "confidence_max": confidence,

                "latest_confidence": confidence,

                "color_votes": {},

                "color": color,

                "status": "active"
            }

            # First color observation
            if color:

                self.objects[
                    track_id
                ]["color_votes"][color] = 1

        # ====================================================
        # EXISTING OBJECT
        # ====================================================

        else:

            obj = self.objects[track_id]

            obj["last_seen_frame"] = (
                self.frame_number
            )

            obj["frames_seen"] += 1

            obj["latest_confidence"] = confidence

            # =================================================
            # Exponential Moving Average
            # =================================================

            alpha = 0.2

            obj["confidence_avg"] = (
                alpha * confidence
                +
                (1 - alpha)
                * obj["confidence_avg"]
            )

            # =================================================
            # Maximum confidence
            # =================================================

            if confidence > obj["confidence_max"]:

                obj["confidence_max"] = confidence

            # =================================================
            # Color voting
            # =================================================

            if color:

                votes = obj["color_votes"]

                votes[color] = (
                    votes.get(color, 0) + 1
                )

                # Most frequently detected color
                obj["color"] = max(
                    votes,
                    key=votes.get
                )

    # ========================================================
    # Save JSON
    # ========================================================

    def save(self):

        objects = []

        for obj in self.objects.values():

            clean_obj = obj.copy()

            # Remove internal voting data
            clean_obj.pop(
                "color_votes",
                None
            )

            # Round confidence values
            clean_obj["confidence_avg"] = round(
                clean_obj["confidence_avg"],
                3
            )

            clean_obj["confidence_max"] = round(
                clean_obj["confidence_max"],
                3
            )

            clean_obj["latest_confidence"] = round(
                clean_obj["latest_confidence"],
                3
            )

            objects.append(clean_obj)

        # ====================================================
        # Update final data
        # ====================================================

        self.data["total_objects"] = len(objects)

        self.data["objects"] = objects

        self.data["updated_at"] = (
            datetime.now().isoformat()
        )

        # ====================================================
        # Write JSON
        # ====================================================

        with open(
            RESULTS_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.data,
                f,
                indent=4
            )

        print(
            f"Saved {len(objects)} unique objects"
        )
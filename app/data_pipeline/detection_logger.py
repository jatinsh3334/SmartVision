from datetime import datetime, timezone

from .mongo import (
    detections_collection,
    videos_collection,
)


class DetectionLogger:

    def __init__(self, video_id: str):

        self.video_id = video_id

        self.object_ids = set()

        self.class_counts = {}

        self.started_at = datetime.now(
            timezone.utc
        )

        # ----------------------------------------------------
        # Create video record
        # ----------------------------------------------------

        videos_collection.insert_one(
            {
                "video_id": self.video_id,
                "started_at": self.started_at,
                "status": "processing",
                "total_objects": 0,
                "class_counts": {}
            }
        )

    # ========================================================
    # Log object
    # ========================================================

    def log_detection(
        self,
        track_id: int,
        object_type: str,
        confidence: float,
        color: str,
        box,
        frame_number: int
    ):

        now = datetime.now(
            timezone.utc
        )

        track_id = int(track_id)

        # ----------------------------------------------------
        # Track unique object
        # ----------------------------------------------------

        self.object_ids.add(
            track_id
        )

        # ----------------------------------------------------
        # Update class count
        # ----------------------------------------------------

        if object_type not in self.class_counts:

            self.class_counts[
                object_type
            ] = 0

        # ----------------------------------------------------
        # First detection of object
        # ----------------------------------------------------

        existing = detections_collection.find_one(
            {
                "video_id": self.video_id,
                "track_id": track_id
            }
        )

        if existing is None:

            self.class_counts[
                object_type
            ] += 1

            detections_collection.insert_one(
                {
                    "video_id": self.video_id,

                    "track_id": track_id,

                    "object_type": object_type,

                    "color": color,

                    "confidence": float(
                        confidence
                    ),

                    "first_seen": now,

                    "last_seen": now,

                    "frame_count": 1,

                    "last_position": {
                        "x1": int(box[0]),
                        "y1": int(box[1]),
                        "x2": int(box[2]),
                        "y2": int(box[3])
                    },

                    "last_frame": frame_number
                }
            )

        else:

            # ------------------------------------------------
            # Existing tracked object
            # ------------------------------------------------

            detections_collection.update_one(
                {
                    "video_id": self.video_id,
                    "track_id": track_id
                },

                {
                    "$set": {
                        "last_seen": now,

                        "last_position": {
                            "x1": int(box[0]),
                            "y1": int(box[1]),
                            "x2": int(box[2]),
                            "y2": int(box[3])
                        },

                        "last_frame": frame_number,

                        "color": color,

                        "confidence": float(
                            confidence
                        )
                    },

                    "$inc": {
                        "frame_count": 1
                    }
                }
            )

    # ========================================================
    # Finish video
    # ========================================================

    def finish_video(self):

        finished_at = datetime.now(
            timezone.utc
        )

        videos_collection.update_one(
            {
                "video_id": self.video_id
            },

            {
                "$set": {
                    "finished_at": finished_at,

                    "status": "completed",

                    "total_objects": len(
                        self.object_ids
                    ),

                    "class_counts": self.class_counts
                }
            }
        )

        print(
            f"Video {self.video_id} "
            f"saved to MongoDB."
        )
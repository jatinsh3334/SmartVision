import cv2
import tempfile
import uuid

from ultralytics import YOLO

# from .data_pipeline.json_logger import JSONLogger
# from .data_pipeline.color_detector import detect_dominant_color
from .json_logger import JSONLogger
from .data_pipeline.color_detector import detect_dominant_color


# ============================================================
# Video Registry
# ============================================================

video_registry = {}


# ============================================================
# Save Uploaded Video
# ============================================================

def save_temp_video(
    file_bytes: bytes
) -> str:

    uid = str(uuid.uuid4())

    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4",
        prefix=f"{uid}_"
    )

    temp_file.write(file_bytes)
    temp_file.close()

    video_registry[uid] = temp_file.name

    return uid


# ============================================================
# Get Video Path
# ============================================================

def get_video_path(
    uid: str
) -> str | None:

    return video_registry.get(uid)


# ============================================================
# Generate Video Stream
# ============================================================

def generate_stream(
    video_path: str,
    model: YOLO,
    video_id: str
):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("ERROR: Could not open video.")

        return

    # ========================================================
    # Create logger
    # ========================================================

    logger = JSONLogger(video_id)

    try:

        # ====================================================
        # Process video frame by frame
        # ====================================================

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break


            logger.next_frame()

            # =================================================
            # YOLO + ByteTrack
            # =================================================

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False
            )

            result = results[0]

            boxes = result.boxes

            # =================================================
            # Tracking information
            # =================================================

            if (
                boxes is not None
                and boxes.id is not None
            ):

                track_ids = (
                    boxes.id
                    .int()
                    .cpu()
                    .tolist()
                )

                class_ids = (
                    boxes.cls
                    .int()
                    .cpu()
                    .tolist()
                )

                confidences = (
                    boxes.conf
                    .cpu()
                    .tolist()
                )

                # =============================================
                # Process detections
                # =============================================

                for i, (
                    track_id,
                    class_id,
                    confidence
                ) in enumerate(
                    zip(
                        track_ids,
                        class_ids,
                        confidences
                    )
                ):

                    class_name = model.names[class_id]

                    # =========================================
                    # Bounding box
                    # =========================================

                    xyxy = (
                        boxes.xyxy[i]
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    x1, y1, x2, y2 = xyxy

                    # =========================================
                    # Crop object
                    # =========================================

                    object_crop = frame[
                        max(0, y1):min(
                            frame.shape[0],
                            y2
                        ),
                        max(0, x1):min(
                            frame.shape[1],
                            x2
                        )
                    ]

                    # =========================================
                    # Detect color
                    # =========================================

                    color = None

                    if object_crop.size > 0:

                        try:

                            color = detect_dominant_color(
                                object_crop
                            )

                        except Exception as e:

                            print(
                                "Color detection error:",
                                e
                            )

                    # =========================================
                    # Save detection
                    # =========================================

                    logger.log_detection(
                        track_id=track_id,
                        object_type=class_name,
                        confidence=confidence,
                        color=color
                    )

                    # =========================================
                    # Terminal
                    # =========================================

                    print(
                        f"ID: {track_id} | "
                        f"Object: {class_name} | "
                        f"Color: {color} | "
                        f"Confidence: {confidence:.2f}"
                    )

            # =================================================
            # Draw annotations
            # =================================================

            annotated = result.plot()

            # =================================================
            # Encode frame
            # =================================================

            ret, buffer = cv2.imencode(
                ".jpg",
                annotated
            )

            if not ret:
                continue

            # =================================================
            # MJPEG
            # =================================================

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    except Exception as e:

        print(
            "Video processing error:",
            e
        )

    finally:

        # ====================================================
        # ALWAYS execute this
        # ====================================================

        cap.release()

        logger.save()

        print(
            f"Finished processing video: {video_id}"
        )
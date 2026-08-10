from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Query,
    HTTPException,
    Request,
)

from fastapi.responses import (
    StreamingResponse,
    HTMLResponse,
)

from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import io

from .model_loader import load_models
from .image_processor import process_image

from .stream_processor import (
    generate_stream,
    save_temp_video,
    get_video_path,
)


# ============================================================
# Load all YOLO models once at startup
# ============================================================

models = load_models()


# ============================================================
# Create FastAPI app
# ============================================================

app = FastAPI(
    title="YOLO Detection API",
    description=(
        "Upload an image or video and get "
        "YOLO detection results."
    ),
    version="1.0.0",
)


# ============================================================
# Serve static files
# ============================================================

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)


# ============================================================
# Jinja2 template engine
# ============================================================

templates = Jinja2Templates(
    directory="templates"
)


# ============================================================
# Home Page
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse
)
async def home(request: Request):
    """
    Render the main upload form page.
    """

    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


# ============================================================
# Object Detection Endpoint
# ============================================================

@app.post("/detect/")
async def detect(
    file: UploadFile = File(...),
    model_type: str = Query(
        "n",
        enum=["n", "s", "m"],
    ),
):
    """
    Detect objects in an uploaded image or video.

    Images:
        Returns annotated image as JPEG.

    Videos:
        Saves the video temporarily and returns
        a URL for the MJPEG detection stream.
    """

    # ========================================================
    # Read uploaded file
    # ========================================================

    file_bytes = await file.read()

    # ========================================================
    # Get filename safely
    # ========================================================

    filename = (
        file.filename or ""
    ).lower()

    # ========================================================
    # Select YOLO model
    # ========================================================

    model = models.get(
        model_type
    )

    if model is None:

        raise HTTPException(
            status_code=400,
            detail="Invalid model type.",
        )

    # ========================================================
    # IMAGE
    # ========================================================

    if filename.endswith(
        (
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".bmp",
        )
    ):

        try:

            result = process_image(
                file_bytes,
                model,
            )

        except Exception as e:

            print(
                "Image processing error:",
                e,
            )

            raise HTTPException(
                status_code=400,
                detail="Invalid image.",
            )

        # ----------------------------------------------------
        # Return annotated image
        # ----------------------------------------------------

        return StreamingResponse(
            io.BytesIO(result),
            media_type="image/jpeg",
        )

    # ========================================================
    # VIDEO
    # ========================================================

    elif filename.endswith(
        (
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".webm",
        )
    ):

        try:

            # Save video and get unique ID
            uid = save_temp_video(
                file_bytes
            )

        except Exception as e:

            print(
                "Video saving error:",
                e,
            )

            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not process "
                    "the uploaded video."
                ),
            )

        # ----------------------------------------------------
        # Return stream URL
        # ----------------------------------------------------

        return {
            "stream_url": (
                f"/video_stream/{uid}"
                f"?model_type={model_type}"
            )
        }

    # ========================================================
    # UNSUPPORTED FILE
    # ========================================================

    raise HTTPException(
        status_code=400,
        detail=(
            "Unsupported file type. "
            "Please upload an image or video."
        ),
    )


# ============================================================
# Video Streaming Endpoint
# ============================================================

@app.get("/video_stream/{uid}")
async def video_stream(
    uid: str,
    model_type: str = Query(
        "n",
        enum=["n", "s", "m"],
    ),
):
    """
    Stream annotated video frames as MJPEG.

    The stream performs:

        YOLO
          ↓
        ByteTrack
          ↓
        Color detection
          ↓
        MongoDB logging
          ↓
        MJPEG stream
    """

    # ========================================================
    # Select YOLO model
    # ========================================================

    model = models.get(
        model_type
    )

    if model is None:

        raise HTTPException(
            status_code=400,
            detail="Invalid model type.",
        )

    # ========================================================
    # Find uploaded video
    # ========================================================

    path = get_video_path(
        uid
    )

    if not path:

        raise HTTPException(
            status_code=404,
            detail="Video not found.",
        )

    # ========================================================
    # Generate and stream frames
    # ========================================================

    return StreamingResponse(
        generate_stream(
            path,
            model,
            uid,
        ),
        media_type=(
            "multipart/"
            "x-mixed-replace;"
            " boundary=frame"
        ),
    )
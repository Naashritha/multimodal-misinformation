import os
import tempfile

import pytesseract
from PIL import Image

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from google.adk.runners import InMemoryRunner
from google.genai import types

from agents.misinformation_agent.agent import root_agent


# --------------------------------------------------
# Environment
# --------------------------------------------------

load_dotenv(override=True)

if os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")


# --------------------------------------------------
# Tesseract OCR
# --------------------------------------------------

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# --------------------------------------------------
# FastAPI
# --------------------------------------------------

app = FastAPI(
    title="MMDetect API",
    description="Multimodal Misinformation Detection API",
    version="1.0.0"
)


# --------------------------------------------------
# CORS - React frontend
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Health
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "MMDetect API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# OCR ONLY
# --------------------------------------------------

@app.post("/ocr")
async def ocr_only(
    image: UploadFile = File(...)
):

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    temp_path = None

    try:

        image_bytes = await image.read()

        suffix = os.path.splitext(
            image.filename or ".jpg"
        )[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(image_bytes)
            temp_path = temp_file.name

        # Open image
        image_data = Image.open(temp_path).convert("RGB")

        # Extract text using Tesseract
        extracted_text = pytesseract.image_to_string(
            image_data
        ).strip()

        return {
            "status": "success",
            "ocr_text": extracted_text
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"OCR failed: {str(e)}"
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# --------------------------------------------------
# Full Multimodal Analysis
# --------------------------------------------------

@app.post("/analyze")
async def analyze(
    text: str = Form(""),
    image: UploadFile | None = File(None)
):

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    # Validate image only if one was uploaded
    if image is not None:

        if (
            not image.content_type
            or not image.content_type.startswith("image/")
        ):
            raise HTTPException(
                status_code=400,
                detail="Uploaded file must be an image."
            )

    temp_path = None

    try:

        # --------------------------------------------------
        # Save image only when an image is provided
        # --------------------------------------------------

        if image is not None:

            image_bytes = await image.read()

            suffix = os.path.splitext(
                image.filename or ".jpg"
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(image_bytes)
                temp_path = temp_file.name

        # --------------------------------------------------
        # Create ADK runner
        # --------------------------------------------------

        runner = InMemoryRunner(
            agent=root_agent,
            app_name="multimodal_misinformation"
        )

        user_id = "frontend_user"
        session_id = "frontend_session"

        await runner.session_service.create_session(
            app_name="multimodal_misinformation",
            user_id=user_id,
            session_id=session_id
        )

        # --------------------------------------------------
        # Build request depending on input type
        # --------------------------------------------------

        if temp_path:

            # Text + Image
            prompt = f"""
Analyze this multimodal post for misinformation.

Text:
{text}

Image path:
{temp_path}

Use the available analysis tools.
The image at the given path must be analyzed along with the text.
Call fact_verify with the original post text and set image_path to
the exact path shown above. Do not call fact_verify with text alone.
"""

        else:

            # Text only
            prompt = f"""
{text}

If the user is asking to verify a factual claim, use the
fact_verify tool for evidence-based fact verification.

Do not verify the claim using your own knowledge.
Clearly report the verification result.
"""

        # --------------------------------------------------
        # Create ADK message
        # --------------------------------------------------

        message = types.Content(
            role="user",
            parts=[
                types.Part(text=prompt)
            ]
        )

        # --------------------------------------------------
        # Run Root Agent
        # --------------------------------------------------

        result_text = ""

        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=message
        ):

            if event.content and event.content.parts:

                for part in event.content.parts:

                    if part.text:
                        result_text += part.text

        # --------------------------------------------------
        # Return result
        # --------------------------------------------------

        return {
            "status": "success",
            "result": result_text
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        # --------------------------------------------------
        # Delete temporary image
        # --------------------------------------------------

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
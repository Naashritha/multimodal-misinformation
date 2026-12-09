import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY is not set")

client = genai.Client(api_key=GOOGLE_API_KEY)


def explain_visual_context(text: str, image_path: str) -> dict:
    """Assess exact-event context using visible image evidence."""
    path = Path(image_path)
    if not path.is_file():
        return {
            "status": "error",
            "message": f"Image file does not exist: {path.name}",
        }

    mime_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(path.suffix.lower())
    if mime_type is None:
        return {
            "status": "error",
            "message": "Visual comparison supports JPEG, PNG, and WebP images.",
        }

    prompt = f"""
Assess whether the uploaded image is from the exact event claimed in this post:
{text}

Return ONLY JSON with exactly these keys:
{{"context_status":"IN-CONTEXT|OUT-OF-CONTEXT|UNCERTAIN","explanation":"..."}}

Rules:
- IN-CONTEXT requires evidence that connects this specific image to the exact
  event, including its claimed location/date when supplied.
- OUT-OF-CONTEXT requires evidence that this image belongs to a different event,
  or a clear contradiction between visible content and the caption.
- A general topic match (such as flood image + flood caption) is NOT enough to
  establish the exact event. If location, date, or event identity is not
  verifiable from the image itself, use UNCERTAIN.
- Never infer the photo's original date, source, or location from appearance alone.
- Give one concise reason in at most 35 words. State what is visibly shown and
  exactly which claim detail is confirmed, contradicted, or unverified.
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=path.read_bytes(),
                    mime_type=mime_type,
                ),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
    except Exception as error:
        return {
            "status": "error",
            "message": f"Visual comparison failed: {error}",
        }

    response_text = (response.text or "").strip()
    if not response_text:
        return {
            "status": "error",
            "message": "Visual comparison returned no result.",
        }

    if response_text.startswith("```"):
        response_text = response_text.removeprefix("```json").removeprefix("```")
        response_text = response_text.removesuffix("```").strip()

    try:
        result = json.loads(response_text)
    except json.JSONDecodeError as error:
        return {
            "status": "error",
            "message": f"Visual comparison returned invalid JSON: {error}",
        }

    context_status = str(result.get("context_status", "")).upper()
    if context_status not in {
        "IN-CONTEXT",
        "OUT-OF-CONTEXT",
        "UNCERTAIN",
    }:
        return {
            "status": "error",
            "message": "Visual comparison returned an invalid context status.",
        }

    explanation = " ".join(str(result.get("explanation", "")).split()).strip()
    if not explanation:
        return {
            "status": "error",
            "message": "Visual comparison returned no explanation.",
        }

    return {
        "status": "success",
        "context_status": context_status,
        "explanation": explanation,
    }

import os
import json

from dotenv import load_dotenv
from google import genai

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY is not set")

client = genai.Client(api_key=GOOGLE_API_KEY)


def extract_claims(text: str) -> dict:
    """
    Extract verifiable factual claims from user-provided text.
    """

    prompt = f"""
You are a claim extraction component in a fact verification system.

Analyze the following user text and identify factual claims that
can be verified using external sources.

USER TEXT:
{text}

Rules:

1. Extract only factual claims that can be checked against
   external evidence.

2. Split multiple factual claims into separate claims.

3. Ignore opinions, emotions, questions, personal preferences,
   and subjective statements.

4. A claim should be written as a complete, clear sentence.

5. Set "verifiable" to true only when the claim can reasonably
   be checked using external evidence.

6. Preserve any claim that the uploaded image depicts or belongs to
   a named film, event, or location as a complete image-to-entity
   relationship. Do not reduce it to a claim that the film or event
   exists or occurred.

7. If there are no verifiable factual claims, return an empty
   claims list.

Return ONLY valid JSON in exactly this format:

{{
    "claims": [
        {{
            "claim": "Factual claim here.",
            "verifiable": true
        }}
    ]
}}
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        result_text = response.text.strip()

        # Remove markdown code fences if Gemini adds them
        if result_text.startswith("```"):
            result_text = result_text.replace("```json", "")
            result_text = result_text.replace("```", "")
            result_text = result_text.strip()

        result = json.loads(result_text)

        return {
            "status": "success",
            "claims": result.get("claims", [])
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

import os
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY is not set")

client = genai.Client(api_key=GOOGLE_API_KEY)

_IMAGE_TERMS = {
    "image", "photo", "photograph", "picture", "still", "frame",
    "scene", "screenshot", "clip", "footage",
}
_RELATION_TERMS = {
    "from", "in", "at", "during", "depicts", "shows", "features",
    "taken", "captured", "shot", "filmed", "belongs",
}
_GENERIC_IMAGE_WORDS = {
    "image", "photo", "photograph", "picture", "still", "frame",
    "scene", "screenshot", "clip", "footage", "film", "movie",
    "event", "location", "place", "this", "that", "with", "from",
    "into", "during", "shows", "depicts", "features", "taken",
    "captured", "shot", "filmed", "there", "their", "people",
}


def _is_direct_image_attribution(
    quote: str,
    claim: str,
    image_description: str,
) -> bool:
    """Require quoted text to link the claimed subject to visible image details."""
    words = re.findall(r"\b[\w'-]+\b", quote.casefold())
    image_positions = [
        index for index, word in enumerate(words) if word in _IMAGE_TERMS
    ]
    relation_positions = [
        index for index, word in enumerate(words) if word in _RELATION_TERMS
    ]
    if not any(
        abs(image_position - relation_position) <= 6
        for image_position in image_positions
        for relation_position in relation_positions
    ):
        return False

    claim_terms = {
        word for word in re.findall(r"\b[\w'-]+\b", claim.casefold())
        if len(word) >= 3 and word not in _GENERIC_IMAGE_WORDS
    }
    image_terms = {
        word for word in re.findall(r"\b[\w'-]+\b", image_description.casefold())
        if len(word) >= 4 and word not in _GENERIC_IMAGE_WORDS
    }
    quote_terms = set(words)
    return bool(claim_terms & quote_terms) and bool(image_terms & quote_terms)


def describe_image_for_search(image_path: str) -> dict:
    """Describe visible image details for targeted evidence searches."""
    path = Path(image_path)
    if not path.is_file():
        return {
            "status": "error",
            "message": "The uploaded image could not be found for fact verification."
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
            "message": "Fact verification supports JPEG, PNG, and WebP images."
        }

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                (
                    "Describe only the visible subjects, actions, setting, "
                    "and distinctive details in this image to help search for "
                    "the same photo or scene. Do not guess its source, event, "
                    "date, or location."
                ),
                types.Part.from_bytes(
                    data=path.read_bytes(),
                    mime_type=mime_type,
                ),
            ],
        )
    except Exception as error:
        return {
            "status": "error",
            "message": f"Could not describe the uploaded image: {error}"
        }

    description = " ".join((response.text or "").split()).strip()
    if not description:
        return {
            "status": "error",
            "message": "Image description returned no result."
        }

    return {"status": "success", "description": description}


def verify_claim(
    claim: str,
    evidence: list,
    image_description: str = ""
) -> dict:
    """
    Verify a claim using retrieved evidence.

    Distinguishes direct contradiction from insufficient evidence.
    """

    evidence_text = ""

    for i, source in enumerate(evidence, start=1):
        evidence_text += f"""
SOURCE {i}
Title: {source.get("title", "")}
URL: {source.get("url", "")}
Priority: {source.get("source_priority", 1)}
Content:
{source.get("content", "")}
-------------------------
"""

    image_context = (
        f"""
UPLOADED IMAGE VISUAL DESCRIPTION (search context only; not provenance proof):
{image_description}

IMAGE-RELATIONSHIP REQUIREMENTS:
- The complete claim includes that this specific uploaded image depicts or
  belongs to the named film, event, or location.
- Return SUPPORTED only if reliable retrieved source evidence directly links
  this same image or clearly identifiable exact scene to that film, event, or
  location. General articles about the film/event, or evidence that it
  happened, are not enough.
- Return REFUTED only if reliable retrieved evidence directly identifies this
  same image/scene as something incompatible with the claim.
- If sources do not establish the image-to-claim relationship, return
  UNCERTAIN even when they support the film/event generally.
- For every source used to support or refute the image relationship, include
  its URL and a verbatim quote copied from that source's supplied title/content.
  The quote must explicitly identify the same image or clearly identifiable
  scene, include distinctive visible details matching the uploaded image
  description, and state its relationship to the claimed film/event/location.
  Do not use a general article about the subject as image-link evidence.
- Return an empty "image_link_evidence" list unless such a direct quote exists.
"""
        if image_description
        else ""
    )

    prompt = f"""
You are a careful evidence-based fact verification system.

Your task is to classify the given claim using ONLY the supplied
retrieved evidence.

The original claim must be preserved exactly.

VERDICT DEFINITIONS:

1. SUPPORTED:
Return SUPPORTED when the evidence directly establishes the
claim or provides facts consistent with the claim.

2. REFUTED:
Return REFUTED when the evidence directly contradicts the
claim's meaning.

A contradiction can be established through:
- An explicitly different entity type.
- An explicitly different identity.
- An incompatible date, number, location, or relationship.
- Evidence that directly establishes an alternative fact
  incompatible with the claim.

3. UNCERTAIN:
Return UNCERTAIN when the evidence does not establish whether
the claim is true or false.

IMPORTANT REASONING RULES:

1. ENTITY TYPE CHECKING:
Identify what type of entity the claim describes.

For example:
If a claim says a novel is a bar, and the evidence identifies
that same entity as a novel, this is a direct type contradiction.

2. IDENTITY CHECKING:
Check whether the people, organizations, films, books, and
other entities mentioned in the claim refer to the same entities
in the evidence.

Do not confuse an actor portraying a person with the person
being portrayed.

3. RELATIONSHIP CHECKING:
Check the relationship stated in the claim.

For example:
A film being about a person does not mean that the person
must be only a filmmaker or only an actor.

If evidence identifies someone as both a filmmaker and an actor,
do not treat those occupations as contradictory.

4. INSUFFICIENT EVIDENCE AND NON-EXCLUSIVITY:

Do not return REFUTED merely because the evidence does not
mention a person, property, relationship, or event.

Missing information is not proof of falsity.

IMPORTANT:
The existence of one title, occupation, identity, relationship,
or property does not automatically disprove another.

For example:
If evidence states that a person inherited the title
"Earl Spencer", this alone does not prove that the person
never held another academic or professional title.

Return REFUTED only when the supplied evidence establishes
a genuine incompatibility with the claim.

If the evidence establishes a related fact but does not
resolve the exact claim, return UNCERTAIN.

5. DIRECT CONTRADICTION:
If the evidence establishes a fact that is incompatible with
the claim, return REFUTED even if it does not use the exact
wording of the claim.

6. FIGURATIVE LANGUAGE:
Recognize proverbs, idioms, slogans, opinions, and figurative
expressions.

Do not interpret figurative expressions as literal scientific
claims unless the context clearly requires it.

7. ORIGINAL MEANING:
Do not rewrite, strengthen, weaken, or change the meaning
of the original claim.

8. EVIDENCE-ONLY VERIFICATION:
Do not use your own prior knowledge to establish a verdict.
Use only the supplied evidence.

9. CONFLICTING EVIDENCE:
If relevant evidence directly supports and contradicts the
claim without a clear resolution, return UNCERTAIN.

10. EXPLANATION:
Briefly explain which evidence supports, contradicts, or fails
to establish the claim.

{image_context}
CLAIM:
{claim}

RETRIEVED EVIDENCE:
{evidence_text}

Before deciding, internally check:

- What is the main subject of the claim?
- What property or relationship is being asserted?
- Does the evidence address that same subject and property?
- Does it support the claim, contradict it, or leave it unresolved?

Return ONLY valid JSON in exactly this format:

{{
    "verdict": "SUPPORTED",
    "confidence": 0.85,
    "evidence_relevant": true,
    "explanation": "Brief explanation based only on the supplied evidence.",
    "image_link_evidence": [
        {{"url": "source URL", "quote": "Verbatim direct image attribution"}}
    ]
}}

The verdict MUST be exactly one of:
SUPPORTED
REFUTED
UNCERTAIN

Confidence must be a number between 0 and 1.

If the evidence is unrelated or insufficient, return UNCERTAIN.
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        result_text = (response.text or "").strip()

        if result_text.startswith("```"):
            result_text = result_text.replace("```json", "")
            result_text = result_text.replace("```", "")
            result_text = result_text.strip()

        result = json.loads(result_text)

        verdict = result.get("verdict", "UNCERTAIN").upper()

        if verdict not in {
            "SUPPORTED",
            "REFUTED",
            "UNCERTAIN"
        }:
            verdict = "UNCERTAIN"

        confidence = result.get("confidence", 0.0)

        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0

        confidence = max(0.0, min(1.0, confidence))

        evidence_relevant = result.get(
            "evidence_relevant",
            False
        )

        if not isinstance(evidence_relevant, bool):
            evidence_relevant = False

        image_link_evidence = []
        raw_image_evidence = result.get("image_link_evidence", [])
        if isinstance(raw_image_evidence, list):
            evidence_by_url = {
                source.get("url", ""): source
                for source in evidence
                if source.get("url")
            }
            for citation in raw_image_evidence:
                if not isinstance(citation, dict):
                    continue
                url = citation.get("url", "")
                quote = citation.get("quote", "")
                source = evidence_by_url.get(url)
                if not source or not isinstance(quote, str):
                    continue

                source_text = " ".join(
                    f"{source.get('title', '')} {source.get('content', '')}".split()
                ).casefold()
                normalized_quote = " ".join(quote.split()).casefold()
                if (
                    len(normalized_quote) >= 30
                    and normalized_quote in source_text
                    and source.get("source_priority", 1) >= 4
                    and _is_direct_image_attribution(
                        quote,
                        claim,
                        image_description,
                    )
                ):
                    image_link_evidence.append({
                        "url": url,
                        "quote": " ".join(quote.split()),
                    })

        if not evidence_relevant:
            verdict = "UNCERTAIN"
            confidence = min(confidence, 0.5)

        explanation = str(result.get("explanation", "")).strip()
        if image_description and verdict in {"SUPPORTED", "REFUTED"} and not image_link_evidence:
            verdict = "UNCERTAIN"
            confidence = min(confidence, 0.5)

        if image_description and not image_link_evidence:
            explanation = " ".join(
                part for part in (
                    explanation,
                    "The retrieved sources do not directly link this specific "
                    "uploaded image to the claimed film, event, or location "
                    "using a verbatim citation from a reliable source; "
                    "general information about that subject cannot verify the "
                    "photo's origin."
                )
                if part
            )

        return {
            "status": "success",
            "claim": claim,
            "verdict": verdict,
            "confidence": confidence,
            "evidence_relevant": evidence_relevant,
            "image_link_evidence": image_link_evidence,
            "explanation": explanation
        }

    except Exception as e:
        return {
            "status": "error",
            "claim": claim,
            "message": str(e)
        }

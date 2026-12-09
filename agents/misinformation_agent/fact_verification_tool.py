from .claim_extraction import extract_claims
from .fact_search_tool import search_evidence
from .fact_verifier import describe_image_for_search, verify_claim

def fact_verify(text: str, image_path: str = "") -> dict:
    """
    Complete fact-verification pipeline.

    Flow:
    Text
      ↓
    Claim Extraction
      ↓
    Tavily Evidence Search
      ↓
    Source Filtering
      ↓
    Gemini Verification
    """

    # --------------------------------------------------
    # STEP 1: Extract factual claims
    # --------------------------------------------------

    image_description = ""
    image_description_error = ""
    if image_path:
        image_result = describe_image_for_search(image_path)
        if image_result["status"] == "success":
            image_description = image_result["description"]
        else:
            image_description_error = image_result.get(
                "message",
                "The uploaded image could not be analyzed."
            )

    extraction_result = extract_claims(text)

    if extraction_result["status"] != "success":
        return {
            "status": "error",
            "stage": "claim_extraction",
            "message": extraction_result.get("message", "Claim extraction failed")
        }

    claims = extraction_result.get("claims", [])

    # No factual claims found
    if not claims:
        return {
            "status": "success",
            "message": "No verifiable factual claim detected.",
            "claims": []
        }

    final_results = []

    # --------------------------------------------------
    # STEP 2: Process each claim
    # --------------------------------------------------

    for claim_data in claims:

        claim = claim_data.get("claim", "")
        verifiable = claim_data.get("verifiable", False)

        if not claim or not verifiable:
            continue

        if image_path and image_description_error:
            final_results.append({
                "claim": claim,
                "verdict": "UNCERTAIN",
                "confidence": 0.0,
                "explanation": (
                    f"{image_description_error} The written claim may be "
                    "verifiable, but its connection to the uploaded image "
                    "could not be checked."
                ),
                "sources": []
            })
            continue

        # ----------------------------------------------
        # STEP 3: Search for evidence using Tavily
        # ----------------------------------------------

        search_result = search_evidence(
            claim,
            image_description=image_description
        )

        if search_result["status"] != "success":
            final_results.append({
                "claim": claim,
                "verdict": "UNCERTAIN",
                "confidence": 0.0,
                "explanation": (
                    "Evidence retrieval failed, so the claim "
                    "could not be reliably verified."
                ),
                "sources": []
            })
            continue

        evidence = search_result.get("results", [])

        # ----------------------------------------------
        # STEP 4: Check whether sufficient evidence exists
        # ----------------------------------------------

        if not evidence:
            final_results.append({
                "claim": claim,
                "verdict": "UNCERTAIN",
                "confidence": 0.0,
                "explanation": (
                    "No reliable external evidence was found "
                    "for this claim."
                ),
                "sources": []
            })
            continue

        # ----------------------------------------------
        # STEP 5: Gemini verifies the claim
        # ----------------------------------------------

        verification_result = verify_claim(
            claim,
            evidence,
            image_description=image_description
        )

        if verification_result["status"] != "success":
            final_results.append({
                "claim": claim,
                "verdict": "UNCERTAIN",
                "confidence": 0.0,
                "explanation": (
                    "The available evidence could not be "
                    "reliably evaluated."
                ),
                "sources": evidence
            })
            continue

        # ----------------------------------------------
        # STEP 6: Store final result
        # ----------------------------------------------

        final_results.append({
            "claim": claim,
            "verdict": verification_result.get(
                "verdict",
                "UNCERTAIN"
            ),
            "confidence": verification_result.get(
                "confidence",
                0.0
            ),
            "explanation": verification_result.get(
                "explanation",
                ""
            ),
            "image_link_evidence": verification_result.get(
                "image_link_evidence",
                []
            ),
            "sources": evidence
        })

    return {
        "status": "success",
        "claims": final_results
    }
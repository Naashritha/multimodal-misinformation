import requests


FACT_CHECK_API_URL = (
    "https://factchecktools.googleapis.com/v1alpha1/claims:search"
)


def search_fact_checks(claim: str) -> dict:
    """
    Search Google's existing fact checks for a claim.
    """

    try:
        response = requests.get(
            FACT_CHECK_API_URL,
            params={
                "query": claim,
                "pageSize": 5
            },
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        claims = data.get("claims", [])

        results = []

        for item in claims:
            claim_text = item.get("text", "")

            for review in item.get("claimReview", []):
                results.append({
                    "claim": claim_text,
                    "publisher": review.get("publisher", {}).get("name", ""),
                    "title": review.get("title", ""),
                    "url": review.get("url", ""),
                    "rating": review.get("textualRating", ""),
                })

        return {
            "status": "success",
            "claim": claim,
            "found": len(results) > 0,
            "results": results
        }

    except Exception as e:
        return {
            "status": "error",
            "claim": claim,
            "message": str(e)
        }
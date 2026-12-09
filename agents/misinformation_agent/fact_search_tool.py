import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is not set in the .env file")

tavily_client = TavilyClient(api_key=TAVILY_API_KEY)


# Higher priority = more preferred
SOURCE_PRIORITY = {
    ".gov": 5,
    ".gov.in": 5,
    ".edu": 4,
    ".ac.in": 4,
}


TRUSTED_DOMAINS = {
    # International / major news
    "reuters.com": 5,
    "apnews.com": 5,
    "bbc.com": 5,
    "bbc.co.uk": 5,

    # Scientific / institutional
    "who.int": 5,
    "un.org": 5,
    "nasa.gov": 5,
    "isro.gov.in": 5,

    # Government / official
    "india.gov.in": 5,
    "mygov.in": 5,
    "pib.gov.in": 5,

    # Academic / reference
    "britannica.com": 4,
    "ebsco.com": 4,

    # Established fact-checking
    "snopes.com": 4,
    "politifact.com": 4,
    "factcheck.org": 4,
}


def get_domain(url: str) -> str:
    """Extract the domain from a URL."""
    try:
        domain = urlparse(url).netloc.lower()
        return domain.replace("www.", "")
    except Exception:
        return ""


def get_source_priority(url: str) -> int:
    """Assign a reliability priority to a source."""

    domain = get_domain(url)

    # Exact trusted-domain match
    if domain in TRUSTED_DOMAINS:
        return TRUSTED_DOMAINS[domain]

    # Check subdomains
    for trusted_domain, priority in TRUSTED_DOMAINS.items():
        if domain.endswith("." + trusted_domain):
            return priority

    # Government / educational domains
    if domain.endswith(".gov") or domain.endswith(".gov.in"):
        return 5

    if domain.endswith(".edu") or domain.endswith(".ac.in"):
        return 4

    # Other sources
    return 1


def search_evidence(claim: str, image_description: str = "") -> dict:
    """
    Search for evidence related to a factual claim and, when an image
    description is provided, search for sources linking that image to the claim.
    """

    try:
        results = []
        queries = [claim]
        if image_description:
            queries.append(
                f'"{claim}" exact image scene: {image_description}'
            )

        seen_urls = set()
        answer = ""
        for query in queries:
            response = tavily_client.search(
                query=query,
                search_depth="advanced",
                max_results=5,
                include_answer=True
            )
            if not answer:
                answer = response.get("answer", "")

            for result in response.get("results", []):
                url = result.get("url", "")
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                priority = get_source_priority(url)

                results.append({
                    "title": result.get("title", ""),
                    "url": url,
                    "content": result.get("content", ""),
                    "source_priority": priority,
                    "domain": get_domain(url),
                    "search_query": query
                })

        # Highest-priority sources first
        results.sort(
            key=lambda x: x["source_priority"],
            reverse=True
        )

        return {
            "status": "success",
            "claim": claim,
            "answer": answer,
            "results": results
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
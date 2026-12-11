import json
from io import BytesIO
from urllib.parse import urlparse, parse_qs
from urllib.error import HTTPError

import pytest

from movieshelf.tools.tmdb_review_tool import (
    TmdbReviewError,
    TmdbReviewTool,
)


def _fake_urlopen(payload, requests):
    def open_request(request, timeout, context=None):
        requests.append((request, timeout))
        return BytesIO(json.dumps(payload).encode("utf-8"))

    return open_request


def test_review_enrichment_uses_tmdb_id_and_caches_results(monkeypatch):
    requests = []
    payload = {
        "total_results": 42,
        "results": [
            {
                "id": f"review-{index}",
                "content": "The ensemble cast is terrific.",
                "author_details": {"rating": 8.5},
            }
            for index in range(5)
        ],
    }
    monkeypatch.setattr(
        "movieshelf.tools.tmdb_review_tool.urlopen",
        _fake_urlopen(payload, requests),
    )
    tool = TmdbReviewTool("test-access-token")

    enriched = tool.enrich_candidates([
        {"movieId": 1, "tmdbId": "123"},
        {"movieId": 2, "tmdbId": 123},
        {"movieId": 3, "tmdbId": "not-an-id"},
    ])

    assert len(requests) == 1
    request, timeout = requests[0]
    assert urlparse(request.full_url).path == "/3/movie/123/reviews"
    assert parse_qs(urlparse(request.full_url).query) == {
        "language": ["en-US"],
        "page": ["1"],
    }
    assert request.get_header("Authorization") == "Bearer test-access-token"
    assert timeout == 10.0
    assert enriched[0]["review_evidence"] == enriched[1]["review_evidence"]
    assert enriched[0]["review_evidence"]["total_review_count"] == 42
    assert enriched[0]["review_evidence"]["sampled_review_count"] == 5
    assert enriched[0]["review_evidence"]["reviews"][0] == {
        "excerpt": "The ensemble cast is terrific.",
        "url": "https://www.themoviedb.org/review/review-0",
        "rating": 8.5,
    }
    assert "review_evidence" not in enriched[2]


def test_review_enrichment_caps_the_sample_per_movie(monkeypatch):
    payload = {
        "total_results": 30,
        "results": [
            {
                "id": f"review-{index}",
                "content": f"Review text {index}",
                "author_details": {},
            }
            for index in range(20)
        ],
    }
    monkeypatch.setattr(
        "movieshelf.tools.tmdb_review_tool.urlopen",
        _fake_urlopen(payload, []),
    )
    enriched = TmdbReviewTool("test-access-token").enrich_candidates([
        {"movieId": 1, "tmdbId": "123"},
    ])

    evidence = enriched[0]["review_evidence"]
    assert evidence["total_review_count"] == 30
    assert evidence["sampled_review_count"] == 10
    assert len(evidence["reviews"]) == 10


def test_review_enrichment_truncates_long_review_text(monkeypatch):
    requests = []
    payload = {
        "total_results": 1,
        "results": [{
            "id": "review-1",
            "content": "x" * 1000,
            "author_details": {},
        }],
    }
    monkeypatch.setattr(
        "movieshelf.tools.tmdb_review_tool.urlopen",
        _fake_urlopen(payload, requests),
    )
    enriched = TmdbReviewTool("test-access-token").enrich_candidates([
        {"movieId": 1, "tmdbId": "123"},
    ])

    assert len(
        enriched[0]["review_evidence"]["reviews"][0]["excerpt"]
    ) == TmdbReviewTool.MAX_REVIEW_CHARACTERS


def test_invalid_tmdb_review_payload_raises(monkeypatch):
    monkeypatch.setattr(
        "movieshelf.tools.tmdb_review_tool.urlopen",
        _fake_urlopen({"results": []}, []),
    )

    with pytest.raises(TmdbReviewError, match="valid result metadata"):
        TmdbReviewTool("test-access-token").enrich_candidates([
            {"movieId": 1, "tmdbId": "123"},
        ])


def test_missing_tmdb_review_resource_does_not_abort_enrichment(monkeypatch):
    def raise_not_found(request, timeout, context=None):
        raise HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(
        "movieshelf.tools.tmdb_review_tool.urlopen",
        raise_not_found,
    )

    enriched = TmdbReviewTool("test-access-token").enrich_candidates([
        {"movieId": 1, "tmdbId": "123"},
    ])

    assert enriched == [{"movieId": 1, "tmdbId": "123"}]


def test_review_tool_requires_an_access_token():
    with pytest.raises(ValueError, match="access token"):
        TmdbReviewTool(" ")

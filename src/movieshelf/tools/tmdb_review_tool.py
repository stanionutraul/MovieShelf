import json
import logging
import math
import ssl
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import truststore


logger = logging.getLogger(__name__)


class TmdbReviewError(RuntimeError):
    """Raised when a TMDb review request fails or is malformed."""


class TmdbReviewTool:
    """Attach a small, attributed sample of TMDb user reviews."""

    API_ENDPOINT = "https://api.themoviedb.org/3/movie/"
    REVIEW_URL = "https://www.themoviedb.org/review/"
    USER_AGENT = (
        "MovieShelf/0.1 "
        "(https://github.com/stanionutraul/MovieShelf)"
    )
    MAX_REVIEWS_PER_MOVIE = 10
    MAX_REVIEW_CHARACTERS = 400

    def __init__(self, access_token: str, timeout: float = 10.0):
        if not isinstance(access_token, str) or not access_token.strip():
            raise ValueError("A TMDb API access token is required.")
        if timeout <= 0:
            raise ValueError("timeout must be positive.")

        self.access_token = access_token.strip()
        self.timeout = timeout
        self._ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self._cache: dict[str, dict[str, Any] | None] = {}

    @staticmethod
    def _normalize_tmdb_id(value: Any) -> str | None:
        if value is None or isinstance(value, bool):
            return None

        tmdb_id = str(value).strip()
        if not tmdb_id or tmdb_id.casefold() in {"0", "<na>", "nan"}:
            return None
        if not tmdb_id.isdigit() or len(tmdb_id) > 12:
            return None
        return str(int(tmdb_id))

    def enrich_candidates(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Attach review evidence without retaining it outside this process."""
        enriched = [dict(candidate) for candidate in candidates]
        tmdb_ids = {
            tmdb_id
            for candidate in enriched
            if (
                tmdb_id := self._normalize_tmdb_id(
                    candidate.get("tmdbId", candidate.get("tmdb_id"))
                )
            )
        }

        for tmdb_id in sorted(tmdb_ids - self._cache.keys()):
            self._cache[tmdb_id] = self._fetch_reviews(tmdb_id)

        for candidate in enriched:
            tmdb_id = self._normalize_tmdb_id(
                candidate.get("tmdbId", candidate.get("tmdb_id"))
            )
            review_evidence = self._cache.get(tmdb_id) if tmdb_id else None
            if review_evidence:
                candidate["review_evidence"] = review_evidence

        return enriched

    def _fetch_reviews(self, tmdb_id: str) -> dict[str, Any] | None:
        url = (
            self.API_ENDPOINT
            + tmdb_id
            + "/reviews?"
            + urlencode({"language": "en-US", "page": 1})
        )
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self.access_token}",
                "User-Agent": self.USER_AGENT,
            },
        )
        try:
            with urlopen(
                request,
                timeout=self.timeout,
                context=self._ssl_context,
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            if error.code == 404:
                logger.info(
                    "TMDb has no review resource for movie ID %s.",
                    tmdb_id,
                )
                return None
            logger.exception("TMDb review request failed with HTTP %s.", error.code)
            raise TmdbReviewError(
                f"TMDb review request failed with HTTP {error.code}."
            ) from error
        except (URLError, TimeoutError, OSError) as error:
            logger.exception("TMDb review request failed.")
            raise TmdbReviewError(
                f"TMDb review request failed: {error}."
            ) from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            logger.exception("TMDb returned invalid review JSON.")
            raise TmdbReviewError(
                "TMDb returned an invalid review response."
            ) from error

        if not isinstance(payload, dict):
            raise TmdbReviewError("TMDb returned an invalid review response.")

        total_results = payload.get("total_results")
        results = payload.get("results")
        if (
            not isinstance(total_results, int)
            or isinstance(total_results, bool)
            or total_results < 0
            or not isinstance(results, list)
        ):
            raise TmdbReviewError(
                "TMDb returned reviews without valid result metadata."
            )

        reviews = []
        for item in results:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            review_id = item.get("id")
            if (
                not isinstance(content, str)
                or not content.strip()
                or not isinstance(review_id, str)
                or not review_id.strip()
            ):
                continue

            review: dict[str, Any] = {
                "excerpt": content.strip()[:self.MAX_REVIEW_CHARACTERS],
                "url": self.REVIEW_URL + review_id,
            }
            author_details = item.get("author_details")
            rating = (
                author_details.get("rating")
                if isinstance(author_details, dict)
                else None
            )
            if (
                isinstance(rating, (int, float))
                and not isinstance(rating, bool)
                and math.isfinite(rating)
            ):
                review["rating"] = float(rating)
            reviews.append(review)
            if len(reviews) >= self.MAX_REVIEWS_PER_MOVIE:
                break

        if not reviews:
            return None

        return {
            "source": "TMDb user reviews",
            "total_review_count": total_results,
            "sampled_review_count": len(reviews),
            "reviews": reviews,
        }

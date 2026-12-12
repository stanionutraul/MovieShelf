import json
from types import SimpleNamespace

import pandas as pd

from movieshelf.agents.recommendation_agent import RecommendationAgent
from movieshelf.schemas.movie_request import MovieRequest
from movieshelf.schemas.recommendation_context import RecommendationContext
from movieshelf.schemas.user_taste import UserTasteContext


def _movie(
    movie_id,
    title=None,
    genres="Sci-Fi|Mystery",
    average_rating=4.0,
    rating_count=100,
):
    return {
        "movieId": movie_id,
        "title": title or f"Catalog Movie {movie_id} (2020)",
        "genres": genres,
        "average_rating": average_rating,
        "rating_count": rating_count,
        "weighted_rating": 5.0,
        "profile_text": "Must not be sent to Qwen.",
    }


class FakeCatalogTool:
    def __init__(
        self,
        query_results=None,
        details=None,
        search_results=None,
        catalog_tags=None,
    ):
        self.query_results = query_results or {}
        self.details = details or {}
        self.search_results = search_results or []
        self.tags = catalog_tags if catalog_tags is not None else pd.DataFrame(
            columns=["movieId", "tag", "tag_count"]
        )
        self.tag_queries = []
        self.tag_query_limits = []
        self.filter_calls = []
        self.search_calls = []

    def get_movies_by_tags(self, query, limit=20):
        self.tag_queries.append(query)
        self.tag_query_limits.append(limit)
        return self.query_results.get(query, [])

    def filter_movies(self, **kwargs):
        self.filter_calls.append(kwargs)
        return []

    def search_movies(self, **kwargs):
        self.search_calls.append(kwargs)
        return self.search_results

    def get_random_movies(self, limit=10):
        return []

    def get_movie_details(self, movie_id):
        return {
            **_movie(movie_id),
            "tags": self.details.get(movie_id, [
                {"tag": "secret agency", "tag_count": 5},
                {"tag": "unrelated user tag", "tag_count": 50},
            ]),
        }


class FakeLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []
        self.tools = []
        self.structured_prompts = []

    def chat_with_tools(self, messages, tools):
        self.messages.append([dict(message) for message in messages])
        self.tools.append(tools)
        return next(self.responses)

    def generate_structured(self, prompt, schema):
        self.structured_prompts.append(prompt)
        response = next(self.responses)
        return schema.model_validate_json(
            response.message.content
        ).model_dump()


class FakeSynopsisTool:
    def __init__(self, synopses=None):
        self.synopses = synopses or {}
        self.calls = []

    def enrich_candidates(self, candidates):
        self.calls.append([candidate["movieId"] for candidate in candidates])
        enriched = []
        for candidate in candidates:
            synopsis = self.synopses.get(candidate["movieId"])
            enriched.append({
                **candidate,
                **synopsis,
            } if synopsis else dict(candidate))
        return enriched


def _response(content, tool_calls=None):
    return SimpleNamespace(
        message=SimpleNamespace(
            content=content,
            tool_calls=tool_calls or [],
        )
    )


def _context(**request_values):
    values = {
        "intent_summary": (
            "Movies about secret agencies and supernatural anomalies"
        ),
        "required_criteria": [
            "secret agency",
            "supernatural anomalies",
        ],
        "requires_plot_evidence": True,
        "genres_include": ["science fiction"],
        "genres_exclude": ["horror"],
    }
    values.update(request_values)
    return RecommendationContext(movie_request=MovieRequest(**values))


def _final_response(
    movie_id=10,
    uncertainty="The plot is not verified.",
    evidence=None,
):
    return _response(json.dumps({
        "recommendations": [
            {
                "movieId": movie_id,
                "description": (
                    "A former prisoner tries to rebuild his life after "
                    "release. The story matches your request about "
                    "reintegration."
                ),
                "reason": "The catalog tags suggest a possible match.",
                "uncertainty": uncertainty,
                "evidence": evidence or [],
            }
        ]
    }))


def test_narrative_request_continues_without_a_qwen_tool_call():
    candidate = _movie(10)
    catalog = FakeCatalogTool({
        "secret agency": [candidate],
        "supernatural anomalies": [],
    })
    llm = FakeLLM([
        _response("I should call get_movies_by_tags, but did not."),
        _final_response(),
    ])
    agent = RecommendationAgent(catalog_tool=catalog, llm=llm)

    result = agent.run(_context())

    assert "Catalog Movie 10" in result
    assert len(llm.messages) == 1
    assert len(llm.structured_prompts) == 1
    assert catalog.tag_queries == [
        "secret agency",
        "supernatural anomalies",
        "science fiction",
    ]
    assert [tool["function"]["name"] for tool in llm.tools[0]] == [
        "search_movies",
        "filter_movies",
        "get_random_movies",
        "get_movies_by_tags",
        "get_movie_details",
    ]

def test_diagnostics_record_analysis_shortlist_and_final_selection():
    candidate = _movie(10)
    catalog = FakeCatalogTool({
        "secret agency": [candidate],
        "supernatural anomalies": [],
    })
    llm = FakeLLM([
        _response(""),
        _final_response(10),
    ])
    agent = RecommendationAgent(catalog_tool=catalog, llm=llm)
    agent.collect_diagnostics = True

    answer = agent.run(_context())

    assert "Catalog Movie 10" in answer
    assert agent.last_run_diagnostics["request_analysis"]["required_criteria"] == [
        "secret agency",
        "supernatural anomalies",
    ]
    assert [
        candidate["movieId"]
        for candidate in agent.last_run_diagnostics["initial_candidates"]
    ] == [10]
    assert agent.last_run_diagnostics["final_selected_movie_ids"] == [10]


def test_full_initial_candidate_pool_skips_unneeded_tool_chat():
    catalog = FakeCatalogTool({
        "secret agency": [_movie(movie_id) for movie_id in range(1, 9)],
    })
    llm = FakeLLM([_final_response(1)])
    agent = RecommendationAgent(catalog_tool=catalog, llm=llm)

    result = agent.run(_context())

    assert "Catalog Movie 1" in result
    assert llm.messages == []
    assert len(llm.structured_prompts) == 1


def test_payload_contains_only_relevant_limited_movielens_tags():
    candidate = _movie(10)
    catalog = FakeCatalogTool(
        {"secret agency": [candidate], "supernatural anomalies": []},
        details={
            10: [
                {
                    "tag": f"secret agency clue {count}",
                    "tag_count": count,
                }
                for count in range(1, 7)
            ] + [{"tag": "unrelated user tag", "tag_count": 50}]
        },
    )
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    candidates = agent._initial_retrieval(_context())
    payload = json.loads(agent._build_user_message(_context(), candidates))
    payload_candidate = payload["initial_catalog_candidates"][0]

    assert len(payload_candidate["tags"]) == agent.MAX_TAGS_PER_CANDIDATE
    assert [tag["tag_count"] for tag in payload_candidate["tags"]] == [
        6, 5, 4, 3, 2,
    ]
    assert all(
        "unrelated" not in tag["tag"]
        for tag in payload_candidate["tags"]
    )
    assert "profile_text" not in payload_candidate
    assert "weighted_rating" not in payload_candidate
    assert "not verified" in payload["catalog_evidence_note"]


def test_payload_preserves_the_original_user_request():
    original_request = (
        "It's 3AM and I want a cozy movie that feels new and different."
    )
    context = _context()
    context.original_request = original_request
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    payload = json.loads(agent._build_user_message(context, []))

    assert payload["recommendation_context"]["original_request"] == (
        original_request
    )


def test_narrative_candidate_selection_excludes_unindexed_tag_matches():
    indexed_movie = _movie(2)
    unindexed_movie = _movie(1)
    catalog = FakeCatalogTool()
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
    )

    candidates = agent._select_balanced_candidates(
        [("cozy vibe", [unindexed_movie, indexed_movie])],
        RecommendationContext(movie_request=MovieRequest(
            intent_summary="A cozy vibe.",
            required_criteria=["cozy vibe"],
        )),
        allowed_movie_ids={2},
    )

    assert [candidate["movieId"] for candidate in candidates] == [2]


def test_mood_and_genre_requests_do_not_require_imported_plot_records():
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="Find a cozy film.",
            preferred_criteria=["cozy atmosphere"],
        ),
    )

    assert not RecommendationAgent._requires_narrative_uncertainty(context)


def test_explicit_plot_evidence_requests_remain_limited_to_verified_plots():
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="A story about a small-time bank robbery.",
            required_criteria=["a small-time bank robbery"],
            requires_plot_evidence=True,
        ),
    )

    assert RecommendationAgent._requires_narrative_uncertainty(context)


def test_taste_profile_is_included_as_a_personalization_signal():
    taste = UserTasteContext(
        preferred_genres=["Drama"],
        less_preferred_genres=["Horror"],
        taste_summary="Genres rated highly: Drama.",
        review_examples=[
            {
                "title": "Example Film",
                "rating": 5,
                "review": "Quiet, thoughtful and emotionally grounded.",
            },
        ],
        rated_movie_examples=[
            {
                "title": "Another Film",
                "rating": 5,
                "genres": ["Drama", "Mystery"],
            },
        ],
    )
    context = RecommendationContext(
        movie_request=MovieRequest(intent_summary="Find a thoughtful film."),
        taste_context=taste,
    )
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    payload = json.loads(agent._build_user_message(context, []))

    assert payload["recommendation_context"]["taste_context"][
        "preferred_genres"
    ] == ["Drama"]
    assert payload["recommendation_context"]["taste_context"][
        "review_examples"
    ][0]["review"] == "Quiet, thoughtful and emotionally grounded."
    assert payload["recommendation_context"]["taste_context"][
        "rated_movie_examples"
    ][0] == {
        "title": "Another Film",
        "rating": 5.0,
        "genres": ["Drama", "Mystery"],
    }
    assert "personalize" in payload["instructions"]
    assert "Request relevance is primary" in payload["instructions"]
    assert "equally weighted signals" not in payload["instructions"]


def test_taste_only_request_retrieves_movies_from_preferred_genres():
    class TasteCatalog(FakeCatalogTool):
        def filter_movies(self, **kwargs):
            self.filter_calls.append(kwargs)
            return [_movie(20, genres="Drama|Romance")]

    catalog = TasteCatalog()
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
    )
    context = RecommendationContext(
        taste_context=UserTasteContext(
            watched_movie_ids=[10],
            preferred_genres=["Drama", "Romance"],
            less_preferred_genres=["Horror"],
        ),
    )

    candidates = agent._initial_retrieval(context)

    assert [candidate["movieId"] for candidate in candidates] == [20]
    assert catalog.filter_calls[0] == {
        "include_genres": ["Drama", "Romance"],
        "genre_match": "any",
        "limit": agent.INITIAL_CANDIDATE_LIMIT,
    }


def test_distinct_synthetic_profiles_give_model_distinct_rating_examples():
    class EmptyCatalog(FakeCatalogTool):
        pass

    catalog = EmptyCatalog()
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
    )
    request_context = _context(
        required_criteria=[],
        preferred_criteria=[],
        narrative_mechanisms=[],
        examples_interpretation=[],
        genres_include=[],
        genres_exclude=[],
    )
    drama_profile = UserTasteContext(
        preferred_genres=["Drama", "Romance"],
        rated_movie_examples=[
            {
                "title": "Amelie",
                "rating": 5,
                "genres": ["Comedy", "Romance"],
            },
            {
                "title": "Portrait of a Lady on Fire",
                "rating": 4.5,
                "genres": ["Drama", "Romance"],
            },
        ],
    )
    musical_profile = UserTasteContext(
        preferred_genres=["Comedy", "Musical"],
        rated_movie_examples=[
            {
                "title": "Cats",
                "rating": 5,
                "genres": ["Comedy", "Musical"],
            },
            {
                "title": "Another Musical",
                "rating": 4.5,
                "genres": ["Musical"],
            },
        ],
    )

    drama_prompt = json.loads(agent._build_user_message(
        request_context.model_copy(update={"taste_context": drama_profile}),
        [],
    ))
    musical_prompt = json.loads(agent._build_user_message(
        request_context.model_copy(update={"taste_context": musical_profile}),
        [],
    ))
    drama_taste = drama_prompt["recommendation_context"]["taste_context"]
    musical_taste = musical_prompt["recommendation_context"]["taste_context"]

    assert drama_taste["preferred_genres"] == ["Drama", "Romance"]
    assert musical_taste["preferred_genres"] == ["Comedy", "Musical"]
    assert drama_taste["rated_movie_examples"][0]["title"] == "Amelie"
    assert musical_taste["rated_movie_examples"][0]["title"] == "Cats"


def test_taste_genre_preferences_rank_candidates_with_equal_relevance():
    catalog = FakeCatalogTool({
        "thoughtful": [
            _movie(10, genres="Drama"),
            _movie(11, genres="Adventure"),
            _movie(12, genres="Horror"),
            {
                **_movie(13, genres="Horror"),
                "matched_queries": ["thoughtful", "psychological"],
            },
        ],
    })
    context = _context(
        required_criteria=["thoughtful"],
        preferred_criteria=[],
        narrative_mechanisms=[],
        examples_interpretation=[],
        genres_include=[],
        genres_exclude=[],
    )
    context.taste_context = UserTasteContext(
        genre_rating_summary=[
            {
                "genre": "Drama",
                "average_rating": 4.8,
                "rated_movie_count": 10,
            },
            {
                "genre": "Horror",
                "average_rating": 1.5,
                "rated_movie_count": 8,
            },
        ],
    )
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
    )

    candidates = agent._initial_retrieval(context)

    assert [candidate["movieId"] for candidate in candidates] == [
        10,
        12,
        13,
        11,
    ]
    assert candidates[0]["taste_genre_match"]["average_rating"] == 4.8
    assert candidates[1]["taste_genre_match"]["average_rating"] == 1.5
    assert candidates[2]["taste_genre_match"]["average_rating"] == 1.5


def test_personalization_scores_candidates_without_precomputed_relevance():
    taste = UserTasteContext(
        genre_rating_summary=[
            {
                "genre": "Sci-Fi",
                "average_rating": 4.5,
                "rated_movie_count": 5,
            },
        ],
    )
    candidates = [
        {
            **_movie(1),
            "matched_queries": ["disturbing"],
        },
        {
            **_movie(2),
            "matched_queries": ["psychologically intense"],
        },
    ]

    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )
    ranked = agent._personalize_candidates(
        candidates,
        taste,
    )

    assert [candidate["movieId"] for candidate in ranked] == [2, 1]


def test_catalog_quality_softly_breaks_equal_relevance_ties():
    candidates = [
        {
            **_movie(1, rating_count=1),
            "weighted_rating": 3.54,
            "request_relevance_score": 0.02,
        },
        {
            **_movie(2, rating_count=50000),
            "weighted_rating": 4.1,
            "request_relevance_score": 0.02,
        },
    ]
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    ranked = agent._personalize_candidates(candidates, None)

    assert [candidate["movieId"] for candidate in ranked] == [2, 1]


def test_hybrid_ranker_exposes_request_taste_quality_and_fusion_scores():
    taste = UserTasteContext(
        tag_rating_summary=[
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 5,
            },
        ],
    )
    candidate = {
        **_movie(1, rating_count=2_000),
        "weighted_rating": 4.2,
        "request_relevance_score": 0.81,
    }
    catalog = FakeCatalogTool(catalog_tags=pd.DataFrame([
        {"movieId": 1, "tag": "warm", "tag_count": 3},
    ]))
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    ranked = agent._personalize_candidates([candidate], taste)

    components = ranked[0]["ranking_components"]
    assert components["request_relevance"] == {
        "score": 0.81,
        "rank": 1,
    }
    assert components["letterboxd_taste"] == {
        "score": 4.8,
        "rank": 1,
    }
    assert components["catalog_quality"] == {
        "weighted_rating": 4.2,
        "rating_count": 2_000,
        "rank": 1,
    }
    assert ranked[0]["hybrid_personalization_score"] == round(
        1 / 61 + 1 / 61,
        6,
    )


def test_weak_low_confidence_rating_cannot_be_promoted_by_taste_alone():
    taste = UserTasteContext(
        tag_rating_summary=[
            {"tag": "bollywood", "average_rating": 5.0, "rated_movie_count": 5},
            {"tag": "classic", "average_rating": 4.0, "rated_movie_count": 5},
            {"tag": "romance", "average_rating": 3.5, "rated_movie_count": 5},
        ],
    )
    candidates = [
        {
            **_movie(
                1,
                title="Low-Rated Film (2008)",
                average_rating=1.6,
                rating_count=10,
            ),
            "weighted_rating": 3.52,
            "request_relevance_score": 0.03,
        },
        {
            **_movie(
                2,
                title="Well-Rated Film (2008)",
                average_rating=4.2,
                rating_count=50000,
            ),
            "weighted_rating": 4.15,
            "request_relevance_score": 0.03,
        },
        {
            **_movie(
                3,
                title="Middle-Rated Film (2008)",
                average_rating=3.9,
                rating_count=1000,
            ),
            "weighted_rating": 3.85,
            "request_relevance_score": 0.03,
        },
    ]
    catalog = FakeCatalogTool(catalog_tags=pd.DataFrame([
        {"movieId": 1, "tag": "bollywood", "tag_count": 1},
        {"movieId": 2, "tag": "classic", "tag_count": 1},
        {"movieId": 3, "tag": "romance", "tag_count": 1},
    ]))
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    ranked = agent._personalize_candidates(candidates, taste)

    assert [candidate["movieId"] for candidate in ranked] == [2, 1, 3]


def test_request_relevance_precedes_taste_and_taste_breaks_relevance_ties():
    taste = UserTasteContext(
        tag_rating_summary=[
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 8,
            },
            {
                "tag": "gentle",
                "average_rating": 3.8,
                "rated_movie_count": 5,
            },
            {
                "tag": "bleak",
                "average_rating": 1.5,
                "rated_movie_count": 6,
            },
        ],
    )
    candidates = [
        {
            **_movie(1),
            "request_relevance_score": 0.03,
        },
        {
            **_movie(2),
            "request_relevance_score": 0.02,
        },
        {
            **_movie(3),
            "request_relevance_score": 0.02,
        },
    ]
    catalog_tags = pd.DataFrame([
        {"movieId": 1, "tag": "bleak", "tag_count": 2},
        {"movieId": 2, "tag": "gentle", "tag_count": 2},
        {"movieId": 3, "tag": "warm", "tag_count": 2},
    ])
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(catalog_tags=catalog_tags),
        llm=FakeLLM([]),
    )

    ranked = agent._personalize_candidates(candidates, taste)

    assert [candidate["movieId"] for candidate in ranked] == [1, 3, 2]
    taste_scores = {
        candidate["movieId"]: candidate["taste_match_score"]
        for candidate in ranked
    }
    assert taste_scores[1] < taste_scores[2] < taste_scores[3]


def test_letterboxd_can_reorder_semantically_comparable_candidates():
    taste = UserTasteContext(
        tag_rating_summary=[
            {
                "tag": "bleak",
                "average_rating": 1.5,
                "rated_movie_count": 8,
            },
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 8,
            },
            {
                "tag": "favorite",
                "average_rating": 5.0,
                "rated_movie_count": 8,
            },
        ],
    )
    candidates = [
        {**_movie(1), "request_relevance_score": 0.8044},
        {**_movie(2), "request_relevance_score": 0.8043},
        {**_movie(3), "request_relevance_score": 0.75},
    ]
    catalog_tags = pd.DataFrame([
        {"movieId": 1, "tag": "bleak", "tag_count": 2},
        {"movieId": 2, "tag": "warm", "tag_count": 2},
        {"movieId": 3, "tag": "favorite", "tag_count": 2},
    ])
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(catalog_tags=catalog_tags),
        llm=FakeLLM([]),
    )

    ranked = agent._personalize_candidates(candidates, taste)

    assert [candidate["movieId"] for candidate in ranked] == [2, 1, 3]


def test_letterboxd_personalizes_semantic_candidates_without_tag_matches():
    catalog = FakeCatalogTool()
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))
    candidates = [
        {
            **_movie(1, genres="Drama"),
            "semantic_score": 0.8054,
        },
        {
            **_movie(2, genres="Comedy"),
            "semantic_score": 0.8053,
        },
    ]
    request = MovieRequest(intent_summary="Find a good movie.")
    taste = UserTasteContext(
        genre_rating_summary=[
            {
                "genre": "Drama",
                "average_rating": 2.0,
                "rated_movie_count": 20,
            },
            {
                "genre": "Comedy",
                "average_rating": 4.8,
                "rated_movie_count": 20,
            },
        ],
    )

    generic = agent._select_balanced_candidates(
        [],
        RecommendationContext(movie_request=request),
        seed_candidates=candidates,
    )
    personalized = agent._select_balanced_candidates(
        [],
        RecommendationContext(
            movie_request=request,
            taste_context=taste,
        ),
        seed_candidates=candidates,
    )

    assert [candidate["movieId"] for candidate in generic] == [1, 2]
    assert [candidate["movieId"] for candidate in personalized] == [2, 1]


def test_taste_changes_order_for_candidates_with_equal_tag_relevance():
    query_results = [(
        "steals the show",
        [_movie(1), _movie(2)],
    )]
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="A side character steals the show.",
            required_criteria=["A scene-stealing supporting character."],
        ),
    )
    catalog = FakeCatalogTool(
        catalog_tags=pd.DataFrame([
            {"movieId": 1, "tag": "bleak", "tag_count": 1},
            {"movieId": 2, "tag": "warm", "tag_count": 1},
        ]),
    )
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    generic_order = agent._select_balanced_candidates(
        query_results,
        context,
        seed_candidates=[_movie(1), _movie(2)],
    )
    personalized_order = agent._select_balanced_candidates(
        query_results,
        context.model_copy(update={
            "taste_context": UserTasteContext(
                tag_rating_summary=[
                    {
                        "tag": "bleak",
                        "average_rating": 1.5,
                        "rated_movie_count": 8,
                    },
                    {
                        "tag": "warm",
                        "average_rating": 4.8,
                        "rated_movie_count": 8,
                    },
                ],
            ),
        }),
        seed_candidates=[_movie(1), _movie(2)],
    )

    assert [candidate["movieId"] for candidate in generic_order] == [1, 2]
    assert [candidate["movieId"] for candidate in personalized_order] == [
        2,
        1,
    ]
    assert (
        personalized_order[0]["request_relevance_score"]
        == personalized_order[1]["request_relevance_score"]
    )


def test_semantic_retrieval_score_is_preserved_when_personalizing():
    taste = UserTasteContext(
        tag_rating_summary=[
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 8,
            },
        ],
    )
    catalog = FakeCatalogTool(
        catalog_tags=pd.DataFrame([
            {"movieId": 2, "tag": "warm", "tag_count": 2},
        ]),
    )
    candidates = [
        {**_movie(1), "retrieval_score": 0.9},
        {**_movie(2), "retrieval_score": 0.8},
    ]
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    ranked = agent._personalize_candidates(candidates, taste)

    assert [candidate["movieId"] for candidate in ranked] == [1, 2]


def test_letterboxd_only_candidate_pool_excludes_watched_movies():
    taste = UserTasteContext(
        watched_movie_ids=[1],
        tag_rating_summary=[
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 3,
            },
        ],
    )
    catalog = FakeCatalogTool(
        catalog_tags=pd.DataFrame([
            {"movieId": 1, "tag": "warm", "tag_count": 3},
            {"movieId": 2, "tag": "warm", "tag_count": 2},
            {"movieId": 3, "tag": "unrelated", "tag_count": 2},
        ]),
    )
    catalog.movies = pd.DataFrame([
        _movie(1),
        _movie(2),
        _movie(3),
    ])
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))
    context = RecommendationContext(taste_context=taste)

    candidates = agent._letterboxd_candidate_pool(context)

    assert [candidate["movieId"] for candidate in candidates] == [2]
    assert candidates[0]["taste_tag_matches"] == ["warm"]


def test_letterboxd_only_candidates_do_not_expand_a_text_retrieval_pool():
    taste = UserTasteContext(
        tag_rating_summary=[
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 8,
            },
        ],
    )
    request_candidates = [
        {
            **_movie(movie_id),
            "semantic_rank": rank,
            "request_relevance_score": 1 / (60 + rank),
        }
        for rank, movie_id in enumerate(range(1, 10), start=1)
    ]
    taste_candidate = {
        **_movie(20),
        "taste_match_score": 4.8,
        "taste_tag_matches": ["warm"],
    }
    catalog = FakeCatalogTool(
        catalog_tags=pd.DataFrame([
            {"movieId": 20, "tag": "warm", "tag_count": 2},
        ]),
    )
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))
    agent.collect_diagnostics = True

    candidates = agent._select_balanced_candidates(
        [],
        RecommendationContext(
            movie_request=MovieRequest(
                intent_summary="A cozy and comforting movie.",
                preferred_criteria=["cozy", "comforting"],
            ),
            taste_context=taste,
        ),
        seed_candidates=request_candidates,
        taste_candidates=[taste_candidate],
    )

    assert 20 not in [candidate["movieId"] for candidate in candidates]
    assert len(candidates) == agent.INITIAL_CANDIDATE_LIMIT
    pool = agent.last_run_diagnostics["retrieval_pool"]
    assert pool["request_candidate_count"] == 9
    assert pool["letterboxd_candidate_count"] == 1
    assert pool["letterboxd_only_candidate_count"] == 1



def test_letterboxd_only_candidates_do_not_expand_a_request_pool():
    taste = UserTasteContext(
        tag_rating_summary=[
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 8,
            },
        ],
    )
    request_candidates = [
        {
            **_movie(movie_id),
            "semantic_rank": rank,
            "request_relevance_score": 1 / (60 + rank),
        }
        for rank, movie_id in enumerate([1, 2], start=1)
    ]
    taste_candidates = [
        {
            **_movie(22),
            "taste_match_score": 4.6,
            "taste_tag_matches": ["warm"],
        },
        {
            **_movie(20),
            "taste_match_score": 4.8,
            "taste_tag_matches": ["warm"],
        },
        {
            **_movie(21),
            "taste_match_score": 4.7,
            "taste_tag_matches": ["warm"],
        },
    ]

    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    selected = agent._select_balanced_candidates(
        [],
        RecommendationContext(
            movie_request=MovieRequest(
                intent_summary="A cozy and comforting movie.",
                preferred_criteria=["cozy", "comforting"],
            ),
            taste_context=taste,
        ),
        seed_candidates=request_candidates,
        taste_candidates=taste_candidates,
    )

    assert [candidate["movieId"] for candidate in selected] == [1, 2]


def test_letterboxd_personalizes_semantic_candidates_using_tag_evidence():
    taste = UserTasteContext(
        tag_rating_summary=[
            {
                "tag": "warm",
                "average_rating": 4.8,
                "rated_movie_count": 8,
            },
        ],
    )
    candidate = _movie(1)
    catalog = FakeCatalogTool(
        catalog_tags=pd.DataFrame([
            {"movieId": 1, "tag": "warm", "tag_count": 4},
        ]),
    )
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    selected = agent._select_balanced_candidates(
        [],
        RecommendationContext(
            movie_request=MovieRequest(
                intent_summary="A cozy and comforting movie.",
                preferred_criteria=["cozy", "comforting"],
            ),
            taste_context=taste,
        ),
        seed_candidates=[{
            **candidate,
            "semantic_rank": 1,
        }],
        taste_candidates=[{
            **candidate,
            "taste_match_score": 4.8,
            "taste_tag_matches": ["warm"],
        }],
    )

    assert [movie["movieId"] for movie in selected] == [1]
    assert selected[0]["taste_match_score"] == 4.8
    assert selected[0]["taste_tag_matches"] == ["warm"]


def test_multiple_tag_searches_prioritize_cross_query_matches():
    shared_candidate = _movie(50)
    query_results = {
        "secret agency": [
            *[_movie(movie_id) for movie_id in range(1, 9)],
            shared_candidate,
        ],
        "supernatural anomalies": [
            *[_movie(movie_id) for movie_id in range(9, 17)],
            shared_candidate,
        ],
    }
    catalog = FakeCatalogTool(query_results)
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))
    context = _context(genres_include=[])

    candidates = agent._initial_retrieval(context)

    assert catalog.tag_queries == [
        "secret agency",
        "supernatural anomalies",
    ]
    assert catalog.tag_query_limits == [
        agent.INITIAL_CANDIDATE_LIMIT * agent.TAG_SEARCH_RESULT_MULTIPLIER,
    ] * 2
    assert [candidate["movieId"] for candidate in candidates] == [50]
    assert candidates[0]["required_criteria_coverage"]["score"] == 1.0


def test_multi_concept_match_beats_a_single_weak_tag_match():
    context = _context(
        narrative_mechanisms=[],
        required_criteria=[
            "foreshadowing",
            "psychologically intense",
            "shocking twists",
        ],
        preferred_criteria=[],
        intent_summary=(
            "A dark, psychologically intense movie with an unpredictable "
            "twist that leaves a lasting impression."
        ),
    )
    prestige = _movie(100, title="The Prestige (2006)")
    query_results = {
        "foreshadowing": [
            _movie(1, title="Avengers: Infinity War (2018)"),
        ],
        "psychologically intense": [
            *[_movie(movie_id) for movie_id in range(10, 18)],
            prestige,
        ],
        "shocking twists": [
            *[_movie(movie_id) for movie_id in range(20, 28)],
            prestige,
        ],
    }
    catalog = FakeCatalogTool(query_results)
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    candidates = agent._initial_retrieval(context)

    assert candidates[0]["title"] == "The Prestige (2006)"
    assert candidates[0]["matched_queries"] == [
        "psychologically intense",
        "shocking twists",
    ]
    assert all(
        candidate["title"] != "Avengers: Infinity War (2018)"
        for candidate in candidates
    )


def test_lexical_relevance_beats_an_incidental_tag_match():
    context = _context(
        narrative_mechanisms=[],
        required_criteria=["cozy movie"],
        preferred_criteria=[],
    )
    lexical_match = {
        **_movie(99, title="Comforting Film (2020)"),
        "retrieval_score": 0.2,
    }
    incidental_tag_match = _movie(1, title="Unrelated Film (2020)")
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool({
            "light-hearted": [incidental_tag_match],
        }),
        llm=FakeLLM([]),
    )

    candidates = agent._select_balanced_candidates(
        [("light-hearted", [incidental_tag_match])],
        context,
        seed_candidates=[lexical_match],
    )

    assert candidates[0]["movieId"] == 99


def test_catalog_search_ignores_unavailable_metadata_and_unseen_wording():
    request = MovieRequest(
        intent_summary=(
            "User wants a new movie with a cozy vibe available on major "
            "platforms with English subtitles."
        ),
        required_criteria=["new movie", "English subtitles available"],
        preferred_criteria=["cozy vibe"],
    )

    query = RecommendationAgent._catalog_search_query(request)

    assert "cozy" in query
    assert "platform" not in query
    assert "subtitles" not in query
    assert "new" not in query
    assert "different" not in query


def test_catalog_search_uses_both_intent_summary_and_preferences():
    request = MovieRequest(
        intent_summary=(
            "A warm, low-effort movie like Love Actually for a cozy evening."
        ),
        preferred_criteria=["lighthearted", "comforting"],
        examples_interpretation=[
            {
                "movie_title": "The Holiday",
                "sentiment": "liked",
                "explanation": "A positive example.",
            },
            {
                "movie_title": "Love Actually",
                "sentiment": "disliked",
                "explanation": "A negative counterexample.",
            },
        ],
    )

    query = RecommendationAgent._catalog_search_query(request)

    assert "warm" in query
    assert "low-effort" in query
    assert "lighthearted" in query
    assert "comforting" in query
    assert "Holiday" in query
    assert "Love" not in query


def test_catalog_search_preserves_relations_between_request_concepts():
    request = MovieRequest(
        intent_summary=(
            "The protagonist has an invisible sidekick or guide who gives "
            "advice, warnings, and directions."
        ),
        required_criteria=[
            "The sidekick is not visible or audible to other characters.",
        ],
        preferred_criteria=["The entity may be a hologram or imaginary."],
    )

    query = RecommendationAgent._catalog_search_query(request)

    assert "invisible sidekick or guide" in query
    assert "not visible or audible" in query
    assert "hologram or imaginary" in query


def test_required_christmas_search_can_retrieve_explicit_match():
    christmas_movie = _movie(
        1,
        title="Christmas Film (2020)",
        genres="Comedy|Romance",
    )
    catalog = FakeCatalogTool({"christmas": [christmas_movie]})
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="Find a cozy Christmas movie.",
        required_criteria=["cozy Christmas setting"],
    ))

    candidates = agent._initial_retrieval(context)

    assert "christmas" in catalog.tag_queries
    assert [candidate["movieId"] for candidate in candidates] == [1]


def test_required_tag_match_outranks_a_soft_preference_tag_match():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="Find a cozy Christmas movie.",
        required_criteria=["Christmas setting"],
        preferred_criteria=["feel-good"],
    ))
    christmas_movie = _movie(
        1,
        title="Christmas Film (2020)",
        genres="Comedy|Romance",
        average_rating=3.0,
    )
    feel_good_movie = _movie(
        2,
        title="Feel-Good Film (2020)",
        genres="Drama",
        average_rating=5.0,
    )
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    candidates = agent._select_balanced_candidates(
        [
            ("Christmas", [christmas_movie]),
            ("feel-good", [feel_good_movie]),
        ],
        context,
        seed_candidates=[feel_good_movie],
    )

    assert [candidate["movieId"] for candidate in candidates] == [1]
    assert candidates[0]["required_criteria_coverage"]["score"] == 1.0


def test_all_supported_required_criteria_are_covered_before_final_ranking():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A cozy Christmas movie.",
        required_criteria=["cozy atmosphere", "Christmas setting"],
    ))
    candidates = [
        {
            **_movie(1),
            "tags": [{"tag": "warm"}],
        },
        {
            **_movie(2),
            "tags": [{"tag": "warm"}, {"tag": "Christmas"}],
        },
    ]
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    eligible = agent._prioritize_complete_required_criteria(
        candidates,
        context,
    )

    assert [candidate["movieId"] for candidate in eligible] == [2]
    assert eligible[0]["required_criteria_coverage"] == {
        "matched": {
            "cozy atmosphere": "warm",
            "Christmas setting": "Christmas",
        },
        "missing": [],
        "score": 1.0,
        "required_score": 1.0,
        "viewing_experience_score": 0.0,
    }


def test_compound_required_criteria_need_evidence_for_each_concept():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="Find a cozy Christmas movie.",
        required_criteria=["cozy Christmas setting"],
    ))
    candidates = [
        {
            **_movie(1),
            "tags": [{"tag": "warm"}],
        },
        {
            **_movie(2),
            "tags": [{"tag": "christmas"}],
        },
        {
            **_movie(3),
            "tags": [{"tag": "warm"}, {"tag": "christmas"}],
        },
    ]
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    eligible = agent._prioritize_complete_required_criteria(
        candidates,
        context,
    )

    assert [candidate["movieId"] for candidate in eligible] == [3]
    assert eligible[0]["required_criteria_coverage"] == {
        "matched": {"cozy Christmas setting": "warm + christmas"},
        "missing": [],
        "score": 1.0,
        "required_score": 1.0,
        "viewing_experience_score": 0.0,
    }


def test_required_criteria_outweigh_optional_viewing_experience_matches():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A cozy Christmas movie.",
        required_criteria=["cozy Christmas setting"],
        viewing_experience={"tone": ["lighthearted"]},
    ))
    candidates = [
        {
            **_movie(1),
            "tags": [{"tag": "heartwarming"}, {"tag": "christmas"}],
        },
        {
            **_movie(2),
            "tags": [{"tag": "feel-good"}],
        },
    ]
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    eligible = agent._prioritize_complete_required_criteria(
        candidates,
        context,
    )

    assert [candidate["movieId"] for candidate in eligible] == [1]
    assert eligible[0]["required_criteria_coverage"]["required_score"] == 1.0


def test_viewing_experience_facets_are_not_dropped_from_coverage():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A cozy, lighthearted, low-effort movie.",
        required_criteria=[
            "cozy atmosphere",
            "comforting emotional effect",
            "low mental effort",
        ],
        viewing_experience={
            "atmosphere": ["cozy"],
            "tone": ["lighthearted"],
            "mental_effort": "low",
        },
    ))
    candidates = [
        {
            **_movie(1),
            "tags": [
                {"tag": "warm"},
                {"tag": "heartwarming"},
                {"tag": "easy viewing"},
            ],
        },
        {
            **_movie(2),
            "tags": [
                {"tag": "warm"},
                {"tag": "heartwarming"},
                {"tag": "easy viewing"},
                {"tag": "feel-good"},
            ],
        },
    ]
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    eligible = agent._prioritize_complete_required_criteria(
        candidates,
        context,
    )

    assert [candidate["movieId"] for candidate in eligible] == [2]
    assert eligible[0]["required_criteria_coverage"]["score"] == 1.0


def test_partial_coverage_drops_candidates_with_weaker_evidence():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A cozy movie.",
        required_criteria=["cozy atmosphere", "low mental effort"],
    ))
    candidates = [
        {
            **_movie(1),
            "tags": [{"tag": "warm"}],
        },
        {
            **_movie(2),
            "tags": [],
        },
    ]
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    eligible = agent._prioritize_complete_required_criteria(
        candidates,
        context,
    )

    assert [candidate["movieId"] for candidate in eligible] == [1]
    assert eligible[0]["required_criteria_coverage"]["score"] == 0.5


def test_search_query_is_not_itself_evidence_for_required_criteria():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A cozy movie.",
        required_criteria=["cozy atmosphere"],
    ))
    candidate = {
        **_movie(1),
        "matched_queries": ["warm"],
        "tags": [],
    }
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    eligible = agent._prioritize_complete_required_criteria(
        [candidate],
        context,
    )

    assert eligible[0]["required_criteria_coverage"]["matched"] == {}
    assert eligible[0]["required_criteria_coverage"]["score"] == 0.0


def test_negative_required_language_is_not_treated_as_positive_tag_evidence():
    assert not RecommendationAgent._query_supports_required_criterion(
        "saccharine",
        "genuinely good quality (not formulaic or saccharine)",
    )


def test_rated_example_movies_are_excluded_without_a_profile():
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="Find movies like the liked example.",
            examples_interpretation=[
                {
                    "movie_title": "The Holiday",
                    "sentiment": "liked",
                    "explanation": "The user enjoyed this example.",
                },
                {
                    "movie_title": "Love Actually",
                    "sentiment": "disliked",
                    "explanation": "The user explicitly hated it.",
                },
            ],
        ),
    )
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    assert not agent._matches_explicit_filters(
        _movie(1, title="Love Actually (2003)"),
        context,
    )
    assert not agent._matches_explicit_filters(
        _movie(2, title="Holiday, The (2006)"),
        context,
    )
    assert agent._matches_explicit_filters(
        _movie(3, title="Different Movie (2006)"),
        context,
    )


def test_unparsed_catalog_title_mentions_are_still_excluded():
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )
    context = RecommendationContext(
        original_request=(
            "Eternal Sunshine was good, but more interesting than romantic."
        ),
        movie_request=MovieRequest(
            intent_summary="Find subtle romance movies.",
        ),
    )

    assert not agent._matches_explicit_filters(
        _movie(
            1,
            title="Eternal Sunshine of the Spotless Mind (2004)",
        ),
        context,
    )
    assert agent._matches_explicit_filters(
        _movie(2, title="Sunshine (2007)"),
        context,
    )


def test_search_candidates_apply_hard_year_and_genre_constraints():
    class FakeSearchEngine:
        def search(self, query, n):
            assert "comedy" in query.casefold()
            return pd.DataFrame([
                {"movieId": 1, "final_score": 0.8},
                {"movieId": 2, "final_score": 0.7},
                {"movieId": 3, "final_score": 0.6},
            ])

    catalog = FakeCatalogTool()
    catalog.movies = pd.DataFrame([
        _movie(1, title="Funny Film (1988)", genres="Comedy|Drama"),
        _movie(2, title="Funny Film (1994)", genres="Comedy|Drama"),
        _movie(3, title="Funny Film (1987)", genres="Horror"),
    ])
    request = MovieRequest(
        intent_summary="Comedy films from the 1980s.",
        genres_include=["Comedy"],
        release_year_from=1980,
        release_year_to=1989,
    )
    context = RecommendationContext(movie_request=request)
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
        search_engine=FakeSearchEngine(),
    )

    candidates = agent._search_catalog_candidates(request, context)

    assert [candidate["movieId"] for candidate in candidates] == [1]
    assert candidates[0]["retrieval_score"] == 0.8


def test_search_candidates_use_semantic_relevance_not_rating_adjusted_score():
    class SemanticSearchEngine:
        def search(self, query, n):
            return pd.DataFrame([
                {
                    "movieId": 1,
                    "semantic_score": 0.61,
                    "final_score": 0.82,
                },
            ])

    catalog = FakeCatalogTool()
    catalog.movies = pd.DataFrame([_movie(1)])
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
        search_engine=SemanticSearchEngine(),
    )

    candidates = agent._search_catalog_candidates(
        MovieRequest(intent_summary="A comforting story."),
        RecommendationContext(movie_request=MovieRequest(
            intent_summary="A comforting story.",
        )),
    )

    assert candidates[0]["retrieval_score"] == 0.61


def test_search_candidates_oversample_before_excluding_watched_movies():
    class SemanticSearchEngine:
        requested_limit = None

        def search(self, query, n):
            self.requested_limit = n
            return pd.DataFrame([
                {"movieId": movie_id, "semantic_score": 1 - movie_id / 1000}
                for movie_id in range(1, n + 1)
            ])

    watched_movie_ids = list(range(1, 102))
    taste = UserTasteContext(watched_movie_ids=watched_movie_ids)
    request = MovieRequest(intent_summary="Romance movies.")
    context = RecommendationContext(
        movie_request=request,
        taste_context=taste,
    )
    catalog = FakeCatalogTool()
    catalog.movies = pd.DataFrame([
        _movie(movie_id)
        for movie_id in range(1, 110)
    ])
    search_engine = SemanticSearchEngine()
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
        search_engine=search_engine,
    )

    candidates = agent._search_catalog_candidates(request, context)

    assert search_engine.requested_limit == 109
    assert [candidate["movieId"] for candidate in candidates] == list(
        range(102, 110)
    )


def test_narrative_requests_search_a_broader_pool_before_plot_filtering():
    class SemanticSearchEngine:
        requested_limit = None

        def search(self, query, n):
            self.requested_limit = n
            return pd.DataFrame([
                {"movieId": 1, "semantic_score": 0.61},
            ])

    catalog = FakeCatalogTool()
    catalog.movies = pd.DataFrame([_movie(1)])
    search_engine = SemanticSearchEngine()
    request = MovieRequest(
        intent_summary="A protagonist meets an imaginary guide.",
        required_criteria=["The protagonist meets an imaginary guide."],
        requires_plot_evidence=True,
    )
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=FakeLLM([]),
        search_engine=search_engine,
    )

    agent._search_catalog_candidates(
        request,
        RecommendationContext(movie_request=request),
    )

    assert (
        search_engine.requested_limit
        == agent.NARRATIVE_RETRIEVAL_CANDIDATE_LIMIT
    )


def test_final_validation_rejects_recommendations_outside_requested_decade():
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="Comedy films from the 1980s.",
            release_year_from=1980,
            release_year_to=1989,
        ),
    )
    candidates = {
        1: _movie(1, title="Funny Film (1988)", genres="Comedy"),
        2: _movie(2, title="Funny Film (1994)", genres="Comedy"),
    }
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    result = agent._render_validated_recommendations(
        [{"movieId": 2, "description": "A comedy."}],
        candidates,
        context,
    )

    assert "Funny Film (1994)" not in result
    assert "Nu am putut valida" in result


def test_final_render_preserves_personalized_candidate_order():
    candidates = {
        1: {
            **_movie(1, title="Higher-ranked Film (2000)"),
            "personalized_rank": 1,
        },
        2: {
            **_movie(2, title="Lower-ranked Film (2001)"),
            "personalized_rank": 2,
        },
    }
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    result = agent._render_validated_recommendations(
        [
            {"movieId": 2, "description": "Second."},
            {"movieId": 1, "description": "First."},
        ],
        candidates,
        RecommendationContext(),
    )

    assert result.index("Higher-ranked Film") < result.index(
        "Lower-ranked Film"
    )


def test_narrative_phrases_expand_to_catalog_tag_vocabulary():
    request = MovieRequest(
        intent_summary="A psychological film with shocking, unpredictable twists.",
        narrative_mechanisms=[
            "recontextualization",
            "hidden information available to attentive viewers",
        ],
        required_criteria=["psychologically intense"],
        preferred_criteria=[
            "unpredictable narratives",
            "shocking twists",
            "ambiguous endings",
        ],
    )

    queries = RecommendationAgent._tag_search_queries(request)

    assert "psychological" in queries
    assert "plot twist" in queries
    assert "mindfuck" in queries
    assert "unpredictable" in queries
    assert "twist" in queries
    assert "ambiguous" in queries


def test_side_character_spotlight_expands_to_catalog_tag_vocabulary():
    request = MovieRequest(
        intent_summary=(
            "A memorable supporting character draws attention away from "
            "the protagonist."
        ),
        required_criteria=[
            "A memorable supporting character or performance that "
            "overshadows the protagonist."
        ],
        requires_plot_evidence=True,
    )

    queries = RecommendationAgent._tag_search_queries(
        request,
        "Movies where a side character steals the whole thing? You know "
        "when a side character is so good you kind of stop caring about "
        "the main guy?",
    )

    assert "supporting characters" in queries
    assert "memorable characters" in queries
    assert "steals the show" in queries


def test_wholesome_side_character_preference_does_not_trigger_spotlight_search():
    request_text = (
        "Cosy Christmas films with positive messages and wholesome side "
        "characters; full-on Hallmark movies are too cloying."
    )
    request = MovieRequest(
        intent_summary="Find cosy Christmas movies with positive messages.",
        preferred_criteria=["wholesome side characters"],
    )
    context = RecommendationContext(
        original_request=request_text,
        movie_request=request,
    )

    queries = RecommendationAgent._tag_search_queries(
        request,
        request_text,
    )

    assert not RecommendationAgent._is_side_character_spotlight_request(
        context
    )
    assert "steals the show" not in queries
    assert "supporting characters" in queries


def test_original_mood_request_expands_catalog_tag_searches():
    request = MovieRequest(
        intent_summary="User wants a movie to improve their mood.",
        preferred_criteria=["lighten_mood"],
    )

    queries = RecommendationAgent._tag_search_queries(
        request,
        "I want to watch a movie to destress and lighten my mood.",
    )

    assert "heartwarming" in queries
    assert "feel-good" in queries
    assert "lighthearted" in queries
    assert "warm" in queries


def test_vampire_request_searches_subject_and_predatory_evidence_not_foreshadowing():
    request = MovieRequest(
        intent_summary=(
            "User seeks movies featuring vampires that are unrefined, direct, "
            "and predatory in their behavior, avoiding traditional vampire "
            "tropes of elegance and social graces."
        ),
        narrative_mechanisms=["foreshadowing"],
        required_criteria=[
            "vampires exhibit predatory behavior without social refinement",
        ],
        preferred_criteria=[
            "vampires avoid traditional vampire tropes like politeness",
        ],
    )

    queries = RecommendationAgent._tag_search_queries(request)

    assert "vampire" in queries
    assert "blood" in queries
    assert "foreshadowing" not in queries


def test_tag_search_does_not_reduce_narrative_criteria_to_single_words():
    request = MovieRequest(
        intent_summary=(
            "The protagonist has an invisible sidekick who gives advice."
        ),
        required_criteria=[
            "The protagonist has an invisible sidekick or guide.",
            "The sidekick is not visible or audible to other characters.",
        ],
        preferred_criteria=[
            "The sidekick gives exposition, moral support, and plot information.",
            "The entity may be a hologram, magical, or imaginary.",
        ],
    )

    queries = RecommendationAgent._tag_search_queries(request)

    assert any("invisible sidekick" in query for query in queries)
    assert "moral support" in queries
    assert "plot information" in queries
    assert not {
        "guide",
        "moral",
        "information",
        "others",
    }.intersection(queries)


def test_vampire_candidates_matching_subject_and_style_beat_unrelated_tag_hits():
    request = MovieRequest(
        intent_summary=(
            "Movies featuring vampires that hunt people in a direct, "
            "predatory way."
        ),
        required_criteria=["vampires that hunt people"],
    )
    target = _movie(30, title="30 Days of Night (2007)")
    catalog = FakeCatalogTool({
        "vampire": [
            *[
                _movie(movie_id, title=f"Elegant Vampire Film {movie_id}")
                for movie_id in range(1, 18)
            ],
            target,
        ],
        "blood": [target],
    })
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))
    context = RecommendationContext(movie_request=request)

    candidates = agent._initial_retrieval(context)

    assert candidates[0]["title"] == "30 Days of Night (2007)"
    assert candidates[0]["matched_queries"] == ["vampire", "blood"]


def test_explicit_genres_are_included_in_tag_retrieval():
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="Animated films",
            genres_include=["Animation"],
        )
    )
    catalog = FakeCatalogTool({
        "Animation": [_movie(1, genres="Animation|Children")],
    })
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    candidates = agent._initial_retrieval(context)

    assert catalog.tag_queries == ["Animation"]
    assert [candidate["movieId"] for candidate in candidates] == [1]


def test_duplicate_candidates_are_deduplicated_and_keep_all_matching_queries():
    first = _movie(10)
    catalog = FakeCatalogTool({
        "secret agency": [first, _movie(11)],
        "supernatural anomalies": [first, _movie(12)],
    })
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    candidates = agent._initial_retrieval(_context())
    candidate = next(item for item in candidates if item["movieId"] == 10)

    assert len({item["movieId"] for item in candidates}) == len(candidates)
    assert candidate["matched_queries"] == [
        "secret agency",
        "supernatural anomalies",
    ]


def test_explicit_numeric_and_year_filters_are_applied():
    context = _context(
        required_criteria=[],
        preferred_criteria=[],
        narrative_mechanisms=[],
    )
    context.filters = {
        "minimum_rating_count": 50,
        "minimum_rating": 3.5,
        "release_year_from": 2010,
        "release_year_to": 2020,
    }
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    assert agent._matches_explicit_filters(_movie(1), context)
    assert not agent._matches_explicit_filters(
        _movie(2, title="Old Movie (2009)"),
        context,
    )
    assert not agent._matches_explicit_filters(
        _movie(3, average_rating=3.0),
        context,
    )
    assert not agent._matches_explicit_filters(
        _movie(4, rating_count=10),
        context,
    )

def test_recommendations_require_a_minimum_rating_count_and_quality_score():
    context = _context()
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    assert agent._matches_explicit_filters(
        _movie(1, rating_count=100),
        context,
    )
    assert not agent._matches_explicit_filters(
        _movie(2, rating_count=9),
        context,
    )
    assert not agent._matches_explicit_filters(
        {
            **_movie(3, rating_count=1000),
            "weighted_rating": 3.49,
        },
        context,
    )
    assert not agent._matches_explicit_filters(
        {
            **_movie(4, rating_count=1000),
            "weighted_rating": None,
        },
        context,
    )


def test_included_and_excluded_genres_are_enforced():
    context = _context(genres_include=["Sci-Fi", "Mystery"])
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    assert agent._matches_explicit_filters(_movie(1), context)
    assert not agent._matches_explicit_filters(
        _movie(2, genres="Horror|Mystery"),
        context,
    )
    assert agent._matches_explicit_filters(
        _movie(3, genres="Mystery"),
        context,
    )


def test_all_genre_match_requires_every_included_genre():
    context = _context(genres_include=["Sci-Fi", "Mystery"])
    context.movie_request.genres_match = "all"
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    assert agent._matches_explicit_filters(
        _movie(1, genres="Sci-Fi|Mystery"),
        context,
    )
    assert not agent._matches_explicit_filters(
        _movie(2, genres="Mystery"),
        context,
    )


def test_explicit_genre_filter_mode_overrides_analyzed_mode():
    context = _context(genres_include=["Sci-Fi", "Mystery"])
    context.movie_request.genres_match = "all"
    context.filters["genre_match"] = "any"
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    assert agent._matches_explicit_filters(
        _movie(1, genres="Mystery"),
        context,
    )


def test_watched_movies_do_not_use_candidate_slots():
    context = _context(
        required_criteria=["secret agency"],
        narrative_mechanisms=[],
    )
    context.taste_context = UserTasteContext(watched_movie_ids=list(range(1, 9)))
    catalog = FakeCatalogTool({
        "secret agency": [_movie(movie_id) for movie_id in range(1, 10)],
    })
    agent = RecommendationAgent(catalog_tool=catalog, llm=FakeLLM([]))

    candidates = agent._initial_retrieval(context)

    assert [candidate["movieId"] for candidate in candidates] == [9]


def test_title_exclusions_are_applied_without_treating_narrative_as_title():
    context = _context(
        required_criteria=[],
        preferred_criteria=[],
        narrative_mechanisms=[],
        exclude=["Catalog Movie 1", "avoid graphic violence"],
    )
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    assert not agent._matches_explicit_filters(_movie(1), context)
    assert agent._matches_explicit_filters(_movie(2), context)


def test_no_candidates_never_produce_a_model_invented_movie():
    catalog = FakeCatalogTool({
        "secret agency": [],
        "supernatural anomalies": [],
    })
    llm = FakeLLM([_response("No tool call."), _final_response(999)])
    agent = RecommendationAgent(catalog_tool=catalog, llm=llm)

    result = agent.run(_context())

    assert "Nu am găsit candidați" in result
    assert "Catalog Movie 999" not in result
    assert llm.messages == []
    assert llm.structured_prompts == []


def test_unknown_movie_ids_and_model_titles_are_not_accepted():
    catalog = FakeCatalogTool({
        "secret agency": [_movie(10)],
        "supernatural anomalies": [],
    })
    llm = FakeLLM([
        _response("No tool call."),
        _response(json.dumps({
            "recommendations": [
                {
                    "movieId": 999,
                    "title": "Invented Movie",
                    "reason": "A made-up result.",
                    "uncertainty": "Unknown.",
                },
                {
                    "movieId": 10,
                    "title": "Invented Movie",
                    "reason": "A possible match.",
                    "uncertainty": "The plot is not verified.",
                },
            ]
        })),
    ])
    agent = RecommendationAgent(catalog_tool=catalog, llm=llm)

    result = agent.run(_context())

    assert "Catalog Movie 10" in result
    assert "Invented Movie" not in result
    assert "A made-up result" not in result
    assert "A possible match" not in result
    assert len(llm.structured_prompts) == 1


def test_narrative_recommendations_always_show_catalog_limitations():
    catalog = FakeCatalogTool({
        "secret agency": [_movie(10)],
        "supernatural anomalies": [],
    })
    llm = FakeLLM([
        _response("No tool call."),
        _final_response(10, uncertainty=""),
    ])
    agent = RecommendationAgent(catalog_tool=catalog, llm=llm)

    result = agent.run(_context())

    assert "Catalog Movie 10" in result
    assert "Candidați posibili" in result
    assert "Nu pot confirma criteriile narative" in result


def test_spotlight_request_uses_direct_user_tag_evidence_without_a_synopsis():
    catalog = FakeCatalogTool(
        query_results={
            "steals the show": [
                _movie(1, title="Thor (2011)", genres="Action|Adventure"),
            ],
            "supporting characters": [
                _movie(2, title="Generic Supporting Film (2010)"),
            ],
        },
        details={
            1: [{"tag": "Loki steals the show", "tag_count": 5}],
            2: [{"tag": "supporting characters", "tag_count": 1}],
        },
    )
    request_text = (
        "Movies where a side character steals the whole thing? You know "
        "when a side character is so good you kind of stop caring about "
        "the main guy?"
    )
    context = RecommendationContext(
        original_request=request_text,
        movie_request=MovieRequest(
            intent_summary=(
                "Find movies where a memorable supporting character draws "
                "attention away from the protagonist."
            ),
            required_criteria=[
                "A memorable supporting character or performance that "
                "overshadows the protagonist."
            ],
            requires_plot_evidence=False,
        ),
    )
    llm = FakeLLM([
        _response("No tool call."),
        _final_response(1),
    ])
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=llm,
        synopsis_tool=FakeSynopsisTool(),
    )

    result = agent.run(context)

    assert "Thor (2011)" in result
    assert "Loki steals the show" in result
    assert "Generic Supporting Film" not in result
    assert not llm.messages
    assert not llm.structured_prompts


def test_narrative_requests_use_only_candidates_with_verified_synopses():
    catalog = FakeCatalogTool({
        "secret agency": [_movie(10), _movie(11)],
        "supernatural anomalies": [],
    })
    synopsis = {
        "plot_summary": (
            "A former prisoner who worked for a secret agency returns to "
            "investigate supernatural anomalies and rebuild his life after "
            "release."
        ),
        "narrative_source": {
            "title": "Example film",
            "url": "https://en.wikipedia.org/wiki/Example_film",
            "revision_url": (
                "https://en.wikipedia.org/wiki/Example_film?oldid=123"
            ),
            "license_url": (
                "https://creativecommons.org/licenses/by-sa/4.0/deed.en"
            ),
        },
    }
    synopsis_tool = FakeSynopsisTool({10: synopsis})
    llm = FakeLLM([
        _response("No tool call."),
        _final_response(
            10,
            evidence=[
                {
                    "criterion": "secret agency",
                    "quote": "worked for a secret agency",
                },
                {
                    "criterion": "supernatural anomalies",
                    "quote": "investigate supernatural anomalies",
                },
            ],
        ),
    ])
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=llm,
        synopsis_tool=synopsis_tool,
    )

    result = agent.run(_context())

    assert "Catalog Movie 10" in result
    assert "Catalog Movie 11" not in result
    assert "reintegration" in result
    assert "CC BY-SA 4.0" in result
    assert "oldid=123" in result
    final_payload = json.loads(llm.structured_prompts[-1])
    assert final_payload["validated_catalog_candidates"][0][
        "plot_summary"
    ] == synopsis["plot_summary"]
    assert "narrative_source" not in json.dumps(final_payload)


def test_required_subjective_criteria_need_matching_review_quotes():
    criterion = "every actor gives an amazing performance"
    second_criterion = "strong ensemble acting"
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="Exceptional ensemble acting.",
            required_criteria=[criterion, second_criterion],
            requires_review_evidence=True,
        ),
    )
    candidate = {
        **_movie(10),
        "review_evidence": {
            "total_review_count": 12,
            "sampled_review_count": 3,
            "reviews": [
                {
                    "excerpt": "Every actor gives an amazing performance.",
                    "url": "https://www.themoviedb.org/review/1",
                },
                {
                    "excerpt": "The whole cast delivers outstanding work.",
                    "url": "https://www.themoviedb.org/review/2",
                },
                {
                    "excerpt": "A terrific performance from every member.",
                    "url": "https://www.themoviedb.org/review/3",
                },
            ],
        },
    }
    valid_response = _response(json.dumps({
        "recommendations": [
            {
                "movieId": 10,
                "review_evidence": [
                    {
                        "criterion": criterion,
                        "quote": "Every actor gives an amazing performance",
                    },
                    {
                        "criterion": criterion,
                        "quote": "The whole cast delivers outstanding work",
                    },
                    {
                        "criterion": second_criterion,
                        "quote": "A terrific performance from every member",
                    },
                ],
            },
        ],
    }))
    valid_llm = FakeLLM([valid_response])
    valid_agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=valid_llm,
    )
    valid_result = valid_agent._generate_final_answer(
        context,
        {10: candidate},
    )

    invalid_response = _response(json.dumps({
        "recommendations": [
            {
                "movieId": 10,
                "review_evidence": [
                    {
                        "criterion": criterion,
                        "quote": "A compelling and moving film",
                    },
                ],
            },
        ],
    }))
    invalid_agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([invalid_response]),
    )
    invalid_result = invalid_agent._generate_final_answer(
        context,
        {10: candidate},
    )

    insufficient_response = _response(json.dumps({
        "recommendations": [
            {
                "movieId": 10,
                "review_evidence": [
                    {
                        "criterion": criterion,
                        "quote": "Every actor gives an amazing performance",
                    },
                ],
            },
        ],
    }))
    insufficient_agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([insufficient_response]),
    )
    insufficient_result = insufficient_agent._generate_final_answer(
        context,
        {10: candidate},
    )

    assert "Catalog Movie 10" in valid_result
    assert "Nu am găsit recomandări cu dovezi din review-uri" in invalid_result
    assert "Nu am găsit recomandări cu dovezi din review-uri" in insufficient_result
    valid_prompt = json.loads(valid_llm.structured_prompts[0])
    assert "one review_evidence entry for each criterion" in (
        valid_prompt["instructions"]
    )
    prompt_reviews = valid_prompt["validated_catalog_candidates"][0][
        "review_evidence"
    ]["reviews"]
    assert len(prompt_reviews) == 2
    assert prompt_reviews[0]["excerpt"] == (
        candidate["review_evidence"]["reviews"][0]["excerpt"][:220]
    )


def test_one_available_review_can_support_a_subjective_criterion():
    criterion = "subtle romance"
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A subtle romance.",
        review_criteria=[criterion],
        requires_review_evidence=True,
    ))
    candidate = {
        "review_evidence": {
            "reviews": [
                {
                    "excerpt": "A subtle romance with natural chemistry.",
                    "url": "https://www.themoviedb.org/review/1",
                },
            ],
        },
    }

    assert RecommendationAgent._has_required_review_evidence(
        {
            "review_evidence": [{
                "criterion": criterion,
                "quote": "A subtle romance with natural chemistry",
            }],
        },
        candidate,
        context,
    )


def test_review_prompt_selects_window_matching_subjective_criterion():
    excerpt = (
        "A film full of action, atmosphere, and memorable scenery. " * 5
        + "Its subtle romance grows through quiet, genuine exchanges."
    )
    candidate = {
        "review_evidence": {
            "reviews": [{
                "excerpt": excerpt,
                "url": "https://www.themoviedb.org/review/1",
            }],
        },
    }

    record = RecommendationAgent._final_candidate_prompt_record(
        candidate,
        max_review_excerpts=1,
        review_criteria=["subtle romance"],
    )
    prompt_excerpt = record["review_evidence"]["reviews"][0]["excerpt"]

    assert len(prompt_excerpt) <= (
        RecommendationAgent.MAX_FINAL_REVIEW_CHARACTERS
    )
    assert "subtle romance" in prompt_excerpt


def test_review_prompt_budget_scales_to_number_of_criteria():
    criteria = [
        "subtle romance",
        "non-gimmicky storytelling",
        "nuanced character dynamics",
    ]
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A subtle, non-gimmicky romance.",
        required_criteria=criteria,
        review_criteria=criteria,
        requires_review_evidence=True,
    ))
    candidates = {}
    for movie_id in range(1, 9):
        candidate = _movie(movie_id)
        candidate["review_evidence"] = {
            "reviews": [
                {
                    "excerpt": f"Review {index} for movie {movie_id}.",
                    "url": (
                        f"https://www.themoviedb.org/review/"
                        f"{movie_id}-{index}"
                    ),
                }
                for index in range(3)
            ],
        }
        candidates[movie_id] = candidate
    llm = FakeLLM([_response('{"recommendations": []}')])
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=llm,
    )

    agent._generate_final_answer(context, candidates)

    payload = json.loads(llm.structured_prompts[0])
    prompt_candidates = payload["validated_catalog_candidates"]
    assert len(prompt_candidates) == 5
    assert all(
        len(candidate["review_evidence"]["reviews"]) == 3
        for candidate in prompt_candidates
    )


def test_narrative_recommendation_requires_exact_evidence_for_each_criterion():
    context = RecommendationContext(movie_request=MovieRequest(
        intent_summary="A protagonist meets an imaginary guide.",
        required_criteria=[
            "The protagonist meets an imaginary guide.",
            "The guide gives warnings.",
        ],
        requires_plot_evidence=True,
    ))
    candidate = {
        "plot_summary": (
            "The protagonist meets an imaginary guide who gives warnings."
        ),
    }
    recommendation = {
        "evidence": [
            {
                "criterion": "The protagonist meets an imaginary guide.",
                "quote": "The protagonist meets an imaginary guide",
            },
            {
                "criterion": "The guide gives warnings.",
                "quote": "who gives warnings",
            },
        ],
    }
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
        synopsis_tool=FakeSynopsisTool(),
    )

    assert agent._has_required_narrative_evidence(
        recommendation,
        candidate,
        context,
    )
    assert not agent._has_required_narrative_evidence(
        {
            "evidence": [
                {
                    "criterion": "The protagonist meets an imaginary guide.",
                    "quote": "A distant planet is under attack.",
                },
            ],
        },
        candidate,
        context,
    )


def test_local_plot_index_does_not_make_an_unhelpful_tool_chat_call():
    class IndexedSynopsisTool(FakeSynopsisTool):
        def movie_ids_with_status(self, status):
            assert status == "available"
            return set(self.synopses)

    synopsis = {
        "plot_summary": "A verified plot about a secret agency.",
        "narrative_source": {
            "title": "Example film",
            "url": "https://en.wikipedia.org/wiki/Example_film",
            "revision_url": (
                "https://en.wikipedia.org/wiki/Example_film?oldid=123"
            ),
            "license_url": (
                "https://creativecommons.org/licenses/by-sa/4.0/deed.en"
            ),
        },
    }
    catalog = FakeCatalogTool({
        "secret agency": [_movie(10)],
        "supernatural anomalies": [],
    })
    llm = FakeLLM([_final_response(
        10,
        evidence=[{
            "criterion": "secret agency",
            "quote": "secret agency",
        }],
    )])
    context = _context(required_criteria=["secret agency"])
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=llm,
        synopsis_tool=IndexedSynopsisTool({10: synopsis}),
    )

    result = agent.run(context)

    assert "Catalog Movie 10" in result
    assert llm.messages == []
    assert len(llm.structured_prompts) == 1


def test_candidate_prompt_caps_long_plot_sections():
    record = RecommendationAgent._candidate_prompt_record({
        "movieId": 1,
        "plot_summary": "x" * 4000,
    })

    assert len(record["plot_summary"]) == 1203
    assert record["plot_summary"].endswith("...")


def test_candidate_prompts_preserve_external_review_evidence():
    review_evidence = {
        "source": "TMDb user reviews",
        "total_review_count": 12,
        "sampled_review_count": 1,
        "reviews": [{
            "excerpt": "The ensemble cast is terrific.",
            "url": "https://www.themoviedb.org/review/review-1",
            "rating": 8.0,
        }],
    }

    record = RecommendationAgent._candidate_prompt_record({
        "movieId": 1,
        "review_evidence": review_evidence,
    })
    final_record = RecommendationAgent._final_candidate_prompt_record({
        "movieId": 1,
        "review_evidence": review_evidence,
    })

    assert record["review_evidence"] == review_evidence
    assert final_record["review_evidence"] == review_evidence


def test_candidate_diagnostics_hide_review_text_and_keep_coverage_counts():
    candidate = {
        "movieId": 1,
        "review_evidence": {
            "source": "TMDb user reviews",
            "total_review_count": 12,
            "sampled_review_count": 1,
            "reviews": [{
                "excerpt": "This quote should not appear in diagnostics.",
                "url": "https://www.themoviedb.org/review/review-1",
            }],
        },
    }

    record = RecommendationAgent._diagnostic_candidate_record(candidate)

    assert "review_evidence" not in record
    assert record["review_evidence_summary"] == {
        "source": "TMDb user reviews",
        "total_review_count": 12,
        "sampled_review_count": 1,
    }
    assert "excerpt" not in str(record)


def test_final_prompt_stays_compact_and_preserves_request_and_taste():
    original_request = (
        "I need something warm and funny after a difficult week. "
        "Please avoid bleak or violent stories."
    )
    context = _context()
    context.original_request = original_request
    context.taste_context = UserTasteContext(
        watched_movie_ids=list(range(10000, 11000)),
        preferred_genres=["Comedy"],
        taste_summary="Enjoys warm, character-driven comedies.",
        review_examples=[
            {
                "title": f"Review {index}",
                "rating": 5,
                "review": "x" * 1000,
            }
            for index in range(10)
        ],
        rated_movie_examples=[
            {
                "title": f"Rated {index}",
                "rating": 5,
                "genres": ["Comedy"],
            }
            for index in range(10)
        ],
    )
    candidates = {
        movie_id: {
            **_movie(movie_id),
            "plot_summary": "x" * 4000,
            "retrieval_score": movie_id / 10,
            "request_relevance_score": movie_id / 1000,
            "semantic_rank": movie_id - 9,
            "personalized_rank": 18 - movie_id,
        }
        for movie_id in range(10, 18)
    }
    llm = FakeLLM([_final_response(17)])
    agent = RecommendationAgent(catalog_tool=FakeCatalogTool(), llm=llm)

    agent._generate_final_answer(context, candidates)

    prompt = llm.structured_prompts[0]
    payload = json.loads(prompt)
    prompt_context = payload["recommendation_context"]
    prompt_taste = prompt_context["taste_context"]

    assert len(prompt) < 12000
    assert prompt_context["original_request"] == original_request
    assert "watched_movie_ids" not in prompt_taste
    assert len(prompt_taste["rated_movie_examples"]) == 6
    assert len(prompt_taste["review_examples"]) == 3
    assert len(prompt_taste["review_examples"][0]["review"]) == 300
    assert len(payload["validated_catalog_candidates"]) == 8
    assert all(
        len(candidate["plot_summary"]) <= 603
        for candidate in payload["validated_catalog_candidates"]
    )
    assert "tags" not in payload["validated_catalog_candidates"][0]
    assert "retrieval_score" not in payload["validated_catalog_candidates"][0]
    assert payload["validated_catalog_candidates"][0]["average_rating"] == 4.0
    assert payload["validated_catalog_candidates"][0]["rating_count"] == 100
    assert "weighted_rating" in payload["validated_catalog_candidates"][0]
    assert payload["validated_catalog_candidates"][0][
        "request_relevance_score"
    ] == 0.017
    assert payload["validated_catalog_candidates"][0]["semantic_rank"] == 8
    assert payload["validated_catalog_candidates"][0][
        "personalized_rank"
    ] == 1


def test_narrative_requests_stop_when_no_verified_synopsis_exists():
    catalog = FakeCatalogTool({
        "secret agency": [_movie(10)],
        "supernatural anomalies": [],
    })
    llm = FakeLLM([])
    agent = RecommendationAgent(
        catalog_tool=catalog,
        llm=llm,
        synopsis_tool=FakeSynopsisTool(),
    )

    result = agent.run(_context())

    assert "sinopsis narativ verificabil" in result
    assert llm.messages == []
    assert llm.structured_prompts == []


def test_general_request_without_synopsis_shows_catalog_evidence():
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )
    movie = {
        **_movie(10, title="Comfort Film (2020)", genres="Comedy|Romance"),
        "average_rating": 4.2,
        "rating_count": 1234,
        "matched_queries": ["feel-good", "lighthearted"],
        "taste_tag_matches": ["warm", "comforting"],
    }

    result = agent._render_sourced_recommendations(
        [(movie, {"description": ""})],
        RecommendationContext(
            movie_request=MovieRequest(
                intent_summary="A cozy, comforting movie.",
            ),
        ),
    )

    assert "**Comfort Film (2020)**" in result
    assert "4.20/5 (1,234 evaluări)" in result
    assert "Taguri asociate căutării: feel-good, lighthearted" in result
    assert "preferințelor Letterboxd: warm, comforting" in result
    assert "Sinopsisul verificat nu este disponibil" in result
    assert "Nu este disponibil un sinopsis narativ licențiat" not in result


def test_sourced_render_includes_letterboxd_and_tmdb_evidence_separately():
    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
        synopsis_tool=FakeSynopsisTool({
            10: {
                "narrative_source": {
                    "title": "Wikipedia test",
                    "revision_url": "https://example.test/revision",
                    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                },
                "plot_summary": "A quiet family returns home during winter.",
            },
        }),
    )
    movie = {
        **_movie(10, title="Cozy Film (2020)", genres="Comedy|Drama"),
        "narrative_source": {
            "title": "Wikipedia test",
            "revision_url": "https://example.test/revision",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        },
        "plot_summary": "A quiet family returns home during winter.",
        "taste_tag_matches": ["warm", "comforting"],
        "taste_genre_match": {
            "matched_genres": [
                {"genre": "Drama", "average_rating": 4.2},
            ],
        },
    }
    recommendation = {
        "description": "The story offers a warm and gentle family return.",
        "review_evidence": [
            {
                "criterion": "warm and comforting",
                "quote": "A genuinely warm and comforting family comedy.",
            },
        ],
    }

    result = agent._render_sourced_recommendations(
        [(movie, recommendation)],
        RecommendationContext(
            movie_request=MovieRequest(
                intent_summary="A cozy, comforting movie.",
            ),
        ),
    )

    assert "Taguri asociate preferințelor Letterboxd: warm, comforting" in result
    assert "Preferințe Letterboxd: genuri legate" in result
    assert "Evidență publică TMDb pentru „warm and comforting”" in result
    assert "A genuinely warm and comforting family comedy." in result
    assert "Wikipedia test" in result


def test_sourced_descriptions_are_limited_to_two_sentences():
    description = RecommendationAgent._limit_to_two_sentences(
        "First sentence. Second sentence! Third sentence."
    )

    assert description == "First sentence. Second sentence!"


def test_unranked_tool_results_are_not_recommended_outside_final_shortlist():
    initial = [_movie(movie_id) for movie_id in range(10, 17)]
    added = [_movie(20, title="Tool Result Movie (2018)")]
    catalog = FakeCatalogTool(
        {"secret agency": initial, "supernatural anomalies": []},
        search_results=added,
    )
    tool_call = SimpleNamespace(
        function=SimpleNamespace(
            name="search_movies",
            arguments={"query": "Tool Result Movie"},
        )
    )
    llm = FakeLLM([
        _response("", tool_calls=[tool_call]),
        _response("Additional search complete."),
        _final_response(20),
    ])
    agent = RecommendationAgent(catalog_tool=catalog, llm=llm)

    result = agent.run(_context())

    assert "Tool Result Movie (2018)" not in result
    assert "Nu am putut valida nicio recomandare" in result
    assert catalog.search_calls == [{"query": "Tool Result Movie"}]
    final_prompt = json.loads(llm.structured_prompts[-1])
    transmitted_candidates = final_prompt["validated_catalog_candidates"]
    assert len(transmitted_candidates) == len(initial)
    transmitted_ids = [
        candidate["movieId"]
        for candidate in transmitted_candidates
    ]
    assert 20 not in transmitted_ids



def test_semantic_candidates_must_pass_all_explicit_filters():
    context = _context(
        required_criteria=[],
        preferred_criteria=[],
        narrative_mechanisms=[],
        genres_include=[],
        genres_exclude=["Horror"],
        exclude=["Catalog Movie 3"],
    )
    context.taste_context = UserTasteContext(watched_movie_ids=[1])
    context.filters = {
        "release_year_from": 2010,
        "release_year_to": 2020,
    }

    invalid_title = _movie(6)
    invalid_title["title"] = None

    candidates = [
        _movie(1),  # Already watched
        _movie(2, genres="Horror|Mystery"),  # Excluded genre
        _movie(3),  # Explicitly excluded title
        _movie(4, title="Old Movie (2009)"),  # Outside year range
        invalid_title,  # Invalid title
        _movie(5, title="Valid Movie (2015)"),
    ]

    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    selected = agent._select_balanced_candidates(
        [],
        context,
        seed_candidates=candidates,
    )

    assert [candidate["movieId"] for candidate in selected] == [5]



def test_semantic_candidates_are_validated_and_deduplicated():
    movie = _movie(10, title="Valid Movie (2020)")

    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    selected = agent._select_balanced_candidates(
        [("cozy", [movie])],
        _context(),
        seed_candidates=[
            None,
            "invalid record",
            movie,
        ],
    )

    assert [candidate["movieId"] for candidate in selected] == [10]
    assert selected[0]["matched_queries"] == ["cozy"]



def test_watched_semantic_candidates_cannot_reenter_through_tag_search():
    watched_movie = _movie(10)
    unseen_movie = _movie(20)

    context = _context()
    context.taste_context = UserTasteContext(watched_movie_ids=[10])

    agent = RecommendationAgent(
        catalog_tool=FakeCatalogTool(),
        llm=FakeLLM([]),
    )

    selected = agent._select_balanced_candidates(
        [("secret agency", [watched_movie, unseen_movie])],
        context,
        seed_candidates=[watched_movie],
    )

    assert [candidate["movieId"] for candidate in selected] == [20]

def test_tag_search_queries_include_viewing_experience():
    request = MovieRequest(
        intent_summary="A cozy and relaxing movie.",
        viewing_experience={
            "atmosphere": ["cozy", "comforting", "warm"],
            "tone": ["lighthearted", "feel-good"],
            "mental_effort": "low",
        },
    )

    queries = RecommendationAgent._tag_search_queries(request)

    for expected in (
        "cozy",
        "comforting",
        "warm",
        "lighthearted",
        "feel-good",
        "low mental effort",
    ):
        assert expected in queries
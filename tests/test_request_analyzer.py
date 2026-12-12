from movieshelf.agents.context_builder import RecommendationContextBuilder
from movieshelf.agents.request_analyzer import MovieRequestAnalyzer


class FakeLLM:
    def __init__(self, result):
        self.result = result
        self.prompt = None

    def generate_structured(self, prompt, schema):
        self.prompt = prompt
        return self.result


def _result(**overrides):
    result = {
        "intent_summary": "Find a movie matching the request.",
        "genres_include": [],
        "genres_exclude": [],
    }
    result.update(overrides)
    return result


def test_inferred_genres_not_mentioned_by_user_are_removed():
    llm = FakeLLM(_result(
        genres_include=["science fiction", "mystery"],
        genres_exclude=["horror"],
    ))
    analyzer = MovieRequestAnalyzer(llm=llm)

    request = analyzer.analyze(
        "Movies about a secret agency dealing with anomalies, like "
        "Men in Black. I am not looking for TV shows."
    )

    assert request.genres_include == []
    assert request.genres_exclude == []
    assert "explicitly asks for a genre" in llm.prompt


def test_explicit_included_and_excluded_genres_are_preserved():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        genres_include=["science fiction", "Mystery"],
        genres_exclude=["horror"],
    )))

    request = analyzer.analyze(
        "I want science fiction and mystery movies, but no horror."
    )

    assert request.genres_include == ["science fiction", "Mystery"]
    assert request.genres_exclude == ["horror"]
    assert request.genres_match == "any"


def test_explicit_all_genre_mode_is_preserved():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        genres_include=["Drama", "Fantasy"],
        genres_match="all",
    )))

    request = analyzer.analyze(
        "I need a movie that is both drama and fantasy."
    )

    assert request.genres_include == ["Drama", "Fantasy"]
    assert request.genres_match == "all"


def test_subjective_required_quality_can_require_review_evidence():
    llm = FakeLLM(_result(
        intent_summary="Exceptional ensemble acting.",
        required_criteria=["every actor gives an amazing performance"],
        requires_review_evidence=False,
    ))
    analyzer = MovieRequestAnalyzer(llm=llm)

    request = analyzer.analyze(
        "Movies where every single actor is giving their all to the "
        "performance."
    )

    assert request.requires_review_evidence is False
    assert request.review_criteria == []
    assert request.required_criteria == []
    assert request.preferred_criteria == [
        "every actor gives an amazing performance",
    ]
    assert "requires_review_evidence" in llm.prompt
    assert "ensemble performances" in llm.prompt


def test_cast_diversity_alone_does_not_require_review_evidence():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        intent_summary="Romance movies with diverse casts.",
        preferred_criteria=["casts that aren't exclusively white"],
        requires_review_evidence=False,
    )))

    request = analyzer.analyze(
        "I'd love romance suggestions with casts that aren't exclusively white."
    )

    assert request.requires_review_evidence is False


def test_comforting_mood_does_not_require_audience_review_evidence():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        intent_summary="A cozy, comforting film.",
        required_criteria=["cozy atmosphere", "comforting emotional effect"],
        preferred_criteria=["lighthearted tone"],
        requires_review_evidence=True,
    )))

    request = analyzer.analyze(
        "I want a cozy, comforting movie that feels like a warm hug."
    )

    assert request.requires_review_evidence is False
    assert request.review_criteria == []


def test_subtle_romance_remains_a_soft_preference():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        intent_summary="A subtle romance.",
        preferred_criteria=["subtle romance"],
        requires_review_evidence=False,
    )))

    request = analyzer.analyze(
        "I'm looking for a subtle romance rather than anything gimmicky."
    )

    assert request.requires_review_evidence is False
    assert request.review_criteria == []
    assert request.preferred_criteria == ["subtle romance"]


def test_subjective_quality_in_required_is_moved_to_preferences():
    llm = FakeLLM(_result(
        intent_summary="A film with great cinematography and emotional impact.",
        required_criteria=[
            "great cinematography",
            "emotional impact",
        ],
        preferred_criteria=[],
        requires_review_evidence=True,
        review_criteria=[
            "great cinematography",
            "emotional impact",
        ],
    ))
    analyzer = MovieRequestAnalyzer(llm=llm)

    request = analyzer.analyze(
        "I want a movie with great cinematography and an emotional story."
    )

    assert request.required_criteria == []
    assert request.preferred_criteria == [
        "great cinematography",
        "emotional impact",
    ]
    assert request.requires_review_evidence is False
    assert request.review_criteria == []


def test_all_genre_mode_requires_explicit_all_language():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        genres_include=["Drama", "Fantasy"],
        genres_match="all",
    )))

    request = analyzer.analyze("I want drama and fantasy films.")

    assert request.genres_match == "any"


def test_explicit_decade_is_extracted_as_hard_release_year_range():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result()))

    request = analyzer.analyze("Looking for funny movies from the 80s.")

    assert request.release_year_from == 1980
    assert request.release_year_to == 1989


def test_explicit_four_digit_decade_and_year_range_are_extracted():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result()))

    decade = analyzer.analyze("Recommend a film from the 1980s.")
    year_range = analyzer.analyze("Films released between 1990 and 1999.")

    assert (decade.release_year_from, decade.release_year_to) == (1980, 1989)
    assert (year_range.release_year_from, year_range.release_year_to) == (
        1990,
        1999,
    )


def test_moods_and_viewing_preferences_do_not_become_genre_filters():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        genres_include=["Drama"],
        genres_exclude=["Horror", "Sci-Fi", "Mystery"],
    )))

    request = analyzer.analyze(
        "I want cozy, easy-to-watch animated movies, but nothing too "
        "intense or emotional."
    )

    assert request.genres_include == []
    assert request.genres_exclude == []


def test_unsupported_viewing_effort_criteria_are_removed():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        required_criteria=["new_movie"],
        preferred_criteria=[
            "cozy_vibe",
            "popcorn_compatibility",
            "no_active_mental_engagement",
        ],
    )))

    request = analyzer.analyze(
        "It's 3AM and I want a cozy movie that feels new and different."
    )

    assert request.required_criteria == ["new_movie"]
    assert request.preferred_criteria == ["cozy_vibe"]

def test_optional_romance_and_holiday_themes_are_not_search_criteria():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        required_criteria=[
            "romantic",
            "holiday-themed",
            "warm and comforting",
        ],
        preferred_criteria=["romantic or holiday-themed"],
        avoid_criteria=["holiday themes"],
        genres_include=["Romance"],
        genres_exclude=["Romance"],
    )))

    request = analyzer.analyze(
        "It doesn't have to be romantic, holiday-themed, or any particular "
        "genre. I want something warm and comforting."
    )

    assert request.non_constraints == ["romantic", "holiday-themed"]
    assert request.required_criteria == ["warm and comforting"]
    assert request.preferred_criteria == []
    assert request.avoid_criteria == []
    assert request.genres_include == []
    assert request.genres_exclude == []


def test_bonus_points_are_not_promoted_to_required_criteria():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        required_criteria=["subtitles"],
        preferred_criteria=["available on an OTT platform"],
    )))

    request = analyzer.analyze(
        "Language is no bar and I am happy with subtitles. Bonus points "
        "if it is available on an OTT platform."
    )

    assert request.required_criteria == []
    assert request.preferred_criteria == [
        "available on an OTT platform"
    ]


def test_context_builder_preserves_the_original_user_request():
    original_request = (
        "It's 3AM and I want a cozy movie that feels new and different."
    )
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result()))
    context = RecommendationContextBuilder(analyzer=analyzer).build(
        text=original_request,
    )

    assert context.original_request == original_request


def test_explicit_animation_and_horror_exclusion_are_kept():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        genres_include=["Animation"],
        genres_exclude=["Horror"],
    )))

    request = analyzer.analyze(
        "I want animated films, but I do not want horror."
    )

    assert request.genres_include == ["Animation"]
    assert request.genres_exclude == ["Horror"]


def test_clear_content_avoidances_are_extracted_deterministically():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        content_avoidances=["gore", "jump scares"],
    )))

    request = analyzer.analyze(
        "Recommend a dark thriller, but no gore or jump scares."
    )

    assert request.content_avoidances == ["gore", "jump scares"]


def test_soft_content_preferences_are_not_treated_as_hard_avoidances():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result(
        content_avoidances=["gore", "jump scares"],
    )))

    request = analyzer.analyze(
        "I'm not necessarily looking for cheap jump scares or gore "
        "just for the sake of it."
    )

    assert request.content_avoidances == []


def test_romanian_content_avoidances_are_recognized():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM(_result()))

    request = analyzer.analyze(
        "Vreau un thriller fără gore sau jump scare-uri."
    )

    assert request.content_avoidances == ["gore", "jump scares"]


def test_explicit_content_avoidance_fails_closed_without_verified_data():
    from movieshelf.agents.recommendation_agent import RecommendationAgent
    from movieshelf.schemas.movie_request import MovieRequest
    from movieshelf.schemas.recommendation_context import RecommendationContext

    class EmptyCatalog:
        def search_movies(self, *args, **kwargs):
            return []

        def filter_movies(self, *args, **kwargs):
            return []

        def get_random_movies(self, *args, **kwargs):
            return []

        def get_movies_by_tags(self, *args, **kwargs):
            return []

        def get_movie_details(self, *args, **kwargs):
            return []

    llm = FakeLLM(_result())
    context = RecommendationContext(
        movie_request=MovieRequest(
            intent_summary="Find a thriller.",
            content_avoidances=["gore", "jump scares"],
        ),
    )
    agent = RecommendationAgent(
        catalog_tool=EmptyCatalog(),
        llm=llm,
    )

    result = agent.run(context)

    assert "nu conține avertismente de conținut verificate" in result
    assert llm.prompt is None


def test_viewing_experience_is_preserved():
    result = {
        "intent_summary": "A cozy, comforting and lighthearted movie.",
        "viewing_experience": {
            "atmosphere": ["cozy", "comforting", "warm"],
            "tone": ["lighthearted", "feel-good"],
            "mental_effort": "low",
            "emotional_intensity": None,
            "pacing": None,
        },
    }

    analyzer = MovieRequestAnalyzer(llm=FakeLLM(result))

    request = analyzer.analyze(
        "I want something cozy, comforting, lighthearted and "
        "that doesn't require too much mental energy."
    )

    assert request.viewing_experience.atmosphere == [
        "cozy", "comforting", "warm"
    ]
    assert request.viewing_experience.tone == [
        "lighthearted", "feel-good"
    ]
    assert request.viewing_experience.mental_effort == "low"
    assert request.viewing_experience.emotional_intensity is None
    assert request.viewing_experience.pacing is None


def test_good_movie_quality_does_not_imply_a_lighthearted_tone():
    analyzer = MovieRequestAnalyzer(llm=FakeLLM({
        "intent_summary": "A genuinely good Christmas movie.",
        "viewing_experience": {
            "tone": ["lighthearted", "feel-good"],
        },
    }))

    request = analyzer.analyze(
        "Cosy Christmas movies that are still actually good. "
        "Full-on Hallmark movies are too cloying."
    )

    assert request.viewing_experience.tone == []


def test_viewing_experience_does_not_infer_emotional_intensity():
    result = {
        "intent_summary": "A warm and feel-good movie.",
        "viewing_experience": {
            "atmosphere": ["warm"],
            "tone": ["feel-good"],
        },
    }

    analyzer = MovieRequestAnalyzer(llm=FakeLLM(result))

    request = analyzer.analyze("Something warm and feel-good.")

    assert request.viewing_experience.emotional_intensity is None
    assert request.viewing_experience.mental_effort is None
    assert request.viewing_experience.pacing is None


def test_exhausting_negative_example_does_not_imply_low_viewing_intensity():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result(
        intent_summary="Find movies like the liked example.",
        viewing_experience={
            "atmosphere": ["cozy"],
            "tone": ["wholesome"],
            "mental_effort": "low",
            "emotional_intensity": "low",
            "pacing": "moderate",
        },
    )))

    request = analyzer.analyze(
        "I liked The Holiday, but found Love Actually exhausting and "
        "misogynistic. I want a cozy movie with wholesome side characters."
    )

    assert request.viewing_experience.atmosphere == ["cozy"]
    assert request.viewing_experience.tone == ["wholesome"]
    assert request.viewing_experience.mental_effort is None
    assert request.viewing_experience.emotional_intensity is None
    assert request.viewing_experience.pacing is None


def test_quoted_liked_and_disliked_examples_are_captured_if_llm_omits_them():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result()))

    request = analyzer.analyze(
        "I liked 'The Holiday' but hated 'Love Actually'."
    )

    assert [
        (example.movie_title, example.sentiment)
        for example in request.examples_interpretation
    ] == [
        ("The Holiday", "liked"),
        ("Love Actually", "disliked"),
    ]


def test_negated_like_marks_a_quoted_example_as_disliked():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result()))

    request = analyzer.analyze(
        "I didn't like 'Movie One' but enjoyed 'Movie Two'."
    )

    assert [
        (example.movie_title, example.sentiment)
        for example in request.examples_interpretation
    ] == [
        ("Movie One", "disliked"),
        ("Movie Two", "liked"),
    ]


def test_side_character_spotlight_request_is_not_misread_as_a_plot_twist():
    llm = FakeLLM(_result(
        intent_summary="An unpredictable and emotional story.",
        narrative_mechanisms=[
            "recontextualization",
            "hidden information available to attentive viewers",
        ],
        required_criteria=[
            "side character's impact overshadows main character",
        ],
        preferred_criteria=[
            "side character's actions significantly alter the narrative",
            "Memorable supporting character performance",
        ],
        avoid_criteria=["Main character focus"],
        requires_plot_evidence=False,
        viewing_experience={
            "atmosphere": ["emotional"],
            "tone": ["unpredictable"],
            "mental_effort": "moderate",
            "emotional_intensity": "moderate",
            "pacing": "moderate",
        },
    ))
    analyzer = MovieRequestAnalyzer(llm=llm)

    request = analyzer.analyze(
        "Movies where a side character steals the whole thing? You know "
        "when a side character is so good you kind of stop caring about "
        "the main guy? Looking for movies like that, any genre, doesn't "
        "matter how old."
    )

    assert request.intent_summary == (
        "Find movies where a memorable supporting character or performance "
        "draws attention away from the protagonist."
    )
    assert request.required_criteria == [
        "A memorable supporting character or performance that "
        "overshadows the protagonist."
    ]
    assert request.preferred_criteria == []
    assert request.avoid_criteria == []
    assert request.narrative_mechanisms == []
    assert request.requires_plot_evidence is False
    assert request.genres_include == []
    assert request.release_year_from is None
    assert request.release_year_to is None
    assert request.viewing_experience.atmosphere == []
    assert request.viewing_experience.tone == []
    assert request.viewing_experience.mental_effort is None
    assert request.viewing_experience.emotional_intensity is None
    assert request.viewing_experience.pacing is None


def test_wholesome_side_characters_do_not_replace_the_main_request():
    llm = FakeLLM(_result(
        intent_summary=(
            "Find cosy Christmas movies like The Holiday with positive "
            "messages and sincere relationships."
        ),
        required_criteria=[
            "A cosy Christmas setting.",
            "positive messages",
        ],
        preferred_criteria=[
            "romance",
            "comedy",
            "positive messages",
            "people talking to each other",
            "lack of gender stereotyping",
            "wholesome side characters",
            "nice scenery",
        ],
        avoid_criteria=[
            "creepy humor",
            "unfunny writing",
            "exhausting tone",
            "misogynistic relationships",
            "cloying sentimentality",
        ],
        non_constraints=["romance", "comedy"],
        genres_include=["Romance", "Comedy"],
        examples_interpretation=[
            {
                "movie_title": "The Holiday",
                "sentiment": "liked",
                "relevant_mechanisms": [],
                "explanation": "Positive example.",
            },
            {
                "movie_title": "Love Actually",
                "sentiment": "disliked",
                "relevant_mechanisms": [],
                "explanation": "Negative example.",
            },
        ],
    ))
    analyzer = MovieRequestAnalyzer(llm=llm)
    prompt = (
        "Cosy Christmas movies that are still actually good, like "
        "'The Holiday' (I HATED 'Love Actually'). It doesn't need to be "
        "romance or comedy specifically, but those are preferred. I liked "
        "positive messages, people talking to each other to fall in love, "
        "lack of gender stereotyping, wholesome side characters, and nice "
        "scenery. I found Love Actually creepy, unfunny, exhausting, and "
        "misogynistic. Full-on Hallmark movies are too cloying."
    )

    request = analyzer.analyze(prompt)

    assert "Christmas" in request.intent_summary
    assert request.required_criteria == ["A cosy Christmas setting."]
    assert request.preferred_criteria == [
        "romance",
        "comedy",
        "positive messages",
        "people talking to each other",
        "lack of gender stereotyping",
        "wholesome side characters",
        "nice scenery",
    ]
    assert request.avoid_criteria == [
        "creepy humor",
        "unfunny writing",
        "exhausting tone",
        "misogynistic relationships",
        "cloying sentimentality",
    ]
    assert request.non_constraints == ["romance", "comedy"]
    assert request.genres_include == []
    assert [
        (example.movie_title, example.sentiment)
        for example in request.examples_interpretation
    ] == [
        ("The Holiday", "liked"),
        ("Love Actually", "disliked"),
    ]
    assert "overshadows the protagonist" not in request.intent_summary


def test_plot_premise_requires_verified_plot_evidence_even_if_llm_misses_it():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result(
        intent_summary="Find movies matching the request.",
        required_criteria=[
            "The protagonist has an invisible sidekick or guide.",
        ],
        preferred_criteria=[
            "The sidekick gives advice, warnings, or directions.",
        ],
        requires_plot_evidence=False,
    )))

    request = analyzer.analyze(
        "Movies where the protagonist has an invisible sidekick or guide "
        "who gives advice, warnings, or directions."
    )

    assert request.requires_plot_evidence is True


def test_romance_preference_does_not_require_plot_evidence():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result(
        intent_summary="Find subtle romance movies.",
        required_criteria=["A romance movie."],
        requires_plot_evidence=False,
    )))

    request = analyzer.analyze("I want a subtle romance movie.")

    assert request.requires_plot_evidence is False


def test_narrative_depth_preference_does_not_require_plot_evidence():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result(
        intent_summary="Find romance movies with narrative depth.",
        required_criteria=["A romance movie."],
        preferred_criteria=["Narrative depth."],
        requires_plot_evidence=False,
    )))

    request = analyzer.analyze(
        "I want a subtle romance with narrative depth."
    )

    assert request.requires_plot_evidence is False


def test_explicit_crime_avoidance_requires_verified_plot_evidence():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result(
        intent_summary="True crime stories without sexual crimes.",
        required_criteria=[
            "true crime interest",
            "avoidance of sexual crimes",
            "avoidance of random killings",
        ],
        requires_plot_evidence=False,
    )))

    request = analyzer.analyze(
        "I want true crime. Sexual crimes creep me out, and I want to "
        "avoid stories about a stranger randomly killing someone."
    )

    assert request.requires_plot_evidence is True


def test_crime_genre_request_alone_does_not_require_plot_evidence():
    analyzer = MovieRequestAnalyzer(FakeLLM(_result(
        intent_summary="A crime movie.",
        genres_include=["Crime"],
        requires_plot_evidence=False,
    )))

    request = analyzer.analyze("Recommend a crime movie.")

    assert request.requires_plot_evidence is False
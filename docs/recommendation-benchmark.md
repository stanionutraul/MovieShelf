# Recommendation benchmark

`scripts\benchmark_recommendations.py` runs fixed user requests through the
local MovieShelf pipeline with no Letterboxd profile and each of the three
synthetic profiles. The script uses the local Ollama model and the cached
semantic index; it does not rebuild embeddings or import additional plots.
The fixed prompt set includes regression cases for the Christmas contrast
request (liked and disliked examples, optional genres, positive and negative
preferences), side-character spotlight, ensemble performances, nuanced romance
with positive and negative examples, and an invisible-guide narrative premise,
alongside varied mood, crime, stress-relief, and content-avoidance requests.

Run the cozy prompt across all profiles:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_recommendations.py `
  --prompt cozy `
  --profile all
```

Run the full prompt/profile matrix:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_recommendations.py
```

The default output is
`data\processed\recommendation_benchmark.json`, which is ignored by Git.
Each record includes the original prompt, structured request analysis,
explicit filters, profile-size summary, retrieval-pool counts, the highest
request-ranked candidates with their semantic/tag/Letterboxd/quality scores,
the final candidate shortlist, selected MovieLens IDs, tool-call count, and
rendered response. The benchmark is diagnostic rather than an automatic
quality score: human review is still required to judge subjective mood fit.
Semantic retrieval expands its pool based on the user's watched-history size
before excluding those titles (capped at 1,000 candidates), so personalization
does not collapse simply because a profile has already seen the initial results.

All recommendations must pass a minimum MovieLens confidence/quality gate:
at least 100 ratings and a Bayesian weighted rating of 3.5/5 or higher.
Explicit minimum-rating filters can make the gate stricter, not weaker. In
the current 87,585-title catalog this leaves about 6,014 candidates; this is a
community-rating proxy, not an objective definition of a good movie.

Ranking is request-first: candidates with stronger request evidence rank first.
Within the same request-relevance rank, Letterboxd taste and Bayesian catalog
quality are balanced so a weakly rated, low-confidence title cannot outrank a
better-supported match on taste alone. A text request does not add
Letterboxd-only titles to its candidate shortlist; taste-only discovery remains
available when no text request is supplied. Letterboxd can adjust ordering
among candidates whose semantic relevance rounds to the same hundredth;
clearly weaker request matches remain below stronger matches. The final model
evaluates up to eight ranked candidates and can return at most four. The
rendered shortlist keeps the computed ranking even if the final model returns
selected IDs in a different order. For
side-character-spotlight requests without verified plot summaries, direct
scene-stealing tag matches are ranked and rendered directly; weak semantic
neighbors cannot override that shortlist.
For other candidates, the ranker records request relevance, Letterboxd taste,
and catalog quality separately. Request relevance remains the primary tier;
within that tier, taste and quality are combined with reciprocal-rank fusion:
`1 / (60 + taste_rank) + 1 / (60 + quality_rank)`. Missing taste evidence adds
no bonus. This avoids combining incomparable raw score scales, but the
request-first policy and candidate pool still need evaluation against
human-judged examples. The final model also receives available plot summaries,
tags, the user's Letterboxd review examples, and TMDb review excerpts to judge
fit and ground its explanation; those text sources are evidence for the final
judge, not independent numeric ranking scores.

Explicit plot-event requirements or exclusions (for example, avoiding
sexual assault or random killings) require plot evidence; asking only for the
crime genre does not. When the local catalog has no verified plot summaries
for matching candidates, the engine may abstain rather than claim those
constraints are satisfied. This is a conservative guard, not a fix for
candidate-generation coverage.

The test profiles are synthetic and must not be interpreted as real
Letterboxd users. To compare runs, preserve each output JSON before running
the benchmark again. The file may contain user prompts and candidate metadata;
keep it local and do not upload it without reviewing its contents.

## TMDb review evidence prototype

MovieShelf can optionally fetch the first page of TMDb user reviews for
retrieved candidates. Set `TMDB_ACCESS_TOKEN` before starting Streamlit:

```powershell
$env:TMDB_ACCESS_TOKEN = "<your TMDb API Read Access Token>"
.\.venv\Scripts\python.exe -m streamlit run src\movieshelf\app.py
```

The prototype samples up to ten short excerpts from the first TMDb review page
per candidate, sends them to the local recommendation model as subjective
evidence, and caches them only in process memory. It does not create a bulk
review corpus or persist review text. The local Ollama context is configured
for 8,192 tokens. Requests whose required/preferred
criteria describe subjective qualities such as acting are marked as needing
review evidence, and those specific qualities are listed separately from
plot/genre requirements. The final prompt sends one short excerpt per
subjective criterion, with a fixed budget of sixteen excerpts across all
candidates; the candidate count is reduced when a request has many review
criteria. A recommendation must cite one supplied review excerpt for each
subjective criterion; MovieShelf checks every quote against the actual review
text. These are limited subjective
opinions, not consensus. Explicit request criteria are also tracked
separately, and compound criteria such as a cozy Christmas setting require
evidence for each supported concept rather than a generic mood tag alone.
Coverage is checked against actual candidate tags, titles, synopses, and
reviews, not the search query that retrieved a candidate. Required criteria
outrank secondary viewing-experience facets; if no candidate covers all
supported requirements, the shortlist keeps only the best-supported request
matches. TMDb requires attribution and
limits free API access to non-commercial use; review its current terms before
deploying or expanding collection. A TMDb 404 for a candidate's review endpoint
is treated as unavailable review data rather than failing the whole request.
Without the token, TMDb review evidence remains disabled.

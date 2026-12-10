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

The prototype samples at most three short excerpts per candidate, sends them
to the local recommendation model as subjective evidence, and caches them only
in process memory. It does not create a bulk review corpus or persist review
text. When request analysis marks a central subjective criterion as requiring
review evidence, a recommendation is retained only if the model quotes text
that exactly appears in one of that candidate's sampled reviews and associates
it with the requested criterion. Candidates without supporting review evidence
are rejected; if none qualify, MovieShelf says it could not find a supported
recommendation rather than allowing Letterboxd taste or semantic similarity
to stand in for proof. A small review sample is not representative of all
viewers. TMDb requires attribution and limits free API access to non-commercial
use; review its current terms before deploying or expanding collection.
Without the token, TMDb review evidence remains disabled.

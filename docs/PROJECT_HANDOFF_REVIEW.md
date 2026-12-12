# MovieShelf — review complet și document de predare

**Data predării:** 12 decembrie 2026  
**Scop:** document de context pentru următorul agent care va continua implementarea.  
**Stare:** aplicația rulează local și are teste automate, dar calitatea recomandărilor nu este încă suficientă pentru produsul dorit.

> Acest document descrie starea observată în repository la data predării. Nu presupune că o funcționalitate este bună doar pentru că există cod sau teste. Rezultatele benchmarkului sunt probe pentru cazurile rulate, nu o certificare generală a motorului.

## 1. Rezumat executiv

MovieShelf este o aplicație locală de descoperire și recomandare de filme. Ținta produsului nu este o căutare generică după text și nici un filtru Letterboxd. Diferențiatorul urmărit este combinarea:

1. cererii concrete a utilizatorului din sesiunea curentă;
2. profilului cinematografic Letterboxd al acelei persoane;
3. dovezilor despre filme din catalog, taguri, sinopsisuri și review-uri;
4. calității și încrederii datelor;
5. excluderii filmelor deja văzute și respectării filtrelor explicite.

Arhitectura există în formă de prototip: Python generează și filtrează candidați, iar modelul local Ollama evaluează un shortlist și produce rezultate structurate. Nu avem încă un corpus global de review-uri, profil Letterboxd explicativ complet, scoring calibrat pe judecăți umane, măsură de diversitate sau evaluare de produs suficientă.

### Date și rezultate măsurate

- Catalog MovieLens: **87.585 filme**.
- Profiluri de căutare: **87.585**; în forma de bază conțin titlu, genuri și taguri descriptive, iar ploturile importate sunt adăugate local.
- Catalog de taguri: **1.070.962 perechi film–tag**. Tagurile sunt contribuții ale utilizatorilor și nu confirmă intriga.
- Ploturi Wikipedia stocate: **525 disponibile**, 9 fără articol și 33 indisponibile — **567 încercări în total**, adică aproximativ **0,6% din catalog** cu plot verificat în baza curentă.
- Gate-ul de recomandare (`rating_count >= 100` și `weighted_rating >= 3,5`) lasă **6.014 filme** în catalogul curent. Pragul este un proxy de încredere/calitate, nu o măsură obiectivă a calității.
- Benchmark istoric: **15 din 45** rulări au avut selecții; **30 din 45** s-au abținut sau nu au produs recomandări. Analiza istorică a împărțit acele 30 în 18 cu criterii nevalidate, 10 fără suficiente dovezi TMDb pentru criterii subiective și 2 fără candidați. Aceste cifre descriu rularea veche, nu cea mai recentă.
- Benchmarkul de validare recentă din `data/processed/recommendation_benchmark_fix_validation.json`: **6 din 12** rulări au avut selecții. Ambele profiluri au returnat rezultate pentru `cozy`, `holiday_contrast` și `cozy_christmas_simple`; ambele s-au abținut pentru `ensemble_performance`, `subtle_romance` și `grounded_crime`.
- În același benchmark, simplul `cozy` a returnat *Bohemian Rhapsody* fără profil și filme precum *Intouchables*, *Up* și *My Neighbor Totoro* cu profil. Sunt rezultate neuniforme, nu o demonstrație a unei potriviri robuste.

## 2. Viziunea produsului — cerințe care nu trebuie pierdute

### Cererea actuală definește spațiul; gustul personalizează în interiorul lui

Letterboxd trebuie să fie unul dintre avantajele competitive principale, nu o componentă decorativă. Totuși, un utilizator care cere horror trebuie să primească horror chiar dacă profilul lui arată că apreciază în general dramele. Profilul trebuie să facă alegerea mai potrivită în interiorul cererii, nu să o înlocuiască.

### Fluxul de produs dorit

Un singur motor trebuie să poată combina:

| Mod | Comportament dorit |
|---|---|
| Descriere | Relevanță semantică față de cererea curentă |
| Letterboxd + descriere | Relevanță față de cerere și potrivire cu gusturile utilizatorului |
| Filtre | Căutare/ranking determinist după gen, ani și praguri explicite |
| Letterboxd + filtre | Personalizare numai în interiorul filtrelor |
| Descriere + filtre + Letterboxd | Toate semnalele, cu cererea și filtrele păstrate ca priorități |

### Pipeline-ul conceptual dorit

1. **Request understanding:** extragerea conceptelor, cerințelor obligatorii, preferințelor, aspectelor negative, exemplelor pozitive/negative, tonului și nivelului de certitudine.
2. **Candidate generation:** recuperare din mai multe surse independente — semantică, taguri, genuri, ploturi, review-uri și filme similare celor apreciate. Recuperarea trebuie să aibă recall suficient înainte de ranking.
3. **Request relevance:** verificarea fiecărui candidat în raport cu cererea concretă. Popularitatea și gustul nu pot salva un film nerelevant.
4. **Taste matching:** profil Letterboxd pozitiv și negativ, derivat din ratinguri, filme văzute și review-uri personale. Gustul ordonează candidații relevanți; nu dictează categoria cerută.
5. **Final ranking:** calitatea/încrederea datelor și diversitatea rezultatelor alături de relevanță și gust. Ponderile trebuie măsurate, nu alese doar intuitiv.
6. **Evidence and explanation:** recomandarea și explicația trebuie să fie susținute de date accesibile, iar sistemul trebuie să distingă „nu există candidat” de „există candidat, dar nu avem dovada necesară”.

Regula de produs: **un film care nu satisface cerințele centrale nu trebuie să ajungă în shortlist doar pentru că utilizatorul l-ar putea aprecia în general.**

## 3. Cum funcționează aplicația în repository acum

### Inițializarea și UI

- [app.py](../src/movieshelf/app.py) încarcă MovieLens, links, indexul local de ploturi, profilurile semantice și serviciile într-un `st.cache_resource`.
- UI-ul Streamlit primește o descriere, filtre explicite și opțional un ZIP Letterboxd. Oferă și un mod de recomandare aleatorie.
- Erorile de pornire și de execuție sunt afișate în aplicație; diagnosticele ultimei rulări sunt disponibile într-un expander.
- Exportul Letterboxd este scris temporar pe disc și șters într-un `finally`; profilul pars-at rămâne însă în `st.session_state` cât timp sesiunea Streamlit îl păstrează. Nu se face login Letterboxd.
- Dacă `TMDB_ACCESS_TOKEN` există la pornire, aplicația construiește clientul de review-uri TMDb; altfel această sursă este dezactivată.

### Analiza cererii

- [context_builder.py](../src/movieshelf/agents/context_builder.py) apelează `MovieRequestAnalyzer`.
- [request_analyzer.py](../src/movieshelf/agents/request_analyzer.py) cere modelului Ollama un obiect conform schemei `MovieRequest`, apoi aplică reguli Python pentru a elimina criterii nesusținute de text, a procesa preferințe opționale, exemple, genuri, intervale de ani și cereri explicite de evitări.
- [movie_request.py](../src/movieshelf/schemas/movie_request.py) separă `required_criteria`, `preferred_criteria`, `avoid_criteria`, `non_constraints`, `review_criteria`, filtre de gen și `viewing_experience`.
- Analiza nu este un parser determinist complet: modelul local poate interpreta diferit aceeași cerere, iar regulile de post-procesare sunt heuristice. Acesta este un punct de control obligatoriu în benchmark.

### Profil Letterboxd

- [letterboxd.py](../src/movieshelf/letterboxd.py) citește `watched.csv`, `diary.csv`, `ratings.csv` și `reviews.csv` atunci când există.
- Matching-ul acceptă titluri normalizate exact, variante de articol și anul când este disponibil; titlurile ambigue sau nemapate nu sunt ghicite, ci raportate.
- Rating `>= 4` este tratat drept exemplu pozitiv, `<= 2` drept negativ. Genurile și tagurile sunt agregate pe filme evaluate; agregările cer cel puțin două filme.
- Contextul trimis modelului este compact: până la trei review-uri pozitive și trei negative (până la 400 caractere fiecare), plus până la trei titluri cu rating mare și trei cu rating mic.
- Existența unui review Letterboxd nu înseamnă încă o preferință explicată: codul transmite fragmente selectate, dar nu construiește un profil structurat cu preferințe narative/stilistice, polaritate și încredere.
- Filmele din istoricul watched sunt excluse. Exemplele de filme menționate cu sentiment pozitiv sau negativ sunt, de asemenea, tratate ca titluri de evitat în rezultatul concret; semnificația acestei reguli trebuie păstrată intenționat și testată.

### Catalog și recuperare

- [data_processing.py](../src/movieshelf/data_processing.py) construiește statistici, normalizează taguri și creează texte de profil din titlu, genuri și până la 100 de taguri.
- [movie_catalog_tool.py](../src/movieshelf/tools/movie_catalog_tool.py) face căutare substring în taguri, filtrează genuri/ratinguri și atașează taguri unui film.
- [semantic_search.py](../src/movieshelf/semantic_search.py) folosește `intfloat/multilingual-e5-small`, cosine similarity și cache local de embeddings. Modelul se poate descărca de pe Hugging Face la prima utilizare; după inițializare, căutarea și modelul de recomandare sunt locale.
- [recommendation_agent.py](../src/movieshelf/agents/recommendation_agent.py) combină căutare semantică, căutare după taguri, filtre explicite și pool-ul Letterboxd. Pool-ul semantic este de regulă 100; pentru solicitări cu plot verificat poate crește până la 1.000, iar istoricul watched îl poate extinde pentru a compensa titlurile excluse.
- Pentru cereri cu text, un film găsit exclusiv după profilul Letterboxd nu trebuie să intre în shortlist fără o legătură cu cererea. Această limitare protejează prioritatea cererii, dar poate reduce recall-ul.
- Tagurile sunt găsite cu căutare substring și un set manual de sinonime. Aceste mapări nu constituie o ontologie semantică și pot confunda relații, polaritate sau nivelul de specificitate.

### Ranking, gate-uri și evaluarea finală

- Fiecare candidat trebuie să aibă minimum 100 evaluări MovieLens și `weighted_rating >= 3.5`. Filtrele de rating ale utilizatorului pot înăspri pragurile, nu le pot relaxa.
- Relevanța cererii este un nivel prioritar: codul grupează scoruri de relevanță rotunjite la sutime. În interiorul rangului de relevanță, Letterboxd și calitatea catalogului folosesc reciprocal-rank fusion cu offset 60:
  `1 / (60 + taste_rank) + 1 / (60 + quality_rank)`.
- Calitatea folosește ratingul ponderat și numărul de voturi. Este un semnal separat, nu dovadă că filmul răspunde cererii.
- Candidatele au scoruri/diagnostice separate, dar ponderile și pragurile curente nu sunt calibrate pe preferințe umane. Nu există un scor numeric implementat pentru contribuția diversității.
- Modelul final local primește un shortlist limitat, în mod obișnuit până la opt filme, și returnează ID-uri/descrieri structurate. Codul verifică ID-ul, filtrele, titlurile văzute și citatele pentru dovezile narative sau de review cerute.
- Ordinea rezultatelor validate este apoi ordinea `personalized_rank`, nu neapărat ordinea returnată de model.
- În unele cazuri, modelul poate cere informații suplimentare prin funcțiile catalogului. Acesta nu este un agent liber să caute pe internet; instrumentele expuse sunt căutare/filtrare MovieShelf.

### Dovezi externe și localizate

- [wikipedia_synopsis_tool.py](../src/movieshelf/tools/wikipedia_synopsis_tool.py) caută mapări IMDb→Wikidata→Wikipedia, validează identitatea paginii și licența CC BY-SA 4.0 și păstrează sursa/revizia.
- [wikipedia_plot_index.py](../src/movieshelf/tools/wikipedia_plot_index.py) stochează local ploturile atribuite în SQLite și le poate adăuga profilurilor semantice. După import, aplicația trebuie repornită pentru a reîncărca indexul/cache-ul.
- Cererile care au nevoie de fapte narative verificabile sunt limitate la filme cu plot verificat. Asta evită afirmațiile inventate, dar acoperirea actuală este foarte mică.
- [tmdb_review_tool.py](../src/movieshelf/tools/tmdb_review_tool.py) cere pagina întâi de review-uri pentru fiecare candidat recuperat, maximum 10 extrase de 400 caractere în cache-ul procesului. Nu indexează global review-urile și nu descoperă filme noi.
- În promptul final, implementarea curentă selectează câte un fragment scurt pentru fiecare criteriu de review, cu buget total de 16 fragmente; numărul de candidați este redus când sunt multe criterii. Validatorul cere câte un citat exact, din review-ul oferit, pentru fiecare criteriu subiectiv. Un singur review poate fi suficient în cod, dar nu dovedește consensul publicului.
- 404 TMDb este tratat ca lipsă de date; erorile de rețea sau HTTP ne-404 opresc în mod normal rularea și sunt raportate.
- Nu există date verificate pentru disponibilitate OTT, regiune, subtitrări sau avertismente de conținut. UI-ul spune că nu suportăm seriale și că disponibilitatea nu este verificată.

## 4. Ce s-a rezolvat sau consolidat în iterațiile recente

Acestea sunt îmbunătățiri reale ale codului și/sau verificări, nu dovada că produsul final este gata:

1. **Ranking explicabil:** relevanța cererii, potrivirea Letterboxd și ratingul comunității sunt diagnosticate separat; gustul și calitatea nu mai înlocuiesc liber relevanța cererii.
2. **Gate de calitate/încredere:** filmele cu prea puține ratinguri sau rating ponderat prea mic sunt excluse din shortlist. Gate-ul a redus recomandări cu 1–9 voturi, dar valoarea pragurilor rămâne de calibrat.
3. **Context model local:** `num_ctx` este 8.192 pentru `qwen3:4b`, față de 4.096 în configurația anterioară.
4. **Prompt TMDb mai compact:** review-urile pentru evaluarea finală sunt scurtate; promptul selectează fragmente relevante criteriilor și respectă un buget global.
5. **Validare de dovezi:** criteriile narative cer citate exacte din plot; criteriile subiective cer citate exacte din review-urile furnizate. Un citat repetat sau din altă sursă nu este acceptat.
6. **Acoperire de criterii:** concepte compuse precum „cozy Christmas” nu trebuie tratate ca echivalente cu un singur concept. Cerințele obligatorii sunt prioritizate înaintea facetelor secundare de viewing experience.
7. **Separare între retrieval și dovadă finală:** la validarea finală, textul query-ului care a găsit filmul nu este singur suficient drept dovadă; se folosesc metadate efective, plot și review. Totuși, retrieval-ul preliminar încă poate folosi `matched_queries` la evaluarea acoperirii — vezi riscurile de mai jos.
8. **Exemple negative/pozitive și neconstrângeri:** analyzer-ul are reguli dedicate pentru a nu transforma orice atribut al unui exemplu într-o cerință universală și pentru a procesa formulări de tipul „nu trebuie să fie X, dar prefer X”.
9. **Atmosfera și tonul:** a fost adăugată validare ca „film bun” să nu fie confundat automat cu „lighthearted”. Analiza rămâne totuși sensibilă la limbajul și răspunsul modelului.
10. **Diagnostic și teste:** există benchmark local cu prompturi/profile fixe și diagnostice de pool/ranking; testele automate complete trec în starea verificată mai jos.

## 5. Rezultate recente și ce demonstrează — și ce nu demonstrează

Benchmarkul de validare de 12 rulări a fost rulat local cu `qwen3:4b`, indexul semantic cache-uit și:

- cinci prompturi (cozy, holiday contrast, ensemble performance, subtle romance, grounded crime) cu și fără un export Letterboxd real;
- promptul simplu `cozy christmas movie` cu și fără același profil.

Rezumat:

| Caz | Fără profil | Cu profil | Interpretare |
|---|---|---|---|
| Cozy detaliat | Returnează un candidat, dar *Bohemian Rhapsody* e o potrivire îndoielnică | Returnează mai multe titluri; unele plauzibile, unele discutabile | Recuperarea și interpretarea mood-ului încă nu sunt robuste |
| Cozy Christmas cu contrast | *It’s a Wonderful Life* | *It’s a Wonderful Life* | În promptul care numește *Love Actually* ca exemplu negativ, exemplul este exclus |
| Cozy Christmas simplu | *It’s a Wonderful Life* și *Love Actually* | *It’s a Wonderful Life* | Motorul nu are de unde ști că utilizatorul generic nu agreează *Love Actually* |
| Ensemble performances | Nicio recomandare | Nicio recomandare | Review-urile recuperate nu au trecut contractul de citare pentru criterii |
| Romance subtil | Nicio recomandare | Nicio recomandare | Candidatele și/sau review-urile nu satisfac criteriile validate în această rulare |
| Crime realist, scară mică | Nicio recomandare | Nicio recomandare | Constrângerile narative nu au putut fi validate pentru candidații disponibili |

Aceste rezultate sunt mai informative decât simplul „modelul a dat răspuns”: ele confirmă îmbunătățiri la exemplul cozy-Christmas cu constrângeri explicite, dar arată că trei clase de cereri importante încă eșuează. Un rezultat singular bun nu trebuie prezentat ca rată generală de succes.

### Teste

Ultima verificare completă după modificările recente:

```text
216 passed
```

Verificarea whitespace `git diff --check` a trecut. Testele confirmă contracte și regresii locale, nu calitatea semantică pe distribuția reală de cereri.

## 6. Probleme și riscuri care trebuie rezolvate

### P0 — Candidate generation nu are dovezile necesare la scară

**Observat:** semantic profile-urile de bază conțin titlu, genuri și taguri, nu ploturi și review-uri pentru întregul catalog. Ploturile disponibile sunt 525/87.585. Review-urile TMDb se încarcă după ce candidații au fost deja generați și limitați; prin urmare, ele nu pot descoperi un film bun care nu a intrat în pool.

**Impact:** sistemul promite înțelegerea nuanțelor narative și a review-urilor, dar poate decide numai dintre câteva filme deja găsite cu semnale sparse. A mări contextul sau a schimba promptul final nu repară lipsa recall-ului și nici lipsa dovezilor.

**De făcut:** proiectați un corpus de dovezi pentru titluri cu proveniență și drepturi verificate. Evaluați surse/API-uri și termenii lor înainte de colectare în masă. Importul curent Wikipedia nu poate fi considerat acoperire suficientă; TMDb first-page reviews nu este corpus global.

### P0 — Benchmarkul măsoară abținerea, nu încă „calitatea finală”

**Observat:** rularea veche are 15/45 rezultate; cea recentă 6/12. Benchmarkul include prompturi bune de regresie, dar nu are încă etichete de relevanță umană pe candidate și recomandări, metrici de precizie/recall sau un set de acceptare pentru „recomandare corectă”.

**Impact:** un răspuns poate fi non-empty și totuși irelevant (*Bohemian Rhapsody* pentru cozy); un abstain poate fi corect dacă nu există dovezi. Doar rata de non-empty este un obiectiv greșit.

**De făcut:** creați set de evaluare cu judecăți umane: relevant / acceptabil / nerelevant, constrângeri obligatorii satisfăcute / încălcate, candidat corect găsit de retrieval / ratat, diferență de shortlist cu profil / fără profil, justificare susținută / nesusținută. Păstrați prompturile și profilele anonimizate și versiunile de cod/model/index.

### P0 — Analiza cererii și dovezile încă nu au trasabilitate suficientă

**Observat:** analyzer-ul poate produce mai multe criterii pentru o cerere și codul le poate suprascrie/filtra cu reguli; acoperirea de candidate suportă doar conceptele pentru care s-au generat query groups. Criteriile negative complexe nu sunt verificate printr-o taxonomie completă de conținut. Există exemple unde același concept apare drept mood, preferință și cerință.

**Impact:** sistemul poate aplica doar o parte din cerere și totuși să raporteze acoperire perfectă pentru subsetul pe care știe să-l caute.

**De făcut:** pentru fiecare criteriu păstrați forma originală, tipul, polaritatea, statutul (hard/soft), sursa textuală, query-urile generate, dovezile candidate și verdictul. Dacă o cerință nu poate fi mapată la dovezi, marcați-o explicit `unsupported`/`unknown`; nu o scoateți din scor fără diagnostic.

### P1 — „Query hit” nu trebuie confundat cu dovada filmului

**Observat:** la selecția preliminară, `_select_balanced_candidates` marchează query-ul găsit în `matched_queries`, iar `_prioritize_complete_required_criteria(..., allow_matched_queries=True)` poate folosi textul query-ului pentru coverage. La validarea finală `allow_matched_queries=False`, dar pool-ul inițial este deja scurtat la opt.

**Impact:** hit-ul poate mări relevanța/poziția unui candidat înainte să existe dovadă proprie a filmului. Codul final atenuează acest risc, dar nu îl elimină complet din recuperare/ranking.

**De făcut:** separați `retrieval_signal` de `evidence`. Păstrați query-urile pentru recall/ranking, dar niciodată pentru a demonstra că filmul îndeplinește un criteriu; evaluați acoperirea pe tagul efectiv, plot, review sau alt atribut cu proveniență.

### P1 — Lista de sinonime este manuală și tag search este substring

**Observat:** `TAG_QUERY_EXPANSIONS` are mapări explicite (`cozy → warm/heartwarming/...`, `low mental effort → easy viewing/...`) și catalogul caută substring-uri. Distribuția observată în catalog e foarte rară pentru semnale specifice: `cozy` se potrivește cu doar câteva rânduri, `easy viewing` cu trei, `low effort` cu unul; `heartwarming` și `christmas` sunt mult mai comune.

**Impact:** extinderile generale pot transforma o cerere specifică în taguri foarte comune sau semantic slabe. Un film poate fi „warm” fără să fie lighthearted, low-effort sau cozy Christmas.

**De făcut:** tratați tagurile drept semnale slabe cu proveniență și frecvență; folosiți matching semantic/lexical controlat, sinonime versionate și evaluare pe confuzii concrete. Nu extindeți toate expresiile automat într-o căutare AND ambiguă.

### P1 — Profilul Letterboxd încă este superficial față de diferențiatorul produsului

**Observat:** watch history, ratinguri, genuri/taguri agregate și câteva review-uri proprii există. Nu există încă extracție structurată a motivelor pentru rating, de forma preferință pozitivă/negativă, narativă/tematică/stilistică și confidence.

**Impact:** două persoane cu aceeași notă la același film, dar motive diferite, sunt greu de diferențiat. În benchmark, profilul schimbă rezultatele, dar nu este demonstrat că le face mai relevante.

**De făcut:** extrageți preferințe din review-urile persoanei local, cu citat/proveniență și nivel de încredere; agregați mai multe exemple, separați polaritatea și evitați generalizarea dintr-un singur review. Păstrați profilul ca semnal de ranking, nu filtru dur, în afară de filmele deja văzute.

### P1 — Abținerile nu au un diagnostic utilizabil pentru fiecare candidat

**Observat:** rezultatul final poate fi „nu am găsit recomandări cu dovezi din review-uri”, „nu am putut valida criteriile” sau „nu am găsit candidați”. Diagnosticele includ candidate și ID-uri evaluate, dar nu întotdeauna motiv structurat de respingere pentru fiecare candidat/criteriu.

**Impact:** fără instrumentare, e dificil de separat: lipsă de recall, filtre stricte, synopsis absent, review absent, citat halucinant/nepotrivit, prompt truncat sau model abstinent.

**De făcut:** înregistrați funnel counts și reason codes: retrieval per strategie, eliminat ca văzut, eliminat de filtre, fără plot, fără review, coverage per criteriu, inclus în prompt, selectat de LLM, respins de validator. Nu salvați review-uri sau exporturi personale în loguri fără consimțământ.

### P1 — Rankingul și pragurile nu sunt calibrate; diversitatea lipsește

**Observat:** request relevance este rang primar, taste+quality folosesc RRF cu offset 60, `request_relevance_score` include valori hardcoded, cerințele au boost, iar scorurile sunt grupate la două zecimale. Gate-ul 100/3.5 este global. Nu există termen de diversitate implementat.

**Impact:** formula e mai transparentă decât un singur scor brut, dar valorile și pragurile rămân alegeri intuitive. Poate produce shortlist repetitiv, popularitate bias sau excluderea unor titluri nișate bune.

**De făcut:** calibrați ponderile/pragurile pe judecăți umane și evaluați prin ablații (fără Letterboxd, fără review-uri, fără quality, fără tags). Adăugați diversitate numai după ce relevanța minimă este îndeplinită și măsurați dacă afectează precizia.

### P1 — Criteriile negative și content warnings nu au un corpus complet

**Observat:** aplicația abține când utilizatorul cere explicit să evite gore/jump scares, fiindcă nu există warning data verificată. Cereri precum evitarea agresiunilor sexuale sau a violenței realiste depind de ploturile disponibile și de extragerea criteriilor.

**Impact:** nu trebuie să sugerăm că un film evită conținutul doar fiindcă acel conținut nu apare într-un tag sau într-un sinopsis scurt.

**De făcut:** definiți separat hard safety/content constraints și soft dislikes, identificați sursă structurată licențiată, afișați incertitudinea și mențineți abținerea când nu există dovadă suficientă.

### P2 — Documentația rankingului este contradictorie

**Observat:** [README.md](../README.md) spune că request relevance și Letterboxd sunt „equally weighted”; [letterboxd-import.md](letterboxd-import.md) descrie request+taste ca RRF echilibrat, apoi quality separat. Codul actual grupează request relevance ca nivel primar și folosește RRF pentru Letterboxd + quality în acel nivel.

**De făcut:** stabiliți formula canonică, actualizați toate descrierile și adăugați un test/document de referință ca să nu se desincronizeze.

### P2 — Instalarea curată și reproducibilitatea dependențelor trebuie verificate

**Observat:** `pyproject.toml` nu declară direct toate importurile runtime esențiale (între altele Ollama, sentence-transformers/Pydantic), în timp ce `requirements.txt` este o listă pinned mult mai mare și include o referință editable la un commit al repository-ului. Datele MovieLens, ploturile și embeddings sunt ignorate de Git și trebuie pregătite local. În plus, `scripts/import_wikipedia_plots.py` este exclus de regula `scripts/*` din `.gitignore`, deci fluxul local de import nu este disponibil într-un clone curat.

**De făcut:** alegeți sursa de adevăr pentru dependencies, validați un environment curat și documentați generarea catalogului/indexului; nu presupuneți că testele din `.venv` demonstrează instalarea pentru un utilizator nou.

## 7. Plan de lucru recomandat pentru următorul agent

Ordinea este importantă: nu optimizați modelul final înainte să știți dacă datele și candidații sunt potriviți.

### Faza 0 — Conservare și bază reproductibilă

- Nu resetați și nu suprascrieți worktree-ul. La predare există modificări locale necomise.
- Păstrați `data/processed/recommendation_benchmark_fix_validation.json`; fișierele din `data/processed` sunt ignorate de Git.
- Notați hash-ul codului, modelul Ollama, versiunea profilelor și indexului pentru fiecare rerun.
- Rulați testele înainte de orice patch: `.\.venv\Scripts\python.exe -m pytest -q`.

### Faza 1 — Instrumentarea funnel-ului și repararea metricilor

- Adăugați reason codes și count-uri pe fiecare etapă, fără a înregistra conținut personal inutil.
- Faceți un set mic de prompturi reprezentative, inclusiv cazurile care au eșuat: cozy/lighthearted, cozy Christmas + exemplu negativ, ensemble acting, subtle romance, grounded crime, side-character spotlight și invisible guide.
- Adăugați rezultate așteptate la nivel de *set acceptabil* și *negative controls*, nu un singur titlu exact dacă există mai multe răspunsuri rezonabile.
- Măsurați separat candidate recall@N, precision@K, hard-constraint violations, abstention reason/rate, profilul care schimbă recomandarea în bine și timpul total.
- Nu declarați succes doar pentru că rezultatul nu este gol.

### Faza 2 — Candidate corpus și retrieval

- Măsurați, pe fiecare prompt, dacă filmele aprobate de evaluatori intră în candidate pool înainte de shortlist.
- Construiți retrievers separați pentru: semantica cererii, taguri, ploturi, review-uri și similaritate cu filmele preferate.
- Uniți rezultatele cu deduplicare și fusion transparent; păstrați provenance per rezultat și scorurile brute originale.
- Faceți astfel încât query-hit-ul să poată găsi un film, dar să nu fie confundat cu dovada că filmul satisface criteriul.
- Extindeți datele numai din surse ale căror API/termeni/licențe permit utilizarea urmărită; nu presupuneți că review-urile publice pot fi copiate sau reindexate în masă.

### Faza 3 — Request understanding și evidence model

- Definiți schema per criteriu: `text`, `kind`, `polarity`, `hard_or_soft`, `source_span`, `search_queries`, `evidence`, `confidence`, `unknown_reason`.
- Păstrați cererea originală și validați explicit că modelul nu a inventat/omis o condiție.
- Acoperiți limbaj negativ, contrast între filme, preferințe opționale, „nu trebuie să fie X”, cerințe de gen, mood, narativ și personal circumstances.
- Nu eliminați criterii doar fiindcă query expansion nu le cunoaște; raportați-le ca unsupported și decideți corect dacă sistemul trebuie să întrebe, să avertizeze sau să se abțină.

### Faza 4 — Letterboxd taste intelligence

- Începeți cu review-urile proprii ale utilizatorului și analizați-le local.
- Extrageți afirmații scurte cu polaritate și categorie (temă, personaj, dialog, plot, stil, atmosferă, ritm etc.), păstrând review-ul sursă și confidence.
- Agregați preferințe din mai multe filme; separați semnalul din rating de motivul declarat în review.
- Evaluați profiluri sintetice și exporturi reale doar local/anonimizat; comparați ablația cu/ fără profil. Verificați că profilul nu suprascrie o cerere explicită.
- Nu reintroduceți filme văzute în rezultate. Decideți documentat dacă filmele menționate ca exemple trebuie întotdeauna excluse sau doar când sunt văzute.

### Faza 5 — Ranking și final response

- Păstrați cerințele explicite și filtrele ca gate-uri; aplicați gustul și calitatea numai între candidați care trec relevanța minimă.
- Calibrați formula și gate-ul pe setul de evaluare, nu pe rezultatul câtorva exemple.
- Adăugați un mecanism de diversitate care nu promovează filme nerelevante.
- Folosiți modelul local ca evaluator și explicator pe dovezi candidate; validatorul determinist trebuie să aibă ultimul cuvânt pentru ID-uri și constrângeri.
- Returnați diagnostic clar pentru: lipsă candidați, lipsă dovezi, criteriu neacoperit, review insuficient, filtru incompatibil și eroare tehnică.
- Nu afirmați disponibilitate streaming, subtitrări, avertismente sau plot facts fără sursă verificată.

### Faza 6 — Interfață, livrare și operare

- Expuneți utilizatorului de ce recomandarea se potrivește și ce date au contribuit, fără a afișa fragmente de review personale neintenționat.
- Clarificați pragul implicit 100/3.5 în UI ca filtru de încredere configurabil sau documentați-l drept politică fixă.
- Verificați confidențialitatea stării Streamlit, fișierele temporare, logs și salvarea benchmarkurilor.
- Refaceți instrucțiunile de instalare într-un mediu curat, inclusiv serviciul Ollama și cache/download-ul modelului multilingual E5.
- Actualizați README/documentația pentru formula reală și inventarul precis al surselor.

### Criterii minime pentru a numi produsul „gata”

Înainte de release, echipa trebuie să stabilească numeric pragurile de acceptare. Indiferent de valorile alese:

- nicio încălcare a filtrelor explicite sau recomandare a unui film văzut;
- nicio afirmație narativă/negativă prezentată drept verificată fără dovadă;
- măsurare distinctă pentru retrieval recall și final ranking precision;
- rezultate repetabile sau variație explicată și testată;
- Letterboxd îmbunătățește personalizarea față de baseline pe evaluatorii umani, fără să strice respectarea cererii;
- rata de abținere raportată împreună cu motivul și cu acuratețea abținerii;
- documentație, dependențe și date reconstructibile într-un mediu curat.

## 8. Fișiere importante pentru continuare

| Fișier | Rol |
|---|---|
| [app.py](../src/movieshelf/app.py) | UI Streamlit, încărcarea serviciilor și upload-ul Letterboxd |
| [context_builder.py](../src/movieshelf/agents/context_builder.py) | Creează contextul fiecărei cereri |
| [request_analyzer.py](../src/movieshelf/agents/request_analyzer.py) | Interpretarea modelului și post-procesarea criteriilor |
| [movie_request.py](../src/movieshelf/schemas/movie_request.py) | Schema cererii structurate |
| [recommendation_context.py](../src/movieshelf/schemas/recommendation_context.py) | Contractul dintre UI, analyzer și agent |
| [user_taste.py](../src/movieshelf/schemas/user_taste.py) | Contractul profilului Letterboxd |
| [recommendation_agent.py](../src/movieshelf/agents/recommendation_agent.py) | Retrieval, filtre, ranking, prompt final, validare și diagnostic |
| [letterboxd.py](../src/movieshelf/letterboxd.py) | Parsare export, matching și agregarea gusturilor |
| [semantic_search.py](../src/movieshelf/semantic_search.py) | Embeddings, semantic retrieval și cache |
| [movie_catalog_tool.py](../src/movieshelf/tools/movie_catalog_tool.py) | Catalogul determinist și query-urile de taguri |
| [wikipedia_synopsis_tool.py](../src/movieshelf/tools/wikipedia_synopsis_tool.py) | Rezolvare și validare surse plot Wikipedia |
| [wikipedia_plot_index.py](../src/movieshelf/tools/wikipedia_plot_index.py) | Store SQLite și îmbogățirea profilurilor |
| [tmdb_review_tool.py](../src/movieshelf/tools/tmdb_review_tool.py) | Fetch/cache local al sample-ului de review-uri |
| [benchmark_recommendations.py](../scripts/benchmark_recommendations.py) | 9 prompturi fixe × fără profil și 3 profile sintetice |
| [test_recommendation_agent.py](../tests/test_recommendation_agent.py) | Testele rankingului, coverage-ului, evidence și validării |
| [test_request_analyzer.py](../tests/test_request_analyzer.py) | Testele interpretării și regulilor de cerere |
| [recommendation-benchmark.md](recommendation-benchmark.md) | Procedura și limitările benchmarkului curent |
| [letterboxd-import.md](letterboxd-import.md) | Formatul profilului și limitele importului |

## 9. Comenzi și note operaționale

Pornire locală Windows:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\movieshelf\app.py
```

TMDb este opțional:

```powershell
$env:TMDB_ACCESS_TOKEN = "<TMDb API Read Access Token>"
.\.venv\Scripts\python.exe -m streamlit run src\movieshelf\app.py
```

Teste:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Benchmarkul curent implicit (9 prompturi × `none` + 3 profile sintetice; folosește modelul local și serviciile externe configurate):

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_recommendations.py
```

O singură categorie de test:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_recommendations.py `
  --prompt cozy `
  --profile all
```

Exporturile reale, benchmarkurile și fișierele din `data/raw`/`data/processed` sunt locale și nu trebuie încărcate în servicii externe pentru analiză. Fișierele de date sunt ignorate de Git; benchmarkurile pot conține textul prompturilor și metadate de candidate. Respectați termenii MovieLens și TMDb înainte de distribuire sau folosire comercială.

## 10. Starea worktree-ului la predare

La momentul review-ului, worktree-ul avea modificări locale necomise în:

- `docs/recommendation-benchmark.md`
- `src/movieshelf/agents/recommendation_agent.py`
- `src/movieshelf/agents/request_analyzer.py`
- `tests/test_recommendation_agent.py`
- `tests/test_request_analyzer.py`

Nu resetați și nu eliminați aceste schimbări fără să le inspectați și să confirmați cu utilizatorul. Benchmarkul `data/processed/recommendation_benchmark_fix_validation.json` este ignorat de Git; păstrați-l pentru comparații și nu îl suprascrieți fără a salva o copie.

**Concluzia review-ului:** MovieShelf are infrastructura utilă pentru un prototip unificat — analiză locală, Letterboxd, retrieval semantic/taguri, ratinguri, ploturi atribuite, review-uri TMDb și validare deterministă — dar datele și evaluarea nu susțin încă promisiunea unui recomandator profund personalizat. Prioritatea corectă este diagnosticarea și creșterea acoperirii/recall-ului cu dovezi autorizate, apoi evaluarea umană și calibrarea rankingului; nu doar modificarea promptului LLM.

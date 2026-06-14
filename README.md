# Candidate Ranking System

An offline, CPU-only engine that reads a job description and a pool of up to
~100,000 candidate profiles and produces a ranked shortlist of the top 100
best-fit candidates, each with a short, fact-grounded explanation.

The system is built for the Redrob "Intelligent Candidate Discovery & Ranking"
challenge. It ranks on **evidence, not keywords**: a candidate whose listed
skills are not backed by the titles they have actually held is treated as a
keyword-stuffer and pushed down, and profiles with internally impossible facts
(honeypots) are detected and excluded from the shortlist.

## Links

- **GitHub repository:** https://github.com/vishalmaurya850/RedrobAssignment.git
- **Live sandbox (Streamlit):** https://redrobassignment.streamlit.app

## Highlights

- Ranks the full ~100K pool in well under the 5-minute budget (~85s on a typical
  laptop), CPU-only, with no network access.
- Deterministic: the same input always produces a byte-for-byte identical
  `submission.csv`.
- Output passes the official `validate_submission.py` with zero issues.
- Detects and down-ranks keyword-stuffers and ~80 honeypots planted in the data.
- Integrates behavioral availability signals (recruiter response rate,
  last-active recency) with a bounded modifier, so unreachable candidates are
  down-weighted without overriding a genuine fit gap.
- Every top-100 candidate gets a unique, fact-grounded reasoning string.

## How it works

The pipeline is a linear sequence of deterministic stages orchestrated by
`rank.py`:

```mermaid
flowchart TD
    A[candidates.jsonl] --> B[Candidate_Loader]
    B --> P[Candidate pool]
    J[Job description] --> C[JD_Analyzer]
    C --> RM[Requirement_Model]

    P --> H[Honeypot_Detector]
    H --> F[flags]
    P --> S[Fit_Scorer]
    RM --> S
    F --> S
    S --> SC[score]

    SC --> M[Signal_Modifier]
    M --> AS[adjusted score]
    AS --> R[Ranker: sort, exclude honeypots, top 100]
    R --> RG[Reasoning_Generator]
    RG --> W[Submission_Writer]
    W --> OUT[submission.csv]
    OUT --> V[validate_submission.py]
```

| Stage | Responsibility |
|-------|----------------|
| `Candidate_Loader` | Parse JSONL (plain or gzip, auto-detected), validate required fields, skip-and-count malformed lines, apply optional-field defaults. |
| `JD_Analyzer` | Turn the job description into a structured `Requirement_Model`: must-haves, nice-to-haves, disqualifiers, experience band, location preferences. |
| `Honeypot_Detector` | Flag internally impossible profiles (tenure/skill durations that exceed elapsed time or total experience) and keyword-stuffers (skills uncorroborated by any held title). |
| `Fit_Scorer` | Score each candidate across title/career alignment (highest weight), skills, experience band, education tier, and location; apply the keyword-stuffer penalty and a disqualifier floor band. |
| `Signal_Modifier` | Apply a bounded behavioral adjustment so a large genuine-fit gap is always preserved. |
| `Ranker` | Sort by `(score desc, candidate_id asc)`, exclude honeypots, take the top 100, renormalize scores to a non-increasing sequence. |
| `Reasoning_Generator` | Build a 1–600 character, fact-grounded, unique explanation per candidate. |
| `Submission_Writer` | Write a validator-clean CSV atomically (temp file then rename). |

### Design choices

- **Evidence over keywords.** The decisive signal is the candidate's actual
  career history. Listed skills only count when corroborated by a title or role
  description, which is what defeats keyword-stuffers without special-casing.
- **Deterministic and reproducible.** No randomness and no wall-clock reads in
  the ranking path. The "present" date used for tenure and recency checks is
  derived from the data (the pool's most recent `last_active_date`), so reruns
  on the same input are byte-identical.
- **Compute-budget aware.** Scoring is O(N) with bounded per-candidate work;
  text normalization is memoized. A wall-clock guard (300s) and memory guard
  (16 GB) abort cleanly without leaving a partial output.
- **Optional pre-computation.** `precompute.py` builds a cached, versioned
  TF-IDF lexicon artifact offline; the ranking step runs without it.

## Project layout

```
rank.py                 # single-command entry point (the reproduce command)
precompute.py           # optional offline pre-computation step
app.py                  # Streamlit sandbox demo (upload a sample, run, download CSV)
requirements.txt        # pinned dependencies
submission.csv          # generated ranked shortlist (top 100)
submission_metadata.yaml# filled-in submission metadata
ranking/                # pipeline package
  models.py             # frozen dataclasses / enums
  config.py             # versioned weights, penalties, lexicon
  loader.py             # Candidate_Loader
  jd_analyzer.py        # JD_Analyzer
  honeypot.py           # Honeypot_Detector
  fit_scorer.py         # Fit_Scorer
  signal_modifier.py    # Signal_Modifier
  ranker.py             # ranking, tie-break, honeypot exclusion
  reasoning.py          # Reasoning_Generator
  submission_writer.py  # Submission_Writer
  precompute.py         # pre-computation implementation
India_runs_data_and_ai_challenge/   # provided dataset + official validator
```

## Dataset bundle

The `India_runs_data_and_ai_challenge/` folder is the provided participant
bundle. Each file and what it is used for:

| File | What it is |
|------|------------|
| `candidates.jsonl` | The candidate pool to rank — one JSON candidate record per line. (The original bundle ships this gzipped as `candidates.jsonl.gz`, ~52 MB compressed / ~465 MB uncompressed; the loader auto-detects plain vs. gzip.) |
| `candidate_schema.json` | JSON Schema describing every field in a candidate record. The data models in `ranking/models.py` mirror this schema. |
| `sample_candidates.json` | The first 50 candidates as pretty-printed JSON, handy for quickly inspecting the data shape. |
| `job_description.docx` | The job description candidates are ranked against (Senior AI Engineer role). `JD_Analyzer` turns it into the `Requirement_Model`; the must-have lexicon in `config.py` is derived from it. |
| `submission_spec.docx` | The official rules: submission format, compute constraints (5 min, 16 GB, CPU only, no network during ranking), and the multi-stage evaluation. |
| `redrob_signals_doc.docx` | Reference for the 23 behavioral signals in each candidate's `redrob_signals` object, plus a description of the planted trap candidates and honeypots. |
| `submission_metadata_template.yaml` | Template for the metadata submitted alongside the CSV (team name, GitHub repo, sandbox link, AI-tools declaration). The filled copy lives at the repo root as `submission_metadata.yaml`. |
| `sample_submission.csv` | A format reference only (not a quality ranking) showing the required CSV structure. |
| `validate_submission.py` | The official format validator. Run it on `submission.csv` before submitting; it accepts both `.jsonl` and `.jsonl.gz` pools. |
| `README.docx` | The original bundle's getting-started guide from the organizers. |

### Key challenge rules (from the bundle)

- **No live leaderboard** — scores are revealed only after submissions close.
- **Three submissions max** — the last valid submission counts.
- **AI tools are allowed** but must be declared honestly in the metadata.
- **The data contains traps** — keyword-stuffers, plain-language low-tier
  profiles, behavioral twins, and ~80 honeypots with subtly impossible facts.
  A submission whose top 100 contains a honeypot rate above 10% is disqualified,
  which is why honeypot detection and exclusion are first-class stages here.
- **A sandbox link is required** — a hosted environment where the ranker can be
  run on a small sample (e.g. HuggingFace Spaces, Streamlit Cloud, Replit,
  Colab, Docker, or Binder).

## Requirements

- Python 3.11+
- Dependencies in `requirements.txt` (`numpy`).

```bash
pip install -r requirements.txt
```

## How to run

Produce the ranked shortlist from the candidate pool:

```bash
python rank.py --candidates ./India_runs_data_and_ai_challenge/candidates.jsonl --out ./submission.csv
```

The command takes exactly two arguments — the input pool path and the output
CSV path — and writes `submission.csv` (header + exactly 100 ranked rows).

Validate the output with the official validator:

```bash
python ./India_runs_data_and_ai_challenge/validate_submission.py ./submission.csv
```

### Optional pre-computation

```bash
python precompute.py --candidates ./India_runs_data_and_ai_challenge/candidates.jsonl
```

This builds a cached lexicon artifact under `artifacts/`. It is optional — the
ranking step runs without it.

## Sandbox (Streamlit app)

`app.py` is a hosted-sandbox demo that runs the same pipeline on a small sample.
It satisfies the submission's sandbox requirement: accept a candidate sample of
≤ 100 (by upload or the bundled `sample_candidates.json`), run the ranker
end-to-end, and produce a ranked CSV — CPU-only and well within the 5-minute
budget (seconds for ≤ 100 rows).

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then in the browser: pick **Upload a file** (JSONL, JSON array, or gzip — records
must match `candidate_schema.json`) or **Use bundled sample**, click **Run
ranking**, and download the resulting `submission.csv`. The app reuses the exact
`ranking` stages, so the logic is identical to `rank.py`; it simply ranks the top
`min(100, N)` of the sample so it can demonstrate any size from 1 to 100.

Deploy it to any of the accepted hosts (HuggingFace Spaces, Streamlit Community
Cloud, Replit, etc.) by pointing them at this repo with `app.py` as the entry
point and `requirements.txt` as the dependency list. This project's live
sandbox is hosted on Streamlit Community Cloud at
https://redrobassignment.streamlit.app.

## Output format

`submission.csv` has the header `candidate_id,rank,score,reasoning` followed by
exactly 100 rows:

- `candidate_id` — `CAND_` followed by 7 digits, unique, present in the pool.
- `rank` — integers 1–100 (1 = best fit).
- `score` — non-increasing as rank increases.
- `reasoning` — a 1–600 character, fact-grounded explanation. Each string follows
  the compact form `<title> with <yoe> yrs; <N> AI core skills; response rate <rate>.`

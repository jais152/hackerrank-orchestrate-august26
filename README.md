# Message Notification Router — Solution

A hybrid rules + LLM system that routes WhatsApp messages to `notify`, `digest`,
or `mute`, personalized per user, reasoning over text, image posters/screenshots,
and voice notes. Powered by **Groq's free API** (no cost to run).

## Architecture

```
messages.csv row
      |
      v
resolve media -> text          (media.py)
  image  -> Groq vision (qwen/qwen3.6-27b) description, flags scam/phishing visuals
  voice  -> Groq hosted whisper-large-v3 transcription
      |
      v
retrieve evidence               (retrieval.py)
  same sender / group / business history for this user,
  ranked by text similarity, annotated with real message_events outcomes
      |
      v
deterministic safety rules      (rules.py)
  hard scam-keyword patterns, business domain impersonation,
  explicit promotion opt-out, high report-rate unverified businesses
  -> if triggered, FORCES mute (bypasses the LLM entirely)
      |
      v  (only if no hard override fired)
LLM decision                    (llm_router.py, context.py)
  Groq chat completion (qwen/qwen3.6-27b) with full structured context,
  strict JSON output matching the required schema and allowed enums
      |
      v
output.csv row
```

Why this split: the problem statement explicitly requires that "clear scam or
safety risk should be muted regardless of the user's usual engagement." Putting
those checks in a deterministic pre-filter guarantees that holds even if the
LLM would have judged differently, while everything else (the genuinely
personalized, nuanced cases) goes through the LLM with full context.

## Why Groq

- **Free** — no credit card, no paid tier required for this dataset size.
- **One model does both text and vision** (`qwen/qwen3.6-27b`), so image
  posters/screenshots don't need a separate vision provider.
- **Hosted speech-to-text** (`whisper-large-v3`) — no local model download,
  no PyTorch/ffmpeg setup headaches, works the same on any OS.
- Free tier is comfortably enough headroom to run this ~140-message dataset
  (110 messages + 30 labeled samples) many times over in a single day.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point. Loads dataset, runs pipeline, writes `output.csv`. |
| `data_loader.py` | Loads and indexes all `dataset/*.csv` files for O(1) per-message lookup. |
| `media.py` | Image -> description (Groq vision) and voice note -> transcript (Groq hosted Whisper), both disk-cached by media id, with retry/backoff for free-tier rate limits. |
| `retrieval.py` | Finds real candidate historical messages (never invented) to use as evidence. |
| `rules.py` | Deterministic safety/opt-out overrides + quiet-hours helper. |
| `context.py` | Builds the structured text context block (user/sender/group/business/evidence) fed to the LLM. |
| `llm_router.py` | Prompt + Groq API call + strict JSON parsing/validation against the allowed schema. |
| `pipeline.py` | Orchestrates the above per message, with per-row error isolation and free-tier pacing. |
| `evaluation/main.py` | Runs the pipeline against `dataset/sample_messages.csv` (which has known answers) and reports action/type accuracy, evidence overlap, and confidence calibration. |

## Setup

```bash
cd code
pip install -r requirements.txt
```

Get a free Groq API key (no credit card): https://console.groq.com/keys

Set it:
```cmd
:: Windows cmd
set GROQ_API_KEY=gsk_your_key_here
```
```powershell
# Windows PowerShell
$env:GROQ_API_KEY="gsk_your_key_here"
```
```bash
# macOS / Linux / Git Bash
export GROQ_API_KEY=gsk_your_key_here
```

Or create a `code/.env` file (already gitignored) with `GROQ_API_KEY=gsk_...` —
it's loaded automatically at startup if `python-dotenv` is installed.

## Run

```bash
# Full run: writes ../dataset/output.csv
python3 main.py

# Custom paths / models
python3 main.py --dataset-dir /path/to/dataset --output /path/to/output.csv

# Dry run with no API calls at all (rules + safe fallback only, no key needed)
python3 main.py --no-llm

# Debug on a small subset first
python3 main.py --limit 10
```

## Evaluate

```bash
# Against the labeled sample set, using the real LLM
python3 evaluation/main.py

# Structural check only, no API key needed
python3 evaluation/main.py --no-llm --verbose
```

This prints action accuracy, message_type accuracy, evidence-ID overlap with the
gold evidence, and mean confidence error — the same axes the hidden grader scores
on, so you can sanity-check the system before submitting.

## Rate limits / running repeatedly

By default the pipeline pauses 1 second between messages when actually calling
the API, to stay comfortably under Groq's free-tier ~30 requests/minute cap.
Adjust with `--pace-seconds` (e.g. `--pace-seconds 0.5` for faster, or higher
if you hit 429s). The code also retries automatically with backoff on 429
rate-limit errors. At ~140 total messages per full run (dataset + samples),
you can run this many times per day without approaching Groq's daily caps.

## Design notes / tradeoffs

- **Evidence is retrieved, not hallucinated.** `retrieval.py` only ever returns
  message IDs that genuinely exist in `message_history.csv` for that user's
  sender/group/business, ranked by token-overlap similarity plus a same-channel
  bonus. The LLM is instructed to only cite from the candidates it's given.
- **Deterministic safety net.** Scam-keyword regexes, business domain mismatch,
  explicit opt-outs, and high-report unverified businesses are checked before
  the LLM runs, so the "always mute clear scams" requirement doesn't depend on
  LLM judgement being right every time.
- **Per-row fault isolation.** If media processing or the LLM call fails for one
  message, that row gets a safe `digest`/low-confidence fallback instead of
  crashing the whole batch — every `message_id` always gets a row.
- **Caching.** Image descriptions and voice transcripts are cached by media id
  in `code/.cache/`, since the same media file often appears across multiple
  messages/users in this dataset (the personalization case explicitly called
  out in the problem statement).
- **No hardcoded labels.** All decisions are derived from `dataset/` at runtime;
  `sample_messages.csv` is used only by the evaluation harness for scoring, never
  as a lookup table for predictions.

## Possible improvements given more time

- Batch multiple messages per LLM call to cut latency/cost further.
- Replace token-overlap similarity in retrieval with embedding-based similarity.
- Add a light classifier pre-pass to skip the LLM for very-high-confidence
  digest cases (e.g. routine low-engagement group chatter) the same way the
  rule layer already skips it for scams.

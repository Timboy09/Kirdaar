# Kirdaar — an engine for AI characters people come back to

> *Kirdaar* (किरदार): a character, a role.

**▶ Talk to the characters live in CineMachine:** https://cinemachine.vercel.app (streaming chat, long-term memory, voice and an LLM judge, running in the browser).

Kirdaar is an open-source stack for building **emotionally engaging AI roleplay characters** for Indian audiences. It covers the full loop from character writing to measured engagement:

```
 persona cards (YAML)          ──►  prompt + memory engine  ──►  self-hosted LLM (vLLM, multi-LoRA)
        │                                   │                              ▲
        ▼                                   ▼                              │
 synthetic data ─► judge filter ─► LoRA SFT ─► on-policy DPO ──────────────┘
                                            │
 eval harness (empathy · memory · in-character · human-likeness · narrative pull)
                                            │
 event log ─► engagement metrics (depth, D1/D7, TTFT) ─► A/B tests with bootstrap CIs
                                            │
 voice: ASR ─► streamed LLM ─► sentence chunker ─► streamed TTS   (time-to-first-audio)
```

## Characters

| id | character | language | what it tests |
|---|---|---|---|
| `bhai` | **Raghu Bhai**, a retired Dongri don who runs a chai stall | Bambaiya Hinglish | voice, protective empathy, refusing to glamorise crime |
| `pandit` | **Pandit Vishwanath Shastri**, a Banarasi astrologer | Hindi-heavy Hinglish | remembering birth details, hard limits on health and money claims |
| `kaala` | **Captain Kaala Samudri**, a 1700s Arabian Sea pirate | English plus sea words | interactive story, choices, narration vs. speech |
| `coach` | **Coach Simran**, an ex-kabaddi player turned fitness coach | Punjabi Hinglish | streaks, injury memory, one small action per reply |

Characters are data, not code: a writer adds a YAML file, and the same card drives prompting, training data, evals and voice.

> **Locked:** these four characters, their voices and delivery notes are approved by listeners as they are, and match CineMachine exactly. Add new characters alongside them; don't edit these without an explicit request. The recipe for new ones is in [CineMachine's playbook](https://github.com/Timboy09/pratyush-portfolio-AI-Dev/blob/main/docs/WHAT-MAKES-IT-WORK.md#7-the-recipe-for-new-characters-for-the-arena).

## What's inside

| Area | File | What it does |
|---|---|---|
| Persona | `kirdaar/persona.py` | Card → deterministic system prompt (same text in chat, training and eval) |
| Memory | `kirdaar/memory.py` | 3 tiers: verbatim window, rolling summary, embedded long-term facts with retrieval |
| Guards | `kirdaar/guards.py` | Zero-cost checks on every reply: character breaks, speaker-label leaks, speaking for the user |
| Engine | `kirdaar/engine.py` | Streaming replies, TTFT capture, JSONL event log, A/B tags |
| Metrics | `kirdaar/metrics.py` | Session depth (median/p75), session minutes, D1/D7 retention, user effort, break rate, TTFT p50/p95 |
| Experiments | `kirdaar/experiment.py` | Stable hash bucketing, bootstrap CI on depth lift |
| Evals | `kirdaar/evals/` | Anchored 1–5 rubrics, LLM-as-judge, position-debiased pairwise, scripted scenarios with memory probes |
| Data | `finetune/gen_data.py` | Teacher-model conversation synthesis across user types × moods, filtered by judge + heuristics |
| Training | `finetune/train_sft.py`, `make_dpo.py`, `train_dpo.py`, `merge.py` | LoRA SFT (assistant-only loss) → on-policy preference pairs → DPO against the SFT reference |
| Serving | `serving/docker-compose.yml`, `loadtest.py` | vLLM with prefix caching + multi-LoRA; load test → TTFT, ITL, throughput, **$ per 1k messages** |
| Voice | `voice/pipeline.py`, `docs/VOICE.md` | Sentence/clause chunker (Devanagari-aware) so TTS starts before the LLM finishes; `GeminiTTS` with each persona's voice and delivery note, model fallback, and the prompt rule CineMachine ships |

## Results

> ⚠️ **Fill this in with your own runs. Never publish numbers you didn't measure.** See `docs/ROADMAP.md`.

| Model | in_character | empathy | memory probe acc | human_likeness | narrative_pull | break rate |
|---|---|---|---|---|---|---|
| Base 7–8B open model + prompt only | _ | _ | _ | _ | _ | _ |
| + Kirdaar memory | _ | _ | _ | _ | _ | _ |
| + LoRA SFT | _ | _ | _ | _ | _ | _ |
| + DPO | _ | _ | _ | _ | _ | _ |

| Serving (1× L4, 7B, 150 output tokens) | conc 1 | conc 8 | conc 32 |
|---|---|---|---|
| TTFT p50 / p95 (s) | _ | _ | _ |
| $ / 1k messages | _ | _ | _ |

| Live pilot (N users, 14 days) | control | DPO variant |
|---|---|---|
| median session depth | _ | _ |
| D1 retention | _ | _ |

## Quickstart

```bash
pip install -r requirements.txt
pytest -q                                    # 19 tests, run offline

# chat with any OpenAI-compatible endpoint (Ollama shown; vLLM: http://localhost:8000/v1)
export LLM_BASE_URL=http://localhost:11434/v1
python -m kirdaar.cli --persona bhai --model qwen2.5:7b

python -m kirdaar.metrics data/events.jsonl --by persona
python -m kirdaar.evals.runner --suite data/eval_suite.yaml --model qwen2.5:7b \
    --judge-model gpt-4o-mini --judge-base-url https://api.openai.com/v1 --out reports/baseline
```

## Design decisions

1. **One adapter, many personas.** The system prompt stays in the training data, so the model learns to *follow cards* rather than memorise four characters. A new character ships the same day.
2. **Memory is retrieval, not context length.** Long context costs money on every turn and still gets "lost in the middle". Summary plus top-k facts keeps prompts bounded and turns memory into something you can test.
3. **Judge with anchored rubrics and pairwise comparisons in both orders.** Raw "rate 1–10" scores cluster around 7, and single-order pairwise picks favour position A.
4. **Optimise depth and retention, measure quality.** Eval scores are leading indicators. Users voting with their time is the ground truth, so every change goes through an A/B test.
5. **Time to first audio is the voice metric.** Chunk at the first speakable boundary; never wait for the full reply.

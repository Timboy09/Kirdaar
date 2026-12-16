# Interview prep: Founding Applied AI Engineer, Kavana

The founders will probe whether you *built* this or just *have* it. Every answer below should come out of your own runs by the end of the roadmap. Replace the generic parts with what actually happened to you.

## 1. "Walk me through your project."
2-minute structure: **problem → system → one hard decision → measured result → what you'd do next.**
> "Characters forget you and slip into assistant-speak, and those are the two things that kill session depth. I built Kirdaar: persona cards, 3-tier memory, a judge-based eval suite, LoRA SFT plus on-policy DPO, served on vLLM with multi-LoRA. The hard decision was memory via retrieval instead of long context, because cost per turn grows with context. The result: memory-probe accuracy went from __ to __, and in a __-user pilot, median session depth went from __ to __ (CI __)."

## 2. Questions to expect, and the core of each answer

**Fine-tuning**
- *LoRA vs. full fine-tune?* LoRA trains a low-rank update ΔW = BA (r ≪ d), so you train about 0.1–1% of the parameters, need little VRAM, and get swappable adapters. Full fine-tuning helps when you're teaching new knowledge or language ability. For style and persona, LoRA is enough.
- *Why SFT then DPO?* SFT teaches the format and voice. DPO pushes toward what is *preferred* among things the model already does, using pairwise data without a reward model. β controls how far it may drift from the reference.
- *DPO failure modes?* Length exploitation, verbosity, overly safe or bland replies, and collapse if pairs are noisy. Fixes: length-matched pairs, a lower β, judge calibration.
- *Catastrophic forgetting?* Low rank, few epochs, a mix of general chat data, and evals on general ability, not just persona scores.

**Evaluation**
- *How do you trust an LLM judge?* Anchored rubrics, measured agreement with human labels (Spearman), pairwise comparisons in both orders, and never letting the judge grade its own model family alone.
- *Offline vs. online?* Offline evals are fast leading indicators. Online A/B results on depth and retention are the truth. Show a case where they disagreed.
- *How do you measure "human-likeness" or "empathy"?* Rubric + judge + spot human review, plus proxies: user message length after the reply, and whether the user continues.

**Memory**
- *Why not just use a 128k context?* Cost and latency grow with context on every turn, recall degrades in the middle, and it isn't testable. Retrieval is bounded and debuggable.
- *What breaks?* Wrong-fact retrieval, contradictions between old and new facts (handle with timestamps and overwrite), and hallucinated "memories" (the judge's memory rubric catches these).

**Inference and cost**
- *What drives latency?* Prefill (prompt length, which prefix caching helps), decode (memory-bandwidth bound, helped by quantisation and speculative decoding), and queueing (helped by continuous batching).
- *How does vLLM serve many users?* PagedAttention manages KV cache in blocks, and continuous batching adds and removes requests every step.
- *Cost per message?* GPU $/hr ÷ (messages/hr at the target p95 TTFT). Know your own number from `loadtest.py`.
- *When to quantise?* When the eval drop is under your threshold and cost or latency matters. Show your AWQ/FP8 trade-off table.

**Voice**
- *What latency matters?* Time to first audio. Stream ASR → stream LLM → chunk at the first sentence → stream TTS. Target under ~1 second.
- *Hinglish specifics?* Code-mixed ASR errors, Roman-script Hindi to TTS (transliterate to Devanagari first for Hindi TTS), and prosody for drama.

**Product and metrics**
- *North-star metric for AI entertainment?* Messages per session plus D7 retention. Guardrail metrics: character-break rate, safety flags, cost per active user.
- *A change raised depth but dropped D7. Ship it?* Probably not. Depth might be coming from confusion or loops. Look at the conversations.

**Safety (they will ask, especially for gangster and astrologer characters)**
- Boundaries live in the persona card, guards check every reply, the gangster never gives real crime instructions, the astrologer makes no health or money predictions, and distress detection drops the act. Minors and romantic roleplay need age gating.

## 3. Questions *you* should ask them
1. What's the current stack: API models, self-hosted, or a mix? What's the cost per DAU today?
2. Which metric are you most unhappy with right now: depth, retention or latency?
3. How much of the conversation volume is voice vs. text, and in which languages?
4. How are new characters created today, and how long does one take?
5. What does "own a part of the company" mean in practice (ESOP range, vesting)?

## 4. Concepts to be fluent in (check off as you learn)
- [ ] Attention, KV cache, why decode is memory-bound
- [ ] Tokenisation, and why Hinglish and Devanagari inflate token counts
- [ ] Sampling: temperature, top-p, min-p, repetition/frequency penalty
- [ ] LoRA/QLoRA, rank/alpha, target modules
- [ ] SFT loss masking and chat templates
- [ ] DPO (Bradley-Terry, β), and briefly ORPO, KTO, GRPO
- [ ] Embeddings, vector search, reranking
- [ ] vLLM: PagedAttention, continuous batching, prefix caching, multi-LoRA
- [ ] Quantisation: AWQ, GPTQ, FP8, GGUF
- [ ] Speculative decoding
- [ ] A/B testing: bucketing, power, bootstrap CIs, novelty effects
- [ ] ASR/TTS basics, streaming, VAD

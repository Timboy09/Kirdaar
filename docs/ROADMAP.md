# 6-week plan: from repo to real numbers you can defend

The code is ready. What turns it into *experience* is running it yourself, hitting the problems, and getting measured results. Each week ends with an artifact you can show.

**Budget: about ₹4,000–8,000 total.** Use the free Kaggle (~30 GPU-hrs/week) and Colab T4 tiers for training; rent an L4/A10 (~$0.4–0.8/hr on RunPod, Vast or Modal) only for serving benchmarks and the pilot.

**Model choice:** pick the current best open 7–8B instruct model with strong Hindi/Hinglish (check the Qwen, Llama, Gemma and Sarvam families when you start). Use a 3–4B model on free T4s if needed.

---

### Week 1: Baseline and understanding
- [ ] Run `pytest`, then read every file until you can explain each function without notes
- [ ] Run Ollama locally (or Groq/Together free tiers) and chat with all 4 characters for 30+ minutes each
- [ ] Write down 20 failures you notice (repetition, breaking character, forgetting, bad Hinglish). **This list is gold for interviews.**
- [ ] Run the eval suite on the base model → `reports/baseline/summary.md`
- **Learn:** transformer basics, tokenisation (and why Hinglish costs more tokens), sampling (temperature, top-p, repetition penalty)

### Week 2: Memory and evals
- [ ] Swap `HashingEmbedder` for a real multilingual embedder (bge-m3 or multilingual-e5); measure memory-probe accuracy before and after
- [ ] Grow `eval_suite.yaml` to 30+ scenarios (8 per character, including adversarial "are you a bot" and distress turns)
- [ ] **Calibrate the judge:** hand-score 50 replies yourself, compute agreement (Spearman) with the judge, and tune the rubrics until it's above 0.6
- **Learn:** embeddings, cosine similarity, RAG, LLM-as-judge biases (position, length, self-preference)

### Week 3: Data and SFT
- [ ] `gen_data.py` → 1,500–3,000 conversations (teacher via API, roughly $5–20)
- [ ] Read 100 samples by hand and fix the generator prompt. Data quality beats quantity.
- [ ] `train_sft.py` on Kaggle/Colab. Log the loss curves and screenshot them.
- [ ] Eval SFT against baseline → fill in the first two rows of the README table
- **Learn:** LoRA/QLoRA maths (low-rank ΔW = BA), learning rate and rank trade-offs, overfitting signs, chat templates

### Week 4: Preferences (DPO)
- [ ] Serve the SFT model, then run `make_dpo.py` → 1–3k on-policy pairs
- [ ] `train_dpo.py`, eval, and check for **length exploitation** (did replies get longer?)
- [ ] Run a pairwise SFT-vs-DPO comparison on 200 prompts and report the win rate
- **Learn:** RLHF → DPO derivation (Bradley-Terry, implicit reward, β), reward hacking

### Week 5: Serving and voice
- [ ] Deploy `serving/docker-compose.yml` on a rented L4 with multi-LoRA
- [ ] `loadtest.py` at concurrency 1/8/32/64, with and without `--enable-prefix-caching` → fill in the serving table
- [ ] Try an AWQ/FP8 quantised model: quality delta (eval suite) vs. cost delta. **This is the cost/quality trade-off the JD asks about.**
- [ ] Voice demo: faster-whisper + Indic Parler-TTS. Measure time-to-first-audio and record a 60-second demo video of Raghu Bhai speaking.
- **Learn:** KV cache, PagedAttention, continuous batching, prefix caching, quantisation (AWQ, GPTQ, FP8), speculative decoding

### Week 6: Live pilot (the metric you *own*)
- [ ] Ship a Telegram bot or simple web chat (the engine already logs events)
- [ ] Recruit 50–150 real users through your own networks (RS EduPoint students, PlusSub audience, Instagram)
- [ ] Split users 50/50 with `experiment.assign()`: SFT vs. DPO
- [ ] After 10–14 days run `metrics.py --by variant` and `compare_depth()` → fill in the pilot table, **honestly, including null results**
- [ ] Write a 1-page technical blog post: "What made users talk longer to an AI gangster"

**Done = a GitHub repo with real numbers, a demo video, a blog post, and a live link.** That is the "record of owning and improving a measurable metric" the JD calls a strong plus.

# Application kit for Kavana

## The positioning (read this first)

The JD asks for "2–4 years hands-on production GenAI experience". **Don't claim jobs or years you don't have.** These founders scaled KukuFM. They will check, and one fabricated line ends the conversation. Your honest angle is stronger than you think:

> **"I'm a game and narrative designer who became an applied AI engineer to build exactly what Kavana builds: characters people come back to. Here is a working system, real eval numbers, and a live pilot where I moved a real engagement metric."**

What you bring that most ML engineers don't:
- **Character and narrative design.** You know what makes a character compelling (hooks, stakes, voice, player agency). Most engineers can tune a loss but can't write Raghu Bhai.
- **Product and growth sense.** You run RS EduPoint and PlusSub Marketing, so you can recruit pilot users and think about retention like a founder.
- **Proof of execution.** A shipped, measured system beats "2 years at Company X" for a founding role.

Apply **after Week 6** of the roadmap, when the tables have real numbers. If you want to apply sooner, do it at Week 3 with the baseline and SFT numbers and say the pilot is running.

---

## Resume: projects section (fill in only measured numbers)

**Kirdaar: open-source engine for AI roleplay characters** · Python, PyTorch, TRL, PEFT, vLLM · [github.com/Timboy09/Kirdaar](https://github.com/Timboy09/Kirdaar) · [live demo: CineMachine](https://pratyush-portfolio-ai-dev.vercel.app) · [demo video]
- Built an end-to-end character stack (persona cards → 3-tier memory → LoRA SFT → on-policy DPO → vLLM multi-LoRA serving) for 4 Hinglish characters.
- Designed an eval harness with 5 anchored rubrics (in-character, empathy, memory, human-likeness, narrative pull), position-debiased pairwise judging, and scripted memory probes; judge–human agreement ρ = __.
- Raised memory-probe accuracy from __% to __% using retrieval-based long-term memory instead of long context, while holding the prompt at ≤ __ tokens.
- SFT + DPO improved in-character score from __ to __ and cut the character-break rate from __% to __%, with a __% pairwise win rate over the base model.
- Self-hosted a 7–8B model on 1× L4 with prefix caching and multi-LoRA: TTFT p50 __ s at __ concurrent users, $__ per 1k messages; AWQ quantisation cut cost __% for a __-point eval drop.
- Ran a __-user, 14-day A/B pilot via Telegram: the DPO variant changed median session depth by __% (95% CI __ to __) and D1 retention from __ to __.
- Built a streaming voice loop (faster-whisper → LLM → clause chunker → Indic TTS) with __ ms time to first audio.

**[RS EduPoint]** Founder · [dates] · one line with a real metric (students, courses, revenue)
**[PlusSub Marketing]** Founder / Creative Director · [dates] · one line with a real metric
**[Game projects]** · narrative and systems design · link to your best one

---

## Email to Kunal

**Subject:** Founding Applied AI Engineer: I built an AI gangster who remembers you (demo + numbers)

Hi Kunal,

I'm applying for the Founding Applied AI Engineer role. Instead of a cover letter, here's what I built to show how I'd work at Kavana:

**Kirdaar** (https://github.com/Timboy09/Kirdaar; talk to the characters live in CineMachine, https://pratyush-portfolio-ai-dev.vercel.app): an open-source character engine with four Hinglish characters (a retired Dongri don, a Banarasi astrologer, an Arabian Sea pirate captain and a fitness coach).

- **Fine-tuning:** LoRA SFT → on-policy DPO on a 7–8B open model. In-character score __ → __; break rate __% → __%.
- **Memory:** retrieval-based long-term memory. Recall accuracy __% → __%.
- **Serving:** self-hosted on vLLM with multi-LoRA. TTFT p50 __ s, $__ per 1k messages.
- **Owned metric:** a __-user A/B pilot. Median session depth __% (CI __ to __).
- **Voice:** __ ms to first audio. 60-second demo: [link]

My background is game and narrative design, plus founding two small companies, so I think about characters the way a writer does and about retention the way a founder does. I'd love to bring both to Kavana.

My resume is attached. I'm in Bangalore and available to start [date].

[Name]
[Phone] · [GitHub] · [LinkedIn]

---

## Before you hit send
- [ ] Every number is from your own run, and you can reproduce it live
- [ ] You can explain every file in the repo without notes
- [ ] The demo video shows a real conversation, including one where memory works
- [ ] The README lists limitations and null results honestly
- [ ] The repo is public, with a clean commit history (commit as you go; don't push it all at once)

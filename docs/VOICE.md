# Voice

Kirdaar's shipped voice is **Gemini TTS**, the same voice CineMachine uses (https://cinemachine.vercel.app). Each persona card has two voice fields:

```yaml
voice_id: Algenib   # a Gemini prebuilt voice
voice_style: "Say this slowly in a deep, gravelly, warm Mumbai street voice, like a protective old don"
```

| Character | voice_id | Delivery |
|---|---|---|
| Raghu Bhai | Algenib | slow, deep, gravelly Mumbai don |
| Pandit | Charon | warm, slow, mellow 65-year-old Banarasi priest with a chuckle (recast from Gacrux, which reads as a woman's voice) |
| Kaala | Fenrir | theatrical, rough pirate captain |
| Coach Simran | Laomedeia | high-energy, teasing Punjabi coach |

## The locked setup (listener-approved)

`voice/pipeline.py` → `GeminiTTS`:

1. **Model order:** `gemini-3.1-flash-tts-preview`, then `gemini-2.5-flash-preview-tts`, then `gemini-3.8-flash-lite-tts`. A model is skipped when it is overloaded or out of quota (429/5xx).
2. **Prompt:** `"<voice_style>: <line>"`. The 3.1 and 2.5 voices *perform* that note.
3. **The 3.8 Lite voice reads the note aloud.** It said "Say this slowly in a deep, gravelly…" before the line and garbled Roman-script Hinglish ("Aa bhatija" became "Aawatichan"). It is therefore kept last, and gets the note and the line as separate, labelled sections.

## How this was found

Every model's audio was transcribed by a second model, with an instruction to include any spoken instructions. That gives a cheap, automatic check for "the TTS read the prompt" and for pronunciation drift. Clip length is a useful extra signal: reading the note aloud made a 6–8 s line run to about 14 s.

Lesson: separating the note from the line fixed the 3.8 voice, but it flattened the acting on the older voices. Listeners preferred the original performance. So the rule is per model, not one prompt for all, and `tests/test_voice_and_serving.py` locks it in.

## Open-source alternatives (evaluated)

| Model | Licence | Hindi | Notes |
|---|---|---|---|
| Kokoro-82M | Apache-2.0 | 4 voices | Runs on CPU or in the browser. Good pronunciation, but **needs Devanagari**: Roman-script Hinglish comes out unintelligible. Neutral acting. |
| Piper (hi_IN rohan/pratham/priyamvada) | MIT | 3 voices | Fast on CPU. Devanagari only. Neutral acting. |
| AI4Bharat Indic Parler-TTS | Apache-2.0 | yes | Takes voice descriptions; needs a GPU. |
| AI4Bharat IndicF5 | MIT | yes | Voice cloning; needs a GPU. |

To self-host, transliterate Roman Hinglish to Devanagari before TTS (have the LLM emit both, or use IndicXlit), then use Parler-TTS for character delivery.

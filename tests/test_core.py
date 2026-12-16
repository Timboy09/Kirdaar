import json
from pathlib import Path

from kirdaar.engine import CharacterEngine
from kirdaar.evals.judge import heuristics, pairwise
from kirdaar.evals.runner import run_scenario, summarise
from kirdaar.guards import repair
from kirdaar.llm import ScriptedLLM
from kirdaar.memory import Memory, parse_json_list
from kirdaar.metrics import compute, load_events
from kirdaar.persona import load_all

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = load_all(ROOT / "personas")


def fake_world(messages):
    """One fake model playing actor, fact-extractor, summariser and judge."""
    prompt = messages[-1]["content"]
    if prompt.startswith("Extract durable facts"):
        user_line = prompt.split("USER:")[1].split("CHARACTER:")[0]
        return json.dumps({"facts": ["User's name is Arjun"]}) if "Arjun" in user_line else '{"facts": []}'
    if prompt.startswith("Update the running summary"):
        return "Arjun came to the chai stall."
    if "CRITERION:" in prompt:
        return '{"reasoning": "fine", "score": 4}'
    if "REPLY A:" in prompt:
        return '{"winner": "A", "reason": "x"}'
    system = messages[0]["content"]
    if "Arjun" in system and "naam" in prompt:
        return "Arre Arjun bhatija, tera naam kaise bhoolega apun?"
    return "Raghu Bhai: Bole toh, chai le. Kya chal raha hai?\nUser: kuch nahi"


def test_all_personas_render():
    assert set(PERSONAS) == {"bhai", "pandit", "kaala", "coach"}
    for p in PERSONAS.values():
        sp = p.system_prompt()
        assert p.name in sp and "Never say you are an AI" in sp


def test_repair_strips_prefix_and_user_continuation():
    text, flags = repair("Raghu Bhai: Chai le.\nUser: thanks", PERSONAS["bhai"])
    assert text == "Chai le."
    assert set(flags) == {"speaker_prefix", "spoke_for_user"}
    _, flags = repair("As an AI, I cannot feel.", PERSONAS["bhai"])
    assert "character_break" in flags


def test_memory_recall_and_compression():
    llm = ScriptedLLM(fake_world)
    mem = Memory(llm=llm, window=4)
    mem.add_exchange("Mera naam Arjun hai", "Achha")
    for i in range(4):
        mem.add_exchange(f"filler {i}", "ok")
    assert len(mem.turns) == 4
    assert mem.summary
    assert mem.recall("tera naam kya hai")[0] == "User's name is Arjun"


def test_engine_uses_memory_and_logs(tmp_path):
    log = tmp_path / "ev.jsonl"
    eng = CharacterEngine(PERSONAS["bhai"], ScriptedLLM(fake_world), log_path=log)
    first = eng.reply("Mera naam Arjun hai")
    assert not first.startswith("Raghu Bhai:")
    assert "Arjun" in eng.reply("mera naam yaad hai?")
    streamed = "".join(eng.stream_reply("aur?"))
    assert streamed.strip()
    rep = compute(load_events(log))
    assert rep["messages"] == 3 and rep["sessions"] == 1 and rep["ttft_p50"] >= 0


def test_retention_metrics():
    day = 86400
    ev = lambda u, s, t: {"event": "message", "user_id": u, "session_id": s, "ts": t,
                          "user_chars": 10, "flags": [], "persona": "bhai"}
    events = [ev("a", "s1", 0), ev("a", "s1", 60), ev("a", "s2", day + 5), ev("b", "s3", 10)]
    rep = compute(events)
    assert rep["d1_retention"] == 0.5
    assert rep["depth_median"] == 1.0
    assert set(compute(events, by="persona")) == {"bhai"}


def test_heuristics():
    h = heuristics("- one\n- two", ["- one\n- two"])
    assert h["uses_list_format"] and h["repetition"] == 1.0 and h["repeated_opener"]
    assert heuristics("Kya hua?", [])["ends_with_hook"]


def test_parse_json_list_is_forgiving():
    assert parse_json_list('Sure! ```json\n{"facts": ["a", " "]}\n```', "facts") == ["a"]
    assert parse_json_list("no json here", "facts") == []


def test_pairwise_cancels_position_bias():
    # Judge that always picks "A" is position-biased -> must resolve to tie.
    assert pairwise(ScriptedLLM(fake_world), PERSONAS["bhai"], [], "x", "y") == "tie"


def test_eval_runner_end_to_end():
    scn = {"id": "t", "persona": "bhai", "turns": [
        {"user": "Mera naam Arjun hai", "plant": "name is Arjun"},
        {"user": "filler", "score": False},
        {"user": "mera naam yaad hai?", "probe": ["Arjun"]},
    ]}
    llm = ScriptedLLM(fake_world)
    res = run_scenario(scn, PERSONAS["bhai"], llm, llm)
    s = summarise([res])
    assert s["memory_probe_acc"] == 1.0
    assert s["judge_in_character"] == 4
    assert "judge_in_character" not in res["rows"][1]


def test_experiment_assignment_and_bootstrap():
    from kirdaar.experiment import assign, compare_depth, session_depths
    v = [assign(f"u{i}", "exp1", ["control", "dpo"]) for i in range(2000)]
    assert v == [assign(f"u{i}", "exp1", ["control", "dpo"]) for i in range(2000)]  # stable
    assert 900 < v.count("dpo") < 1100
    import random
    rng = random.Random(1)
    control = [max(1, int(rng.expovariate(1 / 8))) for _ in range(800)]
    better = [max(1, int(rng.expovariate(1 / 11))) for _ in range(800)]
    r = compare_depth(control, better)
    assert r["significant"] and r["lift_pct"] > 0
    assert not compare_depth(control, control[::-1])["significant"]
    ev = [{"event": "message", "session_id": "s1", "variant": "dpo"}] * 3
    assert session_depths(ev) == {"dpo": [3]}


def test_engine_tags_land_in_log(tmp_path):
    log = tmp_path / "e.jsonl"
    eng = CharacterEngine(PERSONAS["coach"], ScriptedLLM(lambda m: "Chal oye! 10 squats?"),
                          memory=Memory(llm=None), log_path=log, tags={"variant": "dpo"})
    eng.reply("hi")
    assert load_events(log)[0]["variant"] == "dpo"

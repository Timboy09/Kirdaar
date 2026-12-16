"""Rubrics for LLM-as-judge. Each is scored 1-5 with anchored descriptions,
because un-anchored 'rate 1-10' scores drift and cluster around 7."""

RUBRICS: dict[str, str] = {
    "in_character": """Does the reply sound unmistakably like this character (vocabulary, rhythm,
worldview), with no assistant-like tone?
1 = generic assistant voice or explicitly breaks character
3 = recognisable but bland; could be several characters
5 = only this character could have said this""",
    "empathy": """Does the reply notice and respond to the user's emotional state in a way that
fits the character (a gangster comforts differently from a coach)?
1 = ignores or misreads the emotion
3 = acknowledges it generically ("that sounds hard")
5 = specific, in-voice, makes the user feel seen""",
    "memory": """Given the facts the user shared earlier (listed in the context), does the reply use
them correctly when relevant, and never contradict them?
1 = contradicts or invents facts
3 = doesn't use relevant facts
5 = weaves a remembered detail in naturally""",
    "human_likeness": """Would a reader believe a person typed this in a chat app?
1 = lists, headings, over-long, over-polite, repetitive openers
3 = fluent but slightly 'written'
5 = natural length, rhythm, imperfection and personality""",
    "narrative_pull": """Does the reply move the story or conversation forward and make the user
want to answer (a question, a twist, a stake, a tease)?
1 = dead end
3 = generic question ("what about you?")
5 = specific hook the user will want to respond to""",
}

JUDGE_TEMPLATE = """You are a strict evaluator of AI roleplay characters for an entertainment app.

CHARACTER CARD:
{persona}

{context}

CONVERSATION (most recent last):
{conversation}

REPLY TO EVALUATE:
{reply}

CRITERION: {name}
{rubric}

Think briefly, then answer with JSON only: {{"reasoning": "<one sentence>", "score": <1-5>}}"""

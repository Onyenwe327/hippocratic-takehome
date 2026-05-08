"""
Before submitting the assignment, describe here in a few sentences what you would have built next if you spent 2 more hours on this project:

With 2 more hours I would add: (1) streaming output so the story appears word-by-word for a more magical reveal,
(2) a post-story user feedback loop where the reader can request specific changes ("make it funnier", "add a dragon"),
and (3) TTS integration (e.g. gTTS or ElevenLabs) to actually read the story aloud — the full bedtime experience.
"""

# ---------------------------------------------------------------------------
#  SYSTEM BLOCK DIAGRAM
# ---------------------------------------------------------------------------
#
#   ┌─────────────────────────────────────────────────────────┐
#   │                      User Input                          │
#   └────────────────────────┬────────────────────────────────┘
#                            │
#                            ▼
#   ┌─────────────────────────────────────────────────────────┐
#   │               Intent Classifier                          │
#   │  • Detects story type (adventure / animal / fantasy /   │
#   │    bedtime / friendship)                                 │
#   │  • Selects structure template + tone guideline          │
#   └────────────────────────┬────────────────────────────────┘
#                            │  type + template + tone
#                            ▼
#   ┌─────────────────────────────────────────────────────────┐◄──────────────┐
#   │               Storyteller Agent                          │               │
#   │  Story arc: Setup → Problem → Resolution → Moral        │               │
#   │  Warm vocabulary, ages 5–10                             │               │
#   └────────────────────────┬────────────────────────────────┘               │
#                            │  draft story                                    │
#                            ▼                                                 │
#   ┌─────────────────────────────────────────────────────────┐               │
#   │               LLM Judge Agent                            │               │
#   │  Scores (1–5) on four dimensions:                       │    feedback    │
#   │    • age_appropriateness                                │  + suggestions │
#   │    • vocabulary_difficulty                              │               │
#   │    • story_arc_completeness                             │               │
#   │    • engagement_fun                                     │               │
#   └────────────────────────┬────────────────────────────────┘               │
#                            │                                                 │
#               avg score < 4.0 AND iterations < 2? ─── yes ─────────────────┘
#                            │
#                           no
#                            │
#                            ▼
#   ┌─────────────────────────────────────────────────────────┐
#   │                   Final Output                           │
#   │  • Polished story                                        │
#   │  • Judge scores + suggestions                            │
#   │  • Number of refinement rounds                           │
#   └─────────────────────────────────────────────────────────┘
#
# ---------------------------------------------------------------------------

import json
import os
import re

from openai import OpenAI

# ---------------------------------------------------------------------------
#  Story type registry — each type carries a structure template and tone guide
# ---------------------------------------------------------------------------

STORY_TYPES: dict[str, dict[str, str]] = {
    "adventure": {
        "template": (
            "A brave hero sets off on a journey, faces a daunting obstacle, "
            "discovers inner courage, and returns home changed."
        ),
        "tone": (
            "Exciting but safe — high energy with a warm landing. "
            "Use vivid action words and short punchy sentences."
        ),
    },
    "animal": {
        "template": (
            "A lovable animal character has a problem in their natural world, "
            "tries creative solutions, and learns something about friendship or nature."
        ),
        "tone": (
            "Playful and warm. Give the animal a distinct personality. "
            "Use gentle humour and sensory details."
        ),
    },
    "fantasy": {
        "template": (
            "A child discovers a magical world or object, uses imagination to solve "
            "a problem, and returns with a new perspective."
        ),
        "tone": (
            "Whimsical and wonder-filled. Lean into magical imagery. "
            "Keep the magic internally consistent and comforting."
        ),
    },
    "bedtime": {
        "template": (
            "A gentle winding-down story where a character completes a cosy evening "
            "ritual, feels safe and loved, and drifts peacefully to sleep."
        ),
        "tone": (
            "Soft, slow, and soothing. Use calming, repetitive rhythms. "
            "Lower the energy progressively as the story nears its end."
        ),
    },
    "friendship": {
        "template": (
            "Two very different characters meet, misunderstand each other, work "
            "through the conflict together, and become friends."
        ),
        "tone": (
            "Heartfelt and inclusive. Show, don't tell, the emotional journey. "
            "Leave the reader with a warm, hopeful feeling."
        ),
    },
}

MODEL = "gpt-3.5-turbo"
SCORE_THRESHOLD = 4.0
MAX_REFINEMENTS = 2


# ---------------------------------------------------------------------------
#  Shared LLM helper
# ---------------------------------------------------------------------------

def _call_model(
    client: OpenAI,
    system: str,
    user: str,
    max_tokens: int = 1500,
    temperature: float = 0.7,
) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content


def clean_story(text: str) -> str:
    """Remove bold section-header lines (**Setup:**, **Problem:**, etc.) from story text."""
    header_re = re.compile(r'^\*\*(Setup|Problem|Resolution|Moral):?\*\*\s*$', re.IGNORECASE)
    return '\n'.join(line for line in text.splitlines() if not header_re.match(line))


# ---------------------------------------------------------------------------
#  Agent 1 — Intent Classifier
# ---------------------------------------------------------------------------

def classify_intent(client: OpenAI, user_input: str) -> dict:
    """Classify user request into a story type and return the matching template + tone."""
    system = (
        "You are an expert children's story classifier. "
        "Classify the request into exactly one of: adventure, animal, fantasy, bedtime, friendship. "
        'Reply with ONLY a JSON object: {"type": "<type>", "reason": "<one sentence>"}'
    )
    raw = _call_model(client, system, user_input, max_tokens=150, temperature=0.1)

    match = re.search(r'\{.*?\}', raw, re.DOTALL)
    try:
        data = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        data = {}

    story_type = data.get("type", "fantasy").lower()
    if story_type not in STORY_TYPES:
        story_type = "fantasy"

    return {
        "type": story_type,
        "reason": data.get("reason", ""),
        **STORY_TYPES[story_type],
    }


# ---------------------------------------------------------------------------
#  Agent 2 — Storyteller
# ---------------------------------------------------------------------------

def generate_story(
    client: OpenAI,
    user_input: str,
    intent: dict,
    feedback: str = "",
) -> str:
    """Generate (or refine) a bedtime story using the classified intent and optional judge feedback."""
    feedback_block = (
        f"\n\nThe previous draft scored below 4.0. Address these specific issues:\n{feedback}"
        if feedback else ""
    )
    system = (
        "You are a warm, gifted children's storyteller writing for ages 5–10. "
        "Always follow a clear four-part arc labelled with headers: "
        "**Setup**, **Problem**, **Resolution**, **Moral**. "
        "Use simple vocabulary (nothing a 6-year-old wouldn't know), short paragraphs, "
        "and vivid but gentle imagery. End every story with an explicit, one-sentence moral."
    )
    user = (
        f"Story request: {user_input}\n\n"
        f"Story type: {intent['type']}\n"
        f"Structure template: {intent['template']}\n"
        f"Tone guideline: {intent['tone']}"
        f"{feedback_block}\n\n"
        "Write the complete story now. Aim for 350–500 words."
    )
    return _call_model(client, system, user, max_tokens=1200, temperature=0.8)


# ---------------------------------------------------------------------------
#  Agent 3 — LLM Judge
# ---------------------------------------------------------------------------

def judge_story(client: OpenAI, story: str) -> dict:
    """Evaluate the story on four dimensions; return scores (1–5) and improvement suggestions."""
    system = (
        "You are a strict children's literature quality judge. "
        "Evaluate the story on four dimensions, each scored 1–5 (5 = excellent):\n"
        "  1. age_appropriateness  — themes, length, and complexity suit ages 5–10\n"
        "  2. vocabulary_difficulty — simple enough for a 6-year-old to follow aloud\n"
        "  3. story_arc_completeness — clear Setup, Problem, Resolution, and Moral\n"
        "  4. engagement_fun       — imaginative, emotionally resonant, keeps attention\n\n"
        "Return ONLY valid JSON in exactly this shape (no markdown, no extra keys):\n"
        '{"scores": {"age_appropriateness": <int>, "vocabulary_difficulty": <int>, '
        '"story_arc_completeness": <int>, "engagement_fun": <int>}, '
        '"suggestions": "<concrete improvements as a single paragraph>"}'
    )
    raw = _call_model(
        client,
        system,
        f"Story to evaluate:\n\n{story}",
        max_tokens=600,
        temperature=0.1,
    )

    match = re.search(r'\{.*\}', raw, re.DOTALL)
    try:
        result = json.loads(match.group()) if match else {}
        # validate expected keys exist
        _ = result["scores"]["age_appropriateness"]
        return result
    except (json.JSONDecodeError, KeyError):
        return {
            "scores": {
                "age_appropriateness": 3,
                "vocabulary_difficulty": 3,
                "story_arc_completeness": 3,
                "engagement_fun": 3,
            },
            "suggestions": raw,
        }


def _average_score(judgment: dict) -> float:
    scores = judgment.get("scores", {})
    return sum(scores.values()) / len(scores) if scores else 0.0


# ---------------------------------------------------------------------------
#  Orchestrator + CLI
# ---------------------------------------------------------------------------

def main() -> None:
    name = input("What's your name? ").strip()
    user_input = input("What kind of story do you want to hear? ").strip()
    if not user_input:
        user_input = (
            "A story about a girl named Alice and her best friend Bob, "
            "who happens to be a cat."
        )

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    print("\nClassifying your story request...")
    intent = classify_intent(client, user_input)
    print(f"  Type detected : {intent['type']}")
    print(f"  Reason        : {intent['reason']}\n")

    print("Writing your story...")
    story = generate_story(client, user_input, intent)

    print("Judging the story...")
    judgment = judge_story(client, story)
    avg = _average_score(judgment)
    refinements = 0

    # --------------- Refinement loop ----------------------------------------
    while avg < SCORE_THRESHOLD and refinements < MAX_REFINEMENTS:
        refinements += 1
        print(f"  [Round {refinements}] Average score {avg:.2f} < {SCORE_THRESHOLD} — rewriting with feedback...")
        story = generate_story(client, user_input, intent, feedback=judgment["suggestions"])
        judgment = judge_story(client, story)
        avg = _average_score(judgment)

    # --------------- Final output -------------------------------------------
    divider = "=" * 62

    print(f"\n{divider}")
    print("  FINAL STORY")
    print(divider)
    print(clean_story(story))

    print(f"\n{divider}")
    print("  JUDGE'S FINAL SCORES")
    print(divider)
    for dim, score in judgment["scores"].items():
        label = dim.replace("_", " ").title()
        bar = "★" * score + "☆" * (5 - score)
        print(f"  {label:<30} {bar}  ({score}/5)")
    print(f"  {'Average':<30} {avg:.2f} / 5.0")
    print(f"\n  Suggestions: {judgment['suggestions']}")
    print(f"\n  Refinement rounds completed: {refinements} / {MAX_REFINEMENTS}")
    print(divider)

    revision = input("\nWould you like to change anything about the story? (press Enter to skip) ").strip()
    if revision:
        revised_input = f"{user_input} — additional request: {revision}"
        print("\nRewriting your story...")
        story = generate_story(client, revised_input, intent)
        print(f"\n{divider}")
        print("  REVISED STORY")
        print(divider)
        print(clean_story(story))

    print(f"\n🌙 Goodnight, {name}! Sweet dreams. 💫")


if __name__ == "__main__":
    main()

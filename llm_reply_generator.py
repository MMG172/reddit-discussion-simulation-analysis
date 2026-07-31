import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from recent_sim import build_reply_prompt

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading reply-generation model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
    device_map="cpu"
)
print("Reply-generation model loaded.")


def clean_generated_text(text: str) -> str:
    text = text.strip()

    # Remove wrapping quotes if present
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ["'", '"']:
        text = text[1:-1].strip()

    # Collapse repeated whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def is_bad_reply(text: str, persona: str) -> bool:
    if not text:
        return True

    cleaned = text.strip()
    lowered = cleaned.lower()

    if len(cleaned) < 8:
        return True

    if len(cleaned) > 180:
        return True

    bad_patterns = [
        "#metgala",
        "#metgala2025",
        "just got back from",
        "i was at the met gala",
        "i was there",
        "at the gala",
        "as an ai",
        "i am an ai",
        "sorry for",
        "i apologize",
        "what's your favorite part",
        "what do you think",
        "can't wait",
        "red carpet tonight",
        "backstage tomorrow",
        "swoon with joy",
        "true inspiration",
        "stunning ensemble",
        "turn tragedy into fabulous"
    ]
    extra_bad_patterns = [
    "i'm sorry",
    "im sorry"
]

    for pattern in bad_patterns:
        if pattern in lowered:
            return True
    for pattern in extra_bad_patterns:
        if pattern in lowered:
            return True
    # too many exclamation marks
    if cleaned.count("!") > 1:
        return True

    # any question mark at all is too risky for now
    if "?" in cleaned:
        return True
    
    if cleaned[-1] not in ".!?":
        return True
    

    # emoji block
    emoji_patterns = ["🥂", "🌟", "✨", "😍", "🔥", "😂", "😄", "😢"]
    for emoji in emoji_patterns:
        if emoji in cleaned:
            return True

    # incomplete / cut-off endings
    bad_endings = [
        "equal",
        "though",
        "this year",
        "all these",
        "of course",
        "probably better",
        "the whole thing was"
    ]
    for ending in bad_endings:
        if lowered.endswith(ending):
            return True

    # casual observer should stay plain
    if persona == "casual_observer":
        persona_bad = [
            "oh no",
            "aw man",
            "totally agree",
            "obsessed",
            "electric",
            "amazing this year"
        ]
        for pattern in persona_bad:
            if pattern in lowered:
                return True

    # fashion enthusiast should not become poetic or generic
    if persona == "fashion_enthusiast":
        persona_bad = [
            "totally agree",
            "can't wait",
            "swoon",
            "so excited",
            "what do you think"
        ]
        for pattern in persona_bad:
            if pattern in lowered:
                return True

    # critic should not use celebrity-fan language
    if persona == "critic_snarker":
        persona_bad = [
            "omg",
            "so disappointed",
            "can't wait",
            "love this",
            "so cool"
        ]
        for pattern in persona_bad:
            if pattern in lowered:
                return True

    return False


def fallback_reply(agent_row) -> str:
    persona = agent_row["persona"]

    templates = {
        "fashion_enthusiast": "I actually like this take. The outfit details make more sense the longer you look at it.",
        "critic_snarker": "No, this still does not work for me. It feels messy and overpraised.",
        "celebrity_fan": "I get what you mean, but I am still obsessed with the celebrity energy here.",
        "casual_observer": "Fair point. I can see both sides on this one."
    }

    return templates.get(persona, "Interesting point.")


def generate_llm_reply(agent_row, parent_text: str):
    prompt = build_reply_prompt(agent_row, parent_text)

    messages = [
        {
            "role": "system",
            "content": (
    "You are roleplaying as a single Reddit user in a Met Gala discussion thread. "
    "Write only the Reddit reply text itself. "
    "Keep it short, casual, and natural like a real Reddit reply. "
    "Most replies should be 1 or 2 short sentences. "
    "Avoid dramatic language, emojis, hashtags, and follow-up questions. "
    "Do not claim first-hand attendance at the event unless explicitly stated. "
    "Do not act like an assistant. "
    "Do not apologize. "
    "Do not invent details that are not in the parent content. "
    "Do not sound polished, poetic, or overly enthusiastic unless the persona strongly requires it."
)
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer([text], return_tensors="pt")

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=35,
        do_sample=True,
        temperature=0.6,
        top_p=0.85,
        pad_token_id=tokenizer.eos_token_id
    )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):]
    raw_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    cleaned_text = clean_generated_text(raw_text)

    used_fallback = False
    if is_bad_reply(cleaned_text, agent_row["persona"]):
        cleaned_text = fallback_reply(agent_row)
        used_fallback = True

    return cleaned_text, used_fallback, raw_text
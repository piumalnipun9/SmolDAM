"""Turn a long localized description (DAM style) into a SmolDAM target: colour + name, 2-3 words, plus quoted text if useful.

The rewriting LLM sees only text (category + long caption), never the image, so it can shorten but not invent.
`check()` rejects outputs that break the rules; rejected objects are retried or dropped.
"""
import re

SYSTEM = """You turn a long description of one object into a very short label for a robot's scene graph.
A planning assistant will read the label. Write what a person would say to point the object out:
its colour and its name, like "red mug", "brown wallet", "white shoes".

Rules:
- Use 2 or 3 words; 4 only if the object's name itself needs it. One noun phrase, no sentence, no period.
- Name: the most common everyday name the description supports ("office chair", not "seating furniture").
  The category is a hint, not a must. Use the plural for a pair or a group ("white shoes").
- Colour: the one main colour. If the description gives no colour, use the material instead.
- Material only if people normally say it with the name ("wooden table", "glass bottle", "ceramic mug").
- Leave out parts, shape, size, texture, pattern, condition, decoration and what the object contains.
- Text: only if the object is a sign, or a label or number that tells the object apart, and the description
  quotes the text. Then add it after the label, with the description's exact spelling and capitals:
  reading "EXIT", number "204", labeled "500 ml". These words do not count towards the 2 to 4.
  If the text is long, quote only its main words.
- Never mention that there is text, writing, a logo or a brand without quoting useful text.
- Do not quote brand names, logos, slogans or advertising text.
- Never invent anything. Do not describe position, surroundings, other objects, actions or lighting.
- Surfaces such as walls, floors and ceilings are objects too: "white wall", "wooden floor".
Answer with the label only."""

FEWSHOT = [
    ("chair", "A black office chair with a mesh backrest and a padded seat. It has adjustable armrests and a "
              "five-point base with casters. The chair is positioned near a desk, partially visible on the left.",
     "black office chair"),
    ("signboard", "A rectangular green sign mounted above a doorway, with the word 'EXIT' written in bold white "
                  "capital letters and a running figure icon on the left side.",
     'green sign reading "EXIT"'),
    ("bottle", "A transparent plastic bottle filled with water, featuring a ridged texture around the middle, a "
               "blue screw cap, and a white label with the text '500 ml' printed in blue.",
     'clear water bottle labeled "500 ml"'),
    ("street sign", "A blue rectangular street sign with a white border. The text on it is too small and blurred "
                    "to read.",
     "blue street sign"),
    ("floor", "The floor is a smooth, dark surface with a slightly reflective finish. It appears to be made of "
              "concrete. There are rectangular mats placed on the floor in a row.",
     "dark concrete floor"),
    ("mug", "A white ceramic mug with a curved handle on the right. The front shows a red and blue 'NASA' logo. "
            "The rim is smooth and the mug sits on a wooden table next to a laptop.",
     "white ceramic mug"),
    ("footwear", "A pair of grey running shoes with a woven mesh upper, white laces and thick rubber soles.",
     "grey running shoes"),
]


def messages(category: str, caption: str):
    m = [{"role": "system", "content": SYSTEM}]
    for c, cap, out in FEWSHOT:
        m.append({"role": "user", "content": f"Category: {c}\nDescription: {cap}"})
        m.append({"role": "assistant", "content": out})
    m.append({"role": "user", "content": f"Category: {category}\nDescription: {caption}"})
    return m


BANNED = re.compile(r"\b(possibly|appears?|likely|seems?|partially|visible|located|positioned|background|"
                    r"foreground|left|right|next to|near|image|photo|picture)\b", re.I)
QUOTED = re.compile(r'"([^"]+)"')
GENERIC_TEXT = {"logo", "text", "brand", "label", "sign", "writing", "letters", "words", "number", "name"}
MIN_WORDS, MAX_WORDS = 2, 4                                   # without the text part
TEXT_PART = re.compile(r'(\s+(reading|labell?ed|numbered|number|with|and))*\s*"[^"]*"', re.I)
MENTIONS_TEXT = re.compile(r"\b(text|writing|lettering|letters|logo|brand|reading|labell?ed)\b", re.I)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def clean(out: str) -> str:
    out = out.strip().splitlines()[0].strip() if out.strip() else ""
    out = out.strip(" .").removeprefix("Label:").strip()
    if len(TEXT_PART.sub("", out).split()) > MAX_WORDS:      # still too long: drop an added "with ..." detail
        out = re.sub(r'\s+with\s+[^"]*$', "", out)
    return out[0].lower() + out[1:] if out and not out[:2].isupper() else out


def check(out: str, category: str, caption: str) -> str | None:
    """Return None if `out` is a valid target, else the reason it is rejected."""
    words = TEXT_PART.sub("", out).split()
    if not MIN_WORDS <= len(words) <= MAX_WORDS:
        return "length"
    if out.endswith(".") or "\n" in out:
        return "format"
    if BANNED.search(QUOTED.sub("", out)):
        return "banned word"
    if MENTIONS_TEXT.search(TEXT_PART.sub("", out)):
        return "mentions text"
    src = norm(caption)
    for q in QUOTED.findall(out):              # quoted text must appear in the description, same spelling and case
        if norm(q) in GENERIC_TEXT:
            return "generic text"
        if q.strip() not in caption:
            return "unsupported text"
    content = [w for w in norm(QUOTED.sub("", out)).split() if len(w) > 2]
    if not any(w in src or w in norm(category) for w in content):
        return "not grounded"
    return None

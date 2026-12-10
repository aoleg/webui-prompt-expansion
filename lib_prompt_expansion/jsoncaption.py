"""The JSON answers of Ideogram's Magic Prompt: the brief of the first call, the caption of the second, and the
instruction caption of an edit's one call (instruction(): its `target_canvas` dropped, the five instruction keys
required and kept in order, each entry kept to its `type` and `desc`, as Ideogram's pipeline keeps them).

What Ideogram 4 reads is a structured caption: one minified JSON object with `high_level_description`, an optional
`style_description` and `compositional_deconstruction` (a `background` and a list of `elements`). An answer is taken
as Ideogram's own pipeline takes it: code fences stripped, the JSON parsed, the caption's `aspect_ratio` and every
element's `bbox` dropped (the image size is Forge's, and the DiT never reads a ratio in the caption), the keys of each
element and of the style put in their order, then written again minified with the lettering in its own script.
Beyond that only the first whole object is taken when the model wrote something around it. Nothing else is repaired:
an answer that is cut off or not valid JSON is a failure, and so is a caption that breaks the caption format's rules
(written here from the format, not copied).

The caption then goes through Forge's own prompt syntax before it is encoded. neutralise() keeps it whole there:
inside string values an upper-case AND (Forge splits a prompt into sub-prompts at it) becomes "&", a "|" (alternation
inside square brackets) becomes "/", square brackets become round ones, and anything shaped like <name:value> (an
extra network) goes. With Forge's comment remover running after this extension, "#" and "//" would cut the caption:
the colour palettes (#RRGGBB) are then left out and those characters removed from the strings.
"""

import json
import re
from typing import Any, Optional

ELEMENT_KEYS = ("type", "bbox", "text", "desc", "color_palette")  # the order of an element's keys; others follow
STYLE_ORDER = {"photo": ("aesthetics", "lighting", "photo", "medium", "color_palette"), "art_style": ("aesthetics", "lighting", "medium", "art_style", "color_palette")}
TOP_KEYS = ("high_level_description", "style_description", "compositional_deconstruction")
COMPOSITION_KEYS = ("background", "elements")
HEX = re.compile(r"^#[0-9A-F]{6}$")
STYLE_COLOURS, ELEMENT_COLOURS = 16, 5

_AND = re.compile(r"\bAND\b")
_EXTRA_NETWORK = re.compile(r"<\w+:[^>]+>")


def strip_fences(text: str) -> str:
    text = (text or "").strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def first_object(text: str) -> Optional[str]:
    """The first whole JSON object in `text` (fences and anything around it dropped), as text; None when there is no
    object whose braces close."""
    text = strip_fences(text)
    start = text.find("{")
    if start < 0:
        return None
    depth, inside, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if inside:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                inside = False
        elif char == '"':
            inside = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    # the first object never closes: every later brace is inside it, so a whole inner object (a style, an element)
    # is not taken for the answer
    return None


def parse_object(text: str) -> tuple[Optional[dict], str]:
    """(the object, "") or (None, why not)."""
    body = first_object(text)
    if body is None:
        return None, "no whole JSON object (cut off?)" if "{" in (text or "") else "no JSON object"
    try:
        data = json.loads(body)
    except ValueError as problem:
        return None, f"not valid JSON ({getattr(problem, 'msg', problem)})"
    if not isinstance(data, dict):
        return None, "not a JSON object"
    return data, ""


def brief(text: str) -> tuple[Optional[str], str]:
    """The `prompt` string of the first call's answer, or (None, why not)."""
    data, problem = parse_object(text)
    if data is None:
        return None, problem
    value = data.get("prompt")
    if not isinstance(value, str) or not value.strip():
        return None, "no prompt in the brief"
    return value, ""


def _ordered(item: dict, order: tuple) -> dict:
    return {key: item[key] for key in [*order, *item] if key in item}


def tidy(data: dict) -> dict:
    """As Ideogram's pipeline prepares a caption: no aspect ratio, no bounding boxes, element keys in their order;
    the style's keys in their order too."""
    data = dict(data)
    data.pop("aspect_ratio", None)
    style = data.get("style_description")
    if isinstance(style, dict):
        kinds = [kind for kind in STYLE_ORDER if kind in style]
        if len(kinds) == 1:
            data["style_description"] = _ordered(style, STYLE_ORDER[kinds[0]])
    composition = data.get("compositional_deconstruction")
    if isinstance(composition, dict):
        composition = _ordered(composition, COMPOSITION_KEYS)
        elements = composition.get("elements")
        if isinstance(elements, list):
            composition["elements"] = [_ordered({k: v for k, v in element.items() if k != "bbox"}, ELEMENT_KEYS) if isinstance(element, dict) else element for element in elements]
        data["compositional_deconstruction"] = composition
    return _ordered(data, TOP_KEYS)


def _palette(value: Any, path: str, most: int) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        return [f"{path} is not a list"]
    if len(value) > most:
        return [f"{path} has {len(value)} colours, at most {most}"]
    return [f"{path} has {colour!r}, not #RRGGBB" for colour in value if not (isinstance(colour, str) and HEX.match(colour))]


def problems(data: dict) -> list[str]:
    """What breaks the caption format in a tidied caption (empty: none)."""
    found = []
    unknown = [key for key in data if key not in TOP_KEYS]
    if unknown:
        found.append(f"unknown keys {unknown}")
    if not isinstance(data.get("high_level_description"), str) or not data["high_level_description"].strip():
        found.append("no high_level_description")
    style = data.get("style_description")
    if style is not None:
        if not isinstance(style, dict):
            found.append("style_description is not an object")
        else:
            kinds = [kind for kind in STYLE_ORDER if kind in style]
            if len(kinds) != 1:
                found.append("style_description needs exactly one of photo and art_style")
            else:
                extra = [key for key in style if key not in STYLE_ORDER[kinds[0]]]
                if extra:
                    found.append(f"style_description has {extra}")
                found += [f"style_description.{key} is not a string" for key in STYLE_ORDER[kinds[0]] if key != "color_palette" and key in style and not isinstance(style[key], str)]
                found += _palette(style.get("color_palette"), "style_description.color_palette", STYLE_COLOURS)
    composition = data.get("compositional_deconstruction")
    if not isinstance(composition, dict):
        found.append("no compositional_deconstruction")
        return found
    extra = [key for key in composition if key not in COMPOSITION_KEYS]
    if extra:
        found.append(f"compositional_deconstruction has {extra}")
    if not isinstance(composition.get("background"), str):
        found.append("no background")
    elements = composition.get("elements")
    if not isinstance(elements, list):
        found.append("no list of elements")
        return found
    for index, element in enumerate(elements):
        where = f"element {index + 1}"
        if not isinstance(element, dict):
            found.append(f"{where} is not an object")
            continue
        kind = element.get("type")
        if kind not in ("obj", "text"):
            found.append(f"{where} has the type {kind!r}")
            continue
        allowed = ("type", "text", "desc", "color_palette") if kind == "text" else ("type", "desc", "color_palette")
        extra = [key for key in element if key not in allowed]
        if extra:
            found.append(f"{where} has {extra}")
        if not isinstance(element.get("desc"), str):
            found.append(f"{where} has no desc")
        if kind == "text" and not isinstance(element.get("text"), str):
            found.append(f"{where} is a text element without its text")
        found += _palette(element.get("color_palette"), f"{where}'s color_palette", ELEMENT_COLOURS)
    return found


def caption(text: str) -> tuple[Optional[str], str]:
    """The caption Ideogram 4 gets from the second call's answer, minified, or (None, why not)."""
    data, problem = parse_object(text)
    if data is None:
        return None, problem
    data = tidy(data)
    found = problems(data)
    if found:
        return None, "; ".join(found[:3])
    return dumps(data), ""


INSTRUCTION_KEYS = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same", "style_change_instructions", "style_that_stay_the_same")
ENTRY_KEYS = ("type", "desc")


def instruction(text: str) -> tuple[Optional[str], str]:
    """The edit call's answer as Ideogram 4.6 gets it, minified, or (None, why not).

    The answer is {"target_canvas": "W:H", "instruction_caption": {...}}. As in Ideogram's pipeline the canvas is
    dropped (the output size is Forge's), the instruction caption keeps its five keys in their order and each list
    entry only its type and desc, and the result is {"instruction_caption": {...}}. What the pipeline's caption
    verifier rejects is a failure here: a missing key, an instruction that is not a string, a list entry without a
    string type and desc. An empty high-level instruction is a failure too."""
    data, problem = parse_object(text)
    if data is None:
        return None, problem
    found = data.get("instruction_caption")
    if not isinstance(found, dict):
        return None, "no instruction_caption"
    missing = [key for key in INSTRUCTION_KEYS if key not in found]
    if missing:
        return None, f"the instruction caption has no {', '.join(missing)}"
    if not isinstance(found["high_level_instruction"], str) or not found["high_level_instruction"].strip():
        return None, "no high_level_instruction"
    tidied: dict = {"high_level_instruction": found["high_level_instruction"]}
    for key in INSTRUCTION_KEYS[1:]:
        entries = found[key]
        if not isinstance(entries, list):
            return None, f"{key} is not a list"
        kept = []
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict) or not all(isinstance(entry.get(name), str) for name in ENTRY_KEYS):
                return None, f"{key} entry {index + 1} has no type and desc"
            kept.append({name: entry[name] for name in ENTRY_KEYS})
        tidied[key] = kept
    return dumps({"instruction_caption": tidied}), ""


def dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def is_caption(text: str) -> bool:
    """Whether a typed prompt already is a JSON object (left as typed: the LoRA would only rewrite it), alone or with
    text after it (a caption pasted back with the negative phrases Magic Prompt put after it, or NegPiP's own tail)."""
    body = (text or "").strip()
    if not body.startswith("{"):
        return False
    try:
        return isinstance(json.JSONDecoder().raw_decode(body)[0], dict)
    except ValueError:
        return False


def _safe(value: str, comments_follow: bool) -> str:
    value = _EXTRA_NETWORK.sub("", value)
    value = _AND.sub("&", value).replace("|", "/").replace("[", "(").replace("]", ")")
    if comments_follow:
        value = value.replace("#", "").replace("/*", "/ *").replace("//", "/")
    return value


def _walk(item: Any, comments_follow: bool) -> Any:
    if isinstance(item, str):
        return _safe(item, comments_follow)
    if isinstance(item, list):
        return [_walk(value, comments_follow) for value in item]
    if isinstance(item, dict):
        return {key: _walk(value, comments_follow) for key, value in item.items() if not (comments_follow and key == "color_palette")}
    return item


def neutralise(caption_text: str, comments_follow: bool = False) -> str:
    """The caption made safe from Forge's prompt syntax, which is applied after the expansion (see the module text).
    Only string values change; the structure stays."""
    return dumps(_walk(json.loads(caption_text), comments_follow))


def aspect_ratio(width: int, height: int) -> str:
    """The image's ratio as Ideogram's pipeline writes it: in lowest terms, held between 1:6 and 6:1."""
    from math import gcd

    width, height = max(1, int(width)), max(1, int(height))
    if width > 6 * height:
        return "6:1"
    if height > 6 * width:
        return "1:6"
    divisor = gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def user_turn(ratio: str, text: str) -> str:
    """The user turn of both text-to-image calls, as the system prompts describe it."""
    return f"Aspect ratio: {ratio}\nPrompt: {text}"

"""A prompt typed as a JSON object (an Ideogram caption pasted back from an infotext, a MOSS-Image layout) put back as
typed after the extensions that run before this one have read it as their own syntax.

sd-dynamic-prompts reads the object's braces as variant brackets: with no "|" inside, each pair is a variant of one
option, and the braces are dropped. Forge's comment remover cuts each line at the first "#" or "//", and a caption's
colour palettes are "#RRGGBB". Either way the prompt is no longer JSON when the image model's text encoder gets it.
Neither has anything to do inside a JSON object, so the object is put back as typed (with the job's styles, as Forge
applies them); text after the object (NegPiP's negative phrases, for example) gets the comment remover's treatment as
before. When Dynamic Prompts changed a prompt whose text after the object uses its own syntax ({...}, __wildcard__),
nothing is put back: what it made of that text is not known separately.

before_process() captures the prompts as typed (it runs for every extension before any extension's process()), and
restore() runs in this extension's process(), after Dynamic Prompts and the comment remover.
"""

import json
import re
from typing import Callable, Optional

DYNAMIC_SYNTAX = re.compile(r"[{}]|__[^_\s][^\s]*?__")


def split_object(text) -> Optional[tuple[str, str]]:
    """(the leading JSON object with what precedes it, the text after it), or None when the text does not begin with
    a JSON object."""
    if not isinstance(text, str):
        return None
    body = text.lstrip()
    if not body.startswith("{"):
        return None
    try:
        value, end = json.JSONDecoder().raw_decode(body)
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    cut = len(text) - len(body) + end
    return text[:cut], text[cut:]


def capture(p) -> dict:
    """The prompts as typed, before any extension's process()."""
    return {name: getattr(p, name, None) for name in ("prompt", "negative_prompt", "hr_prompt", "hr_negative_prompt")}


def _fix(expected: str, found: list, strip: Callable[[str], str]) -> tuple[Optional[list], str]:
    """(the prompts to use, or None to leave them; why not, when left)."""
    parts = split_object(expected)
    if parts is None or not found:
        return None, ""
    head, tail = parts
    restored = head + strip(tail)
    if all(prompt == restored for prompt in found):
        return None, ""
    only_comments = all(prompt == strip(expected) for prompt in found)
    if not only_comments and DYNAMIC_SYNTAX.search(tail):
        return None, "the text after the JSON object uses Dynamic Prompts syntax, so the prompt is left as Dynamic Prompts made it"
    return [restored] * len(found), ""


def restore(p, typed: dict, style: Callable[[str, list], str], negative_style: Callable[[str, list], str], strip: Callable[[str], str]) -> list[str]:
    """Put back the JSON prompts that extensions before this one changed. Returns console notes (empty: nothing done).

    style / negative_style: Forge's prompt_styles.apply_styles_to_prompt / apply_negative_styles_to_prompt.
    strip: Forge's comment remover for one text (a no-op when comments are off)."""
    notes = []
    styles = list(getattr(p, "styles", None) or [])
    fixed = {}
    for kind, typed_name, all_name, main_name, styler in (
        ("prompt", "prompt", "all_prompts", "main_prompt", style),
        ("negative prompt", "negative_prompt", "all_negative_prompts", "main_negative_prompt", negative_style),
    ):
        text = typed.get(typed_name)
        if not isinstance(text, str) or split_object(text) is None:
            continue
        found = list(getattr(p, all_name, None) or [])
        prompts, reason = _fix(styler(text, styles), found, strip)
        if reason:
            notes.append(f"the {kind} begins with a JSON object, but {reason}")
            continue
        if prompts is None:
            continue
        setattr(p, all_name, prompts)
        setattr(p, main_name, prompts[0])
        fixed[typed_name] = prompts[0]
        notes.append(f"the {kind} is a JSON object: put back as typed (an extension before this one had read it as its own syntax)")
        params = getattr(p, "extra_generation_params", None)
        template = "Template" if typed_name == "prompt" else "Negative Template"
        if isinstance(params, dict) and params.get(template) in (text, styler(text, styles)):
            del params[template]  # Dynamic Prompts' record of the template, now the prompt itself

    if getattr(p, "enable_hr", False):
        for typed_name, hr_name, all_hr_name in (("prompt", "hr_prompt", "all_hr_prompts"), ("negative_prompt", "hr_negative_prompt", "all_hr_negative_prompts")):
            found = list(getattr(p, all_hr_name, None) or [])
            own = typed.get(hr_name)
            if own in ("", None, typed.get(typed_name)):
                if typed_name in fixed and found:  # the hires pass uses the prompt itself
                    setattr(p, all_hr_name, [fixed[typed_name]] * len(found))
                    setattr(p, hr_name, typed.get(typed_name))
                continue
            prompts, _reason = _fix(own, found, strip)  # a hires prompt of its own (Forge applies no styles to it)
            if prompts is not None:
                setattr(p, all_hr_name, prompts)
                setattr(p, hr_name, own)
    return notes

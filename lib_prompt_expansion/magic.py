"""Magic Prompt: Ideogram 4's own text encoder, with Ideogram 4.6's magic-prompt LoRA on it, writes the JSON caption the
image model reads. Two calls per prompt, as in Ideogram's pipeline:

1. the brief: the request and the image's aspect ratio in, a short JSON object out whose `prompt` is a structured
   description of the picture;
2. the caption: that description and the ratio in, the full caption out (jsoncaption.py takes it apart and checks it).

Both calls use the system prompts and the sampling that came with the LoRA. Min p sampling and Variety, when chosen,
apply to the first call only: the brief is where the picture's choices are made, and the caption, told to translate
the brief and not to elaborate, carries them through with its trained sampling. A request whose brief or caption fails
(not JSON, cut off at the token limit, against the caption format) is tried once more with another seed; if that
fails too the prompt is used as typed, never the brief in its place.

Only with an Ideogram 4 checkpoint. On Ideogram 4.6 dev, the checkpoint with reference inputs, an img2img picture or
ImageStitch's pictures make the job an edit (while the Ideogram extension's "Enable Reference" is on), and the prompt
says what to do to them. An edit is one call, as in Ideogram's pipeline: the writer sees the reference pictures (the
img2img picture first, as Forge hands it to the image model, then ImageStitch's) with the `image_to_image` system
prompt, and answers with a target canvas and an instruction caption; the image model gets {"instruction_caption": ...}
(jsoncaption.instruction). vision.py prepares and encodes the pictures. The call follows the rules of the first call
of text to image (Min p and Variety apply), is tried once more with another seed when it fails, and otherwise the
prompt is used as typed.

Weights: a caption has no place for them, so a phrase weighted above zero goes into the request as plain words. A
phrase of weight zero or less (NegPiP's "less of this") is never shown to the writer. With the NegPiP extension on for
the job it is put back after the caption as typed, where NegPiP reads weights (it takes a leading JSON object as data
and the text after it as prompt); the encoder is causal, so the caption's own encoding is unchanged. With NegPiP off it
is left out: Ideogram 4's text engine would read the weight syntax as words to draw.
"""

import json
import os
import re
from dataclasses import replace
from typing import Optional

from . import fetch, jsoncaption, magicfetch, magiclora, vision
from . import weights as prompt_weights
from .adapters import find_adapter, release_file_adapter
from .generator import UnsupportedEncoder
from .headfile import find_head_file, library_files, loaded_files
from .sampling import describe
from .writer import WriteOptions

MODE = "Magic Prompt"
MAX_NEW_TOKENS = 4096  # per call, as Ideogram's pipeline: long captions run past 2,000 tokens
RETRY_SEED = 1_000_000  # added to the seed of a request's second try
VRAM_MARGIN = 1.5e9  # bytes left free beside the passes' caches (the head's logits, the recorded step)

_COMMENTS = (re.compile(r"/\*.*?\*/", re.DOTALL), re.compile(r"[^\S\n]*(#|//).*"))  # as Forge's comment remover
load_lora = magiclora.load  # replaced in the tests


def strip_comments(text: str) -> str:
    for pattern in _COMMENTS:
        text = pattern.sub("", text)
    return text.strip()


def _referencing() -> bool:
    """The Ideogram extension's "[Ideogram 4] Enable Reference": off, the image model reads no reference at all."""
    try:
        from modules.shared import opts

        return bool(getattr(opts, "ideogram4_do_reference", True))
    except Exception:  # noqa: BLE001 - outside Forge: the extension's default
        return True


STITCH_TITLE = "ImageStitch Integrated"
NEGPIP_TITLE = "NegPiP"  # the beginning of the NegPiP extension's panel title ("NegPiP (DiT)")
NEGATIVES_KEPT = "negative phrases kept out of the writing and put back after the caption, for NegPiP"
NEGATIVES_DROPPED = "negative phrases left out: NegPiP is off, and Ideogram 4 would read them as words to draw"


def _carries_weights(text: str) -> bool:
    """Whether a prompt has weights where NegPiP reads them: after a leading JSON object, or anywhere without one."""
    body = (text or "").strip()
    if body.startswith("{"):
        try:
            body = body[json.JSONDecoder().raw_decode(body)[1] :]
        except ValueError:
            pass
    return any(weight != 1.0 for _text, weight in prompt_weights.parse(body))


def negpip_on(p) -> bool:
    """Whether the NegPiP extension is enabled for this job (its first argument), read from its own arguments. A
    negative weight after the caption acts only through it: Ideogram 4's own text engine reads weights as text."""
    runner = getattr(p, "scripts", None)
    for script in list(getattr(runner, "alwayson_scripts", None) or []):
        try:
            if type(script).__name__ != "NegPiP" and not str(script.title()).startswith(NEGPIP_TITLE):
                continue
            arguments = list(getattr(p, "script_args", None) or [])[script.args_from : script.args_to]
        except Exception:  # noqa: BLE001 - a script that cannot say what it is is not NegPiP
            continue
        return bool(arguments) and arguments[0] is True
    return False


def stitched(p) -> list:
    """ImageStitch's pictures for this job (PIL, in its order) when it is on, read from its own arguments, so the
    answer does not depend on whether it has run yet; [] when it is off or not there. A job made by Expand now
    carries the pictures of the page's ImageStitch itself (expandnow.job)."""
    given = getattr(p, "prompt_expansion_stitched", None)
    if given is not None:
        return list(given)
    runner = getattr(p, "scripts", None)
    for script in list(getattr(runner, "alwayson_scripts", None) or []):
        try:
            if type(script).__name__ != "ImageStitch" and script.title() != STITCH_TITLE:
                continue
            arguments = list(getattr(p, "script_args", None) or [])[script.args_from : script.args_to]
        except Exception:  # noqa: BLE001 - a script that cannot say what it is is not ImageStitch
            continue
        if len(arguments) < 2 or not arguments[0] or not arguments[1]:
            return []
        return [picture for picture in script.extract_images(arguments[1]) if picture is not None]
    return []


def edit_request(p) -> Optional[str]:
    """Why this job is an edit request (the prompt says what to do to a picture), or None for text to image."""
    model = getattr(p, "sd_model", None)
    if not getattr(model, "ideogram4_references", False):
        return None  # a checkpoint without reference inputs redraws an img2img picture from its description
    if not _referencing():
        return None  # the image model reads no reference: an img2img picture is plain image to image
    if getattr(model, "ref_latents", None) or stitched(p):
        return "ImageStitch's pictures make this an edit"
    if getattr(p, "init_images", None):
        return "the img2img picture makes this an edit"
    return None


def edit_pictures(p) -> list:
    """The reference pictures of an edit job, as the Ideogram extension hands them to the image model: the img2img
    picture first, as Forge prepares it (flattened onto the img2img background colour, resized to the output by the
    job's resize mode), then ImageStitch's, flattened as ImageStitch does. PIL, RGB."""
    from modules import images
    from modules.shared import opts
    from PIL import Image

    background = getattr(opts, "img2img_background_color", "#ffffff")
    pictures = []
    first = (getattr(p, "init_images", None) or [None])[0]
    if first is not None:
        picture = images.flatten(first, background)
        mode = int(getattr(p, "resize_mode", 0) or 0)
        width, height = int(p.width), int(p.height)
        if mode != 3:
            picture = images.resize_image(mode, picture, width, height)
        elif picture.size != (width, height):  # "latent upscale": Forge resizes the latent, the picture is that size then
            picture = picture.resize((width, height), resample=Image.LANCZOS)
        pictures.append(picture.convert("RGB"))
    pictures += [images.flatten(picture, background).convert("RGB") for picture in stitched(p)]
    return pictures


NOT_IDEOGRAM = "Magic Prompt writes Ideogram 4's captions; the loaded checkpoint is not Ideogram 4"
NO_HEAD = "Qwen3-VL 8B needs its output head, and its file has none; put the lm_head.safetensors of Ideogram's LoRA folder beside the LoRA or into a text encoder folder"


def find(sd_model, lora_path: str, loaded=None, library=None):
    """The checkpoint's own text encoder, with the model's own head found beside the LoRA when its file has none.
    Changes nothing (the panel asks it too). Raises UnsupportedEncoder with the reason."""
    loaded = list(loaded_files() if loaded is None else loaded)
    library = list(library_files() if library is None else library) + magiclora.beside_heads(lora_path) + fetch.existing(magicfetch.HEAD, loaded)
    adapter = find_adapter(sd_model, head_files=loaded, library=library)
    if adapter.label != "Qwen3-VL 8B":
        raise UnsupportedEncoder(f"Magic Prompt needs Ideogram 4's Qwen3-VL 8B text encoder; this checkpoint's is {adapter.label}")
    if getattr(adapter, "head_file", None) is None and getattr(adapter, "tied", True) is False and loaded:
        # Forge builds a head of zeros for an encoder file saved without one; with no file of the model's own head
        # found, the encoder could only write nonsense
        config = getattr(getattr(adapter.transformer, "model", None), "config", None)
        size = (getattr(config, "vocab_size", 151936), getattr(config, "hidden_size", 4096))
        if find_head_file(loaded, *size) is None:
            raise UnsupportedEncoder(NO_HEAD)
    return adapter


def missing_head(sd_model, lora_path: str) -> bool:
    """Whether Magic Prompt stands down only because the encoder file has no output head and none is on disk."""
    try:
        find(sd_model, lora_path)
    except UnsupportedEncoder as reason:
        return str(reason) == NO_HEAD
    return False


def adapter_for(p, lora_path: str):
    """find() for a job: a writer file of its own is let go first (Magic Prompt never writes with one)."""
    release_file_adapter()
    return find(getattr(p, "sd_model", None), lora_path)


# the panel hides these while Magic Prompt is the writer, whatever the line says before it
HIDDEN = (
    " Magic Prompt brings its own instructions and length, so the preset, the expansion prompt, Start with my prompt, Length, Top p, "
    "Max new tokens and Thinking are hidden (Temperature too, unless Min p is chosen); they come back with another writer."
)


def status(sd_model, found, loaded=None, library=None) -> tuple[bool, str]:
    """For the panel: whether Magic Prompt can run with this LoRA (a magiclora.MagicFile) and the loaded checkpoint,
    and one line saying so, which ends by saying what the panel hides. Loads nothing."""
    if found.problem:
        return False, f"Not offered: {found.refusal()}." + HIDDEN
    if sd_model is None or type(sd_model).__name__ == "FakeInitialModel":
        return False, "No checkpoint is loaded yet. Magic Prompt runs with an Ideogram 4 checkpoint; that is checked when you generate." + HIDDEN
    if not getattr(sd_model, "is_ideogram4", False):
        return False, f"Not available: {NOT_IDEOGRAM}." + HIDDEN
    try:
        adapter = find(sd_model, found.path, loaded, library)
    except UnsupportedEncoder as reason:
        return False, f"Not available for this checkpoint: {reason}." + HIDDEN
    head = getattr(adapter, "head_file", None)
    head = f" Output head from {os.path.basename(head)}." if head and os.path.dirname(os.path.abspath(head)) == os.path.dirname(os.path.abspath(found.path)) else ""
    sampling = "" if found.sampling_from else f" (no {magiclora.GENERATION_CONFIG} found: the trained values)"
    prompts = " The file brings no system prompts, so Ideogram's, which come with the extension, are used." if found.prompts_from == magiclora.BUNDLED else ""
    return True, (
        f"Writer: {adapter.label}, this checkpoint's text encoder, with {magiclora.LABEL} ({found.name}).{head} "
        "It writes the JSON caption Ideogram 4 reads, in two steps, for text to image; for an edit on Ideogram 4.6 dev (an img2img or ImageStitch picture with Enable Reference on) it writes the edit instruction in one step that sees the pictures. "
        f"The LoRA's own sampling is used{sampling}; with Min p chosen under Advanced, the first step (or the edit's one) uses Min p and the Temperature beside it. Variety applies to that step too.{prompts}"
    ) + HIDDEN


HINT = (
    " Ideogram 4 has a Magic Prompt of its own, Ideogram 4.6's magic-prompt LoRA: put Ideogram's magic_prompt_lora folder (or the converted single file) into a LoRA folder, "
    "for example models/Lora/qwen3vl_8b/, and press refresh; it then appears in the Writer list."
)
HINT_DOWNLOAD = (
    " Ideogram 4 has a Magic Prompt of its own, Ideogram 4.6's magic-prompt LoRA: press refresh, and the Writer list offers it, downloaded on first use."
)


def hint() -> str:
    """The word in the status line when an Ideogram checkpoint is loaded and no magic-prompt LoRA is on disk."""
    return HINT_DOWNLOAD if magicfetch.record() is not None and fetch.allowed() else HINT


_TAG = re.compile(r"<lora:([^:>]+)", re.IGNORECASE)


def tagged(prompts, found_files) -> list[str]:
    """The names of the Magic Prompt LoRAs that a prompt of the job uses as a <lora:...> tag, which is not what they
    are for. Forge names a LoRA by its file name without the extension."""
    stems = {os.path.splitext(found.name)[0].lower(): os.path.splitext(found.name)[0] for found in found_files}
    used = []
    for prompt in prompts:
        for name in _TAG.findall(prompt or ""):
            stem = stems.get(name.strip().lower())
            if stem and stem not in used:
                used.append(stem)
    return used


def rows_for(adapter, longest: int, wanted: int) -> int:
    """How many rows one pass may hold: as many as asked for, as long as their caches fit in the free memory."""
    try:
        import torch

        device = next(adapter.transformer.parameters()).device
        if device.type != "cuda":
            return wanted
        free, _total = torch.cuda.mem_get_info(device)
        config = adapter.transformer.model.config
        per_token = config.num_hidden_layers * 2 * config.num_key_value_heads * config.head_dim * 2  # k and v, bf16
        per_row = (longest + MAX_NEW_TOKENS) * per_token
        return max(1, min(wanted, int((free - VRAM_MARGIN) // per_row)))
    except Exception:  # noqa: BLE001 - a guess at the room must not cost the job
        return wanted


def expand(p, settings, state, adapter, comments_follow, writer_factory, report, weights, cache, remember) -> None:
    """Rewrite p.all_prompts as Ideogram 4 captions (see the module text). Called by substitute.expand, which catches."""
    from .substitute import PerImage, join_tags, split_tags

    originals = list(p.all_prompts or [])
    if not originals:
        report.notes.append("no prompts")
        return
    if not getattr(getattr(p, "sd_model", None), "is_ideogram4", False):
        report.notes.append("Magic Prompt runs only with an Ideogram 4 checkpoint; the prompts are used as typed")
        return
    edit = edit_request(p)
    prepared = None
    if edit:
        try:
            prepared = vision.prepare(pictures_of(p))
        except Exception as problem:  # noqa: BLE001 - a picture that cannot be read keeps the prompts as typed
            report.notes.append(f"{edit}, and its pictures could not be prepared for the writer ({problem}); the prompts are used as typed")
            return
        if not prepared:
            report.notes.append(f"{edit}, and its pictures could not be read; the prompts are used as typed")
            return
    try:
        lora = load_lora(settings.magic_lora)
    except magiclora.MagicLoraError as problem:
        report.notes.append(f"Magic Prompt is not available: {problem}")
        return
    if prepared:
        report.notes.append(f"an edit: one call that sees {len(prepared)} reference picture{'s' if len(prepared) > 1 else ''}")
        if not lora.vision:
            report.notes.append(f"{lora.name} has no vision part: the pictures are seen without it")
    if adapter is None:
        adapter = adapter_for(p, settings.magic_lora)
    report.writer = f"{adapter.label} with {magiclora.LABEL}"

    sampled = bool(settings.sampling.do_sample)
    sampling = lora.sampling_options(do_sample=sampled)
    brief_sampling = brief_options(sampling, settings.sampling)
    options = WriteOptions(max_new_tokens=MAX_NEW_TOKENS, sampling=sampling)
    brief_write = WriteOptions(max_new_tokens=MAX_NEW_TOKENS, sampling=brief_sampling)
    strength = max(0.0, float(getattr(settings, "variety", 0.0) or 0.0))
    import secrets

    from . import substitute

    start_seed = int(settings.seed) if settings.seed is not None and int(settings.seed) >= 0 else secrets.randbelow(2**32)
    substitute.last_start_seed = start_seed
    if sampled:
        report.start_seed = start_seed
    ratio = jsoncaption.aspect_ratio(getattr(p, "width", 1024) or 1024, getattr(p, "height", 1024) or 1024)
    brief_system, caption_system = lora.system("text_to_image_brief"), lora.system("text_to_image_caption")
    edit_system = lora.system("image_to_image") if prepared else None
    stamp = magiclora._stamp(lora.path) if lora.path else None

    requests: list[Optional[str]] = []
    tags_of: list[list] = []
    negatives_of: list[str] = []  # per prompt: its phrases of weight zero or less, in weight syntax, for after the caption
    weighted = withheld = False
    negpip = negpip_on(p)
    for original in originals:
        text, tags = split_tags(original)
        if comments_follow:
            text = strip_comments(text)
        negatives = ""
        if weights:
            stripped = prompt_weights.strip(text)
            weighted = weighted or bool(stripped.phrases)
            withheld = withheld or bool(stripped.withheld)
            if negpip:
                negatives = " ".join(prompt_weights.wrap(phrase.text, phrase.weight, escape=stripped.explicit) for phrase in stripped.withheld)
            text = stripped.plain
        tags_of.append(tags)
        negatives_of.append(negatives)
        requests.append(text if text and not jsoncaption.is_caption(text) else None)
    if weighted:
        report.notes.append("weights above zero are not put back into a caption")
    if withheld:
        report.notes.append(NEGATIVES_KEPT if negpip else NEGATIVES_DROPPED)
    if any(jsoncaption.is_caption(split_tags(original)[0]) for original in originals):
        report.notes.append("a prompt that already is a JSON caption is used as typed")

    seeds = [start_seed + index for index in range(len(originals))]
    steer = substitute.steering(requests, seeds, sampled, strength, settings.rows_per_pass)
    if prepared:
        keys: list[Optional[tuple]] = [
            (MODE, "edit", stamp, id(adapter.transformer), edit_system, vision.digest(prepared), request, brief_sampling.key(), seed if sampled else None, MAX_NEW_TOKENS, comments_follow, steered) if request else None
            for request, seed, steered in zip(requests, seeds, steer)
        ]
    else:
        keys = [
            (MODE, stamp, id(adapter.transformer), brief_system, caption_system, ratio, request, brief_sampling.key(), sampling.key(), seed if sampled else None, MAX_NEW_TOKENS, comments_follow, steered) if request else None
            for request, seed, steered in zip(requests, seeds, steer)
        ]
    answers: dict[tuple, Optional[str]] = {}
    todo: list[int] = []
    for index, key in enumerate(keys):
        if key is None or key in answers:
            continue
        if key in cache:
            answers[key] = cache[key]
            cache.move_to_end(key)
            report.reused += 1
        else:
            answers[key] = None
            todo.append(index)
    report.reused += sum(1 for key in keys if key is not None) - len(answers)
    if strength > 0.0 and todo:
        report.reused -= substitute.whole_groups(todo, keys, requests, answers)

    if todo:
        edit_call = (edit_system, prepared) if prepared else None
        _write(settings, state, adapter, lora, writer_factory, report, (brief_write, options, strength), ratio, brief_system, caption_system, requests, seeds, keys, todo, answers, remember, comments_follow, edit_call)

    expanded, used_seeds, sources = [], [], []
    carried = False
    for original, key, seed, tags, negatives in zip(originals, keys, seeds, tags_of, negatives_of):
        answer = answers.get(key) if key is not None else None
        if answer:
            carried = carried or bool(negatives)
            expanded.append(join_tags(f"{answer} {negatives}" if negatives else answer, tags))
            used_seeds.append(seed if sampled else None)
            sources.append(original)
            report.expanded += 1
        else:
            expanded.append(original)
            used_seeds.append(None)
            sources.append(None)
            report.kept += 1
    if not report.expanded:
        return

    p.all_prompts = expanded
    p.main_prompt = expanded[0]
    # a caption carries no weights of its own; the negative phrases after it do (NegPiP encodes those prompts itself)
    # (and so may a prompt that was kept as typed, a pasted caption with its negative phrases among them)
    report.weighted = carried or (weights and any(source is None and _carries_weights(split_tags(original)[0]) for original, source in zip(originals, sources)))
    hires = getattr(p, "all_hr_prompts", None)
    if hires and len(hires) == len(originals):
        p.all_hr_prompts = [new if old == original else old for old, original, new in zip(hires, originals, expanded)]
    extra = p.extra_generation_params
    extra["Prompt expansion"] = PerImage(expanded, [MODE if source is not None else None for source in sources])
    wrote = f"{adapter.label} with {magiclora.LABEL} ({lora.name})"
    extra["Expansion writer"] = PerImage(expanded, [wrote if source is not None else None for source in sources])
    if sampled:
        extra["Expansion seed"] = PerImage(expanded, used_seeds)
    if prepared:
        extra["Expansion pictures"] = len(prepared)
    substitute.note_settings(extra, expanded, sources, strength, describe(brief_sampling))
    extra["Expansion source"] = PerImage(expanded, sources)


def brief_options(trained, chosen):
    """The first call's sampling: the LoRA's own, or with Min p chosen in the panel, temperature and min p from there
    with top k and top p off."""
    if chosen.min_p <= 0.0:
        return trained
    return replace(trained, temperature=float(chosen.temperature), top_k=0, top_p=1.0, min_p=float(chosen.min_p))


def pictures_of(p) -> list:
    """edit_pictures(p); replaced in the tests."""
    return edit_pictures(p)


def _write(settings, state, adapter, lora, writer_factory, report, stages, ratio, brief_system, caption_system, requests, seeds, keys, todo, answers, remember, comments_follow, edit_call=None):
    import time

    def should_stop() -> bool:
        return bool(state is not None and (getattr(state, "interrupted", False) or getattr(state, "skipped", False) or getattr(state, "stopping_generation", False)))

    from .variety import Siblings

    brief_write, options, strength = stages
    siblings = Siblings(strength) if strength > 0.0 else None  # the briefs of a request, first and second tries alike
    speed = {name: False for name in ("replay", "int8_kernel") if not getattr(settings, name, True)}
    interrupted = False
    tokens = 0
    problems: dict[int, str] = {}  # row -> why its last try failed

    def run(session, stage, system, users, row_seeds, options, steer, pictures=None):
        """One call for these rows (in passes), returning the results; counts tokens."""
        nonlocal interrupted, tokens

        def progress(number, passes, count):
            if state is not None:
                state.textinfo = f"Magic Prompt: {stage}, pass {number} of {passes}, {count} tokens"

        if pictures:
            longest = max(len(vision.layout(adapter, system, user, pictures)[0]) for user in users)
            steer = dict(steer, pictures=pictures)
        else:
            longest = max(len(adapter.encode(adapter.prompt(system, user))) for user in users)
        rows = rows_for(adapter, longest, max(1, int(settings.rows_per_pass)))
        results = session.write_many(system, users, options, row_seeds, rows_per_pass=rows, should_stop=should_stop, on_progress=progress, stop_on_loop=False, **speed, **steer)
        tokens += sum(int(getattr(result, "tokens", 0) or 0) for result in results)
        if any(result.finish == "interrupted" for result in results):
            interrupted = True
        return results

    def attempt(session, rows: list[int], extra_seed: int) -> dict[int, Optional[str]]:
        """Both calls for these rows; the caption of each row that came through, else None."""
        out = {row: None for row in rows}
        steer = {"variety": siblings, "groups": [requests[row] for row in rows]} if siblings is not None else {}
        briefs = run(session, "briefs" if not extra_seed else "briefs, second try", brief_system, [jsoncaption.user_turn(ratio, requests[row]) for row in rows], [seeds[row] + extra_seed for row in rows], brief_write, steer)
        if interrupted:
            return out
        described = {}
        for row, result in zip(rows, briefs):
            text, problem = jsoncaption.brief(result.text) if result.finish == "stop" else (None, f"the brief {'was cut off' if result.finish == 'length' else 'ended: ' + result.finish}")
            if text is None:
                problems[row] = problem
            else:
                described[row] = text
        if not described:
            return out
        order = list(described)
        captions = run(session, "captions" if not extra_seed else "captions, second try", caption_system, [jsoncaption.user_turn(ratio, described[row]) for row in order], [seeds[row] + extra_seed for row in order], options, {})
        if interrupted:
            return out
        for row, result in zip(order, captions):
            text, problem = jsoncaption.caption(result.text) if result.finish == "stop" else (None, "the caption was cut off at the token limit" if result.finish == "length" else f"the caption ended: {result.finish}")
            if text is None:
                problems[row] = problem
            else:
                problems.pop(row, None)
                out[row] = jsoncaption.neutralise(text, comments_follow)
        return out

    def attempt_edit(session, rows: list[int], extra_seed: int) -> dict[int, Optional[str]]:
        """The edit call for these rows; the instruction caption of each row that came through, else None."""
        system, pictures = edit_call
        out = {row: None for row in rows}
        steer = {"variety": siblings, "groups": [requests[row] for row in rows]} if siblings is not None else {}
        results = run(session, "edit" if not extra_seed else "edit, second try", system, [vision.user_text(requests[row], pictures) for row in rows], [seeds[row] + extra_seed for row in rows], brief_write, steer, pictures)
        if interrupted:
            return out
        for row, result in zip(rows, results):
            text, problem = jsoncaption.instruction(result.text) if result.finish == "stop" else (None, "the answer was cut off at the token limit" if result.finish == "length" else f"the answer ended: {result.finish}")
            if text is None:
                problems[row] = problem
            else:
                problems.pop(row, None)
                out[row] = jsoncaption.neutralise(text, comments_follow)
        return out

    started = time.perf_counter()
    once = attempt_edit if edit_call else attempt
    try:
        with writer_factory(adapter, lora=lora, pictures=edit_call) as session:
            done = once(session, todo, 0)
            again = [row for row in todo if done[row] is None]
            if again and not interrupted:
                done.update(once(session, again, RETRY_SEED))
    except (vision.PictureError, magiclora.MagicLoraError) as problem:
        if not edit_call:
            raise
        report.notes.append(f"the writer could not see the pictures ({problem}); the prompts are used as typed")
        return
    report.writing = time.perf_counter() - started
    report.tokens = tokens
    if state is not None:
        state.textinfo = None
    if comments_follow and any(done.values()):
        report.notes.append("Forge's comment remover runs after this extension, so the captions' colours (#RRGGBB) were left out; Settings > Callbacks can put it first")
    failed: dict[str, int] = {}
    for row in todo:
        if done[row] is None and row in problems:
            failed[problems[row]] = failed.get(problems[row], 0) + 1
    if failed:
        report.notes.append("kept as typed after two tries: " + ", ".join(f"{problem} ({count})" if count > 1 else problem for problem, count in failed.items()))
    for row in todo:
        answers[keys[row]] = done[row]
        if done[row] is not None or not interrupted:  # a request the interrupt cut short is written again next time
            remember(keys[row], done[row])

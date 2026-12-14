"""Prompt Expansion: the image model's own text encoder, or a writer model of its own, rewrites every prompt of a job
before it is encoded."""

import os
import sys

import gradio as gr
from lib_prompt_expansion import encode_once, expandnow
from lib_prompt_expansion import fetch as head_fetch
from lib_prompt_expansion import magic as magic_prompt
from lib_prompt_expansion import magicfetch
from lib_prompt_expansion import presets as preset_files
from lib_prompt_expansion import substitute, typedjson
from lib_prompt_expansion.adapters import status
from lib_prompt_expansion.sampling import SamplingOptions

from modules import scripts, shared
from modules.ui import random_symbol, refresh_symbol, reuse_symbol
from modules.ui_components import InputAccordion, ToolButton

TITLE = "Prompt Expansion"

# Settings > Prompt Expansion. Both are speed-ups that stand down by themselves; the switches are for the day
# one of them misbehaves on somebody's machine.
SPEED_OPTIONS = {
    "prompt_expansion_replay": ("Write from a recorded decoding step", "much faster on a CUDA GPU, with the same numbers; stands down by itself where it cannot be used"),
    "prompt_expansion_int8_kernel": ("Write through the int8 kernel when the text encoder is an int8 ConvRot file", "faster again; the wording comes out slightly different, the conditioning is not affected"),
}


# The preset chosen last time, kept in Forge's settings (a section without a page, so it is not shown). The panel
# opens with that preset and its text; the expansion prompt itself is never saved, so an edited or stale text
# cannot hide the preset that is selected.
LAST_PRESET = "prompt_expansion_last_preset"


# The writer: the checkpoint's own text encoder, or a file of Forge's text encoder folders that can write, loaded as
# a model of its own (recognised by its tensors). The choice is kept like the preset, by the name it has in the list.
LAST_WRITER = "prompt_expansion_last_writer"
OWN_ENCODER = "This checkpoint's text encoder"
MAGIC_CHOICE = "Magic Prompt (Ideogram 4.6): "  # magiclora.MAGIC_CHOICE: an entry of Ideogram 4.6's magic-prompt LoRA
OLD_MAGIC_CHOICE = "Magic Prompt (Ideogram 4): "  # magiclora.OLD_CHOICE: the same before version 1.0.0

# Advanced > Cut-off: which candidates the writer samples from. Top p: the 20 likeliest words, cut where they reach
# Top p (the trained way). Min p: every word at least Min p times as likely as the likeliest, at temperature 1.
TOP_P, MIN_P = "Top p", "Min p"
TEMPERATURE = {TOP_P: 0.6, MIN_P: 1.0}  # what choosing a cut-off sets the temperature to


# Settings > Prompt Expansion: what becomes of a writer model of its own when a job's prompts are written. Left
# alone it stays on the GPU, and Forge moves something out when it needs the memory, not necessarily the writer.
AFTER_WRITING = "prompt_expansion_after_writing"
AFTER_WRITING_CHOICES = {"Stays on the GPU until Forge needs the memory": "keep", "Is moved to RAM at once": "ram", "Is released at once (the next job reads its file again)": "release"}


def register_settings():
    section = ("prompt_expansion", TITLE)
    options = {name: shared.OptionInfo(True, label).info(info) for name, (label, info) in SPEED_OPTIONS.items()}
    options[head_fetch.SETTING] = shared.OptionInfo(True, head_fetch.SETTING_LABEL).info(
        "each once, from Hugging Face: Ideogram 4.6's magic-prompt LoRA, and the output head of a text encoder file saved without one; off: nothing is downloaded, and the README says which files to get by hand"
    )
    options[AFTER_WRITING] = shared.OptionInfo(next(iter(AFTER_WRITING_CHOICES)), "When the prompts are written, a writer model of its own", gr.Radio, {"choices": tuple(AFTER_WRITING_CHOICES)}).info(
        "moving it out at once leaves the whole GPU to the image model; the checkpoint's own text encoder is never moved, it is needed right after"
    )
    shared.options_templates.update(shared.options_section(section, options))
    hidden = {LAST_PRESET: shared.OptionInfo("", "Last chosen Prompt Expansion preset"), LAST_WRITER: shared.OptionInfo("", "Last chosen Prompt Expansion writer")}
    shared.options_templates.update(shared.options_section((None, TITLE), hidden))


def remembered_preset(names: list):
    """The preset to open with: the one chosen last time if it is still offered, else the first. Read at every page load."""
    presets = [preset for preset in preset_files.load() if preset.name in names]
    if not presets:
        return None
    return preset_files.find(presets, getattr(shared.opts, LAST_PRESET, "")) or presets[0]


def remember(option, name):
    """Keep a choice for the next start. Quietly does nothing with frozen settings."""
    if not name or getattr(shared.opts, option, "") == name:
        return
    try:
        if shared.opts.set(option, name):
            shared.opts.save(shared.config_filename)
    except Exception:  # noqa: BLE001 - --freeze-settings and the like; remembering is a convenience
        pass


def remember_preset(name):
    remember(LAST_PRESET, name)


def remember_headers():
    """What the text encoder files' headers say is kept in Forge's own disk cache, so a folder is read once and not
    at every start. Without the cache the files are read once per session."""
    try:
        from modules import cache

        store = cache.cache("prompt_expansion_writers")
        from lib_prompt_expansion import writers

        writers.use_store(store)
    except Exception:  # noqa: BLE001 - remembering is a convenience
        pass


if getattr(shared, "options_templates", None) is not None:
    register_settings()
    remember_headers()


def writer_files() -> tuple[dict, list]:
    """({name in the list: file} of the models in Forge's text encoder folders that can write, the files of a
    supported model there that cannot). Reads file headers only, each file once."""
    try:
        from lib_prompt_expansion.adapters import writer_files as scan

        usable, refused = scan()
        return {found.choice: found.path for found in usable}, refused
    except Exception:  # noqa: BLE001 - a list is not worth an error in the panel
        return {}, []


def magic_files() -> tuple[dict, list]:
    """({name in the list: MagicFile} of Ideogram 4.6's magic-prompt LoRAs in Forge's LoRA folders, the ones that cannot
    be used). Reads file headers only, each file once."""
    try:
        from lib_prompt_expansion import magiclora

        return magiclora.offered()
    except Exception:  # noqa: BLE001 - a list is not worth an error in the panel
        return {}, []


def download_entry(magic: dict) -> list:
    """The entry that downloads Ideogram 4.6's magic-prompt LoRA on first use, when it is offered (magicfetch.offer)."""
    try:
        from modules import sd_models

        offered = magicfetch.offer(magic, sd_models.model_data.sd_model)
    except Exception:  # noqa: BLE001 - a list is not worth an error in the panel
        return []
    return [offered] if offered else []


def writer_names() -> list:
    """The writer list: the checkpoint's text encoder, Magic Prompt with each LoRA found (or the entry that downloads
    it), then the writer files."""
    magic = magic_files()[0]
    return [OWN_ENCODER, *magic, *download_entry(magic), *writer_files()[0]]


def is_magic(name) -> bool:
    return bool(name) and str(name).startswith((MAGIC_CHOICE, OLD_MAGIC_CHOICE))


def resolve(name, magic: dict = None):
    """The entry a writer name stands for now: an entry named before version 1.0.0 under its present name, and the
    download entry, once its file is on disk, as the entry of that file."""
    if not name:
        return name
    name = str(name)
    if name.startswith(OLD_MAGIC_CHOICE):
        name = MAGIC_CHOICE + name[len(OLD_MAGIC_CHOICE) :]
    if magicfetch.is_choice(name):
        try:
            found = magicfetch.downloaded(magic_files()[0] if magic is None else magic)
        except Exception:  # noqa: BLE001 - the entry as it is
            found = None
        return found or name
    return name


def remembered_writer(names: list) -> str:
    """The writer to open with: the one chosen last time if it is still offered, else the checkpoint's text encoder."""
    last = getattr(shared.opts, LAST_WRITER, "")
    if last and last not in names:
        last = resolve(last)
    return last if last in names else OWN_ENCODER


def status_line(writer=None) -> str:
    """Whether the writer can write: the one named, or the one chosen last time. Never loads a model."""
    from modules import sd_models

    files, refused = writer_files()
    magic, magic_refused = magic_files()
    passed_over = "".join(f" *Not offered as a writer: {found.name}, {found.brief}.*" for found in refused)
    passed_over += "".join(f" *Not offered for Magic Prompt: {found.name}, {found.brief}.*" for found in magic_refused)
    chosen = remembered_writer([*magic, *download_entry(magic), *files]) if writer is None else resolve(writer, magic)
    model = sd_models.model_data.sd_model
    if magicfetch.is_choice(chosen):
        return magicfetch.status() + magic_prompt.HIDDEN + passed_over
    if chosen in magic:
        return magic_prompt.status(model, magic[chosen])[1] + passed_over
    if is_magic(chosen):
        return f"{chosen[len(MAGIC_CHOICE):]} is not in the LoRA folders any more; press refresh." + magic_prompt.HIDDEN + passed_over
    path = files.get(chosen)
    if path is not None:
        return status(None, path)[1] + passed_over
    if model is None or type(model).__name__ == "FakeInitialModel":
        return "No checkpoint is loaded yet. The text encoder is checked when you generate." + passed_over
    hint = magic_prompt.hint() if getattr(model, "is_ideogram4", False) and not magic else ""
    return status(model)[1] + pruna_hint() + hint + passed_over


STOCK_ENCODER_INFO = (
    "For P-Image-OSS and MiniMax-H3-Image: builds a text encoder from the stock Qwen3-VL 4B and Pruna's text connector. "
    "It writes far better text than Pruna's retrained encoder. The first click only says what it would do."
)


STOCK_ENCODER_BUTTON, STOCK_ENCODER_AGAIN = "Build stock encoder for P-Image-OSS", "Click again to build"
STOCK_ENCODER_PRECISIONS = {"int8 with ConvRot (best)": "int8_convrot", "bf16": "bf16", "a copy of a stock file on disk": "copy"}


def pruna_hint() -> str:
    """A word in the status line when the loaded text encoder is Pruna's retrained one. Reads file headers only."""
    try:
        from lib_prompt_expansion import hybrid
        from lib_prompt_expansion.headfile import loaded_files

        for path in loaded_files():
            if hybrid.kind(path) == "connector":
                return "" if hybrid.built_here(path) else " Pruna's own encoder writes poor text; *Build stock encoder* under Advanced makes one that writes well."
    except Exception:  # noqa: BLE001 - a hint is not worth an error in the panel
        pass
    return ""


def sampling_options(do_sample, temperature, top_p, cutoff, min_p) -> SamplingOptions:
    """The panel's sampling: top k 20 and Top p, or with the Min p cut-off no top k or top p and min p instead."""
    if cutoff == MIN_P and float(min_p or 0.0) > 0.0:
        return SamplingOptions(do_sample=bool(do_sample), temperature=float(temperature), top_k=0, top_p=1.0, min_p=float(min_p))
    return SamplingOptions(do_sample=bool(do_sample), temperature=float(temperature), top_p=float(top_p))


class PromptExpansionScript(scripts.Script):
    warned_order = False

    def title(self):
        return TITLE

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        presets = preset_files.load()
        names = [preset.name for preset in presets]

        # Filled from the remembered preset whenever the page loads, not from ui-config.json.
        def opening_name():
            chosen = remembered_preset(names)
            return chosen.name if chosen else None

        def opening_text():
            chosen = remembered_preset(names)
            return chosen.text if chosen else ""

        def opening_begin():
            chosen = remembered_preset(names)
            return bool(chosen.begin) if chosen else True

        writers = writer_names()
        magic_at_start = is_magic(remembered_writer(writers))

        # No gr.Group in here: sd-webui-tabs-extension hides a panel that contains one.
        with InputAccordion(False, label=TITLE, elem_id=self.elem_id("enable")) as enabled:
            # read again at every page load, like the writer below it: the line speaks of the writer that is chosen
            state_text = gr.Markdown(value=status_line, elem_id=self.elem_id("status"))
            # while Ideogram 4.6's magic-prompt LoRA downloads, the line is read again every few seconds
            ticker = gr.Timer(3.0, active=False) if hasattr(gr, "Timer") else None
            # refresh sits by the writer: it reloads the writer list and the presets, and checks the loaded checkpoint
            with gr.Row():
                writer = gr.Dropdown(
                    label="Writer",
                    info="What writes the expansion: the text encoder of the loaded checkpoint; with an Ideogram checkpoint, Magic Prompt (Ideogram 4.6's magic-prompt LoRA from a LoRA folder, or downloaded on first use; it writes Ideogram's JSON caption, and for an edit on Ideogram 4.6 dev the edit instruction from the pictures); or any file of the text encoder folders that can write (Qwen3, Qwen3-VL, Qwen3.5, Molmo2), loaded as a model of its own; that works with every checkpoint",
                    choices=writers,
                    value=lambda: remembered_writer(writers),
                    elem_id=self.elem_id("writer"),
                    scale=8,
                )
                refresh = ToolButton(value=refresh_symbol, elem_id=self.elem_id("refresh"), tooltip="Reload the writer list and the preset files, check the loaded checkpoint, and let a failed download be tried again")
            # what Magic Prompt does not use is hidden while it is the writer (it brings its own instructions and length).
            # Built hidden only when Magic Prompt is the writer at start: Forge's ui-config records "visible" only for
            # controls built visible, so a control is never kept hidden by a value saved at another start.
            preset = gr.Dropdown(label="Preset", choices=names, value=opening_name, elem_id=self.elem_id("preset"), visible=not magic_at_start)
            instruction = gr.Textbox(
                label="Expansion prompt",
                info="The instruction given to the text encoder; your prompt follows as the request. {words} is replaced by the length. Edit freely.",
                lines=6,
                value=opening_text,
                elem_id=self.elem_id("instruction"),
                visible=not magic_at_start,
            )
            begin = gr.Checkbox(
                label="Start with my prompt",
                info="The expansion begins with your prompt, word for word, and continues it. Each preset sets this; off for presets that rewrite or translate.",
                value=opening_begin,
                elem_id=self.elem_id("begin"),
                visible=not magic_at_start,
            )
            for component in (writer, preset, instruction, begin):
                component.do_not_save_to_config = True
            with gr.Row():
                words = gr.Slider(label="Length (words)", info="0 = the preset's own length", minimum=0, maximum=400, step=10, value=0, elem_id=self.elem_id("words"), scale=6, visible=not magic_at_start)
                seed = gr.Number(label="Expansion seed", info="-1 = random; else the first prompt's seed, +1 for each next one", value=-1, precision=0, elem_id=self.elem_id("seed"), scale=4)
                random = ToolButton(value=random_symbol, elem_id=self.elem_id("random_seed"), tooltip="Random expansion seed")
                reuse = ToolButton(value=reuse_symbol, elem_id=self.elem_id("reuse_seed"), tooltip="Reuse the start seed of the last job")
            variety = gr.Slider(
                label="Variety",
                info="0 = off. Above 0, each further picture of the same prompt avoids details the earlier ones already used; the first keeps the usual ones. 0.5 is a good start. A picture remade alone then gets another text: its infotext holds the one it was made from",
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=0.0,
                elem_id=self.elem_id("variety"),
            )
            # Expand now: the expansion written into the prompt box before the job (expandnow.py). The mark and the
            # typed prompt are hidden values of the page, never kept in the browser
            with gr.Row():
                expand_now = gr.Button(value="Expand now", elem_id=self.elem_id("expand_now"), scale=2)
                restore = gr.Button(value="Restore", elem_id=self.elem_id("restore"), scale=1)
            expand_note = gr.Markdown("", elem_id=self.elem_id("expand_note"))
            expanded = gr.Textbox(value="", visible=False, elem_id=self.elem_id("expanded"))
            typed = gr.Textbox(value="", visible=False, elem_id=self.elem_id("typed"))
            for component in (expanded, typed):
                component.do_not_save_to_config = True
            with gr.Accordion("Advanced", open=False, elem_id=self.elem_id("advanced")):
                with gr.Row():
                    do_sample = gr.Checkbox(label="Sampling", info="Off: always the most likely word, one text for equal prompts", value=True, elem_id=self.elem_id("sampling"))
                    temperature = gr.Slider(label="Temperature", minimum=0.1, maximum=1.5, step=0.05, value=0.6, elem_id=self.elem_id("temperature"), visible=not magic_at_start)
                    top_p = gr.Slider(label="Top p", minimum=0.1, maximum=1.0, step=0.05, value=0.8, elem_id=self.elem_id("top_p"), visible=not magic_at_start)
                    min_p = gr.Slider(label="Min p", info="Keeps every word at least this share as likely as the likeliest", minimum=0.01, maximum=0.3, step=0.01, value=0.05, elem_id=self.elem_id("min_p"), visible=False)
                    cutoff = gr.Radio(
                        label="Cut-off",
                        info="Top p: the 20 likeliest words, cut at Top p. Min p: temperature 1, and every word likely enough. With Magic Prompt, Min p applies to its first step",
                        choices=[TOP_P, MIN_P],
                        value=TOP_P,
                        elem_id=self.elem_id("cutoff"),
                    )
                with gr.Row():
                    max_tokens = gr.Slider(label="Max new tokens", info="Upper limit for one text", minimum=64, maximum=2048, step=32, value=512, elem_id=self.elem_id("max_tokens"), visible=not magic_at_start)
                    rows = gr.Slider(label="Prompts per pass", info="How many prompts are written side by side", minimum=1, maximum=32, step=1, value=10, elem_id=self.elem_id("rows"))
                    thinking = gr.Checkbox(label="Thinking", info="Reason before writing (Qwen3-4B, and Qwen3-8B with its own output head; the other encoders ignore it). Much slower; set Max new tokens to 1500 or more", value=False, elem_id=self.elem_id("thinking"), visible=not magic_at_start)
                encode_all = gr.Checkbox(
                    label="Encode all prompts at once",
                    info="With a batch count above one: the text encoder is loaded once for the job, not once for every image. Stands down for weights, input images and hires fix.",
                    value=True,
                    elem_id=self.elem_id("encode_all"),
                )
                # P-Image-OSS and MiniMax-H3-Image: Pruna's encoder writes poorly, the stock model behind its connector well
                with gr.Row():
                    build_stock = gr.Button(value=STOCK_ENCODER_BUTTON, elem_id=self.elem_id("build_stock"), scale=1)
                    build_as = gr.Dropdown(
                        label="Build as",
                        info="int8 with ConvRot is made from Qwen's full-precision files (8.9 GB to download unless on disk); a copy takes a stock file from your folders as it is",
                        choices=list(STOCK_ENCODER_PRECISIONS),
                        value=next(iter(STOCK_ENCODER_PRECISIONS)),
                        elem_id=self.elem_id("build_stock_as"),
                        scale=1,
                    )
                    build_text = gr.Markdown(STOCK_ENCODER_INFO, elem_id=self.elem_id("build_stock_text"))
                build_armed = gr.State("")

        def build_stock_encoder(armed, chosen):
            """First click: say what would be done. Second click on the same plan: do it."""
            from lib_prompt_expansion import hybrid
            from lib_prompt_expansion.headfile import library_files, loaded_files

            loaded = loaded_files()
            armed, text = hybrid.press(armed, head_fetch.target_folder(loaded), loaded + library_files(), precision=STOCK_ENCODER_PRECISIONS.get(chosen))
            return armed, text, gr.update(value=STOCK_ENCODER_AGAIN if armed else STOCK_ENCODER_BUTTON)

        build_stock.click(fn=build_stock_encoder, inputs=[build_armed, build_as], outputs=[build_armed, build_text, build_stock])
        # another choice is another plan: the button asks anew
        build_as.change(fn=lambda: ("", STOCK_ENCODER_INFO, gr.update(value=STOCK_ENCODER_BUTTON)), inputs=[], outputs=[build_armed, build_text, build_stock], show_progress=False)

        def pick(name):
            found = preset_files.find(preset_files.load(), name)
            if found is None:
                return gr.skip(), gr.skip()
            remember_preset(found.name)
            return found.text, bool(found.begin)

        # what Magic Prompt does not use is hidden while it is the writer, so nobody edits an instruction that is not sent;
        # its Temperature shows with Min p (Magic Prompt's first step); Top p and Min p show by the cut-off
        unused = [preset, instruction, begin, words, max_tokens, thinking]
        sampling_boxes = [temperature, top_p, min_p]

        def sampling_updates(name, cut, temperature_value=None):
            magic, by_min_p = is_magic(name), cut == MIN_P
            warm = gr.update(visible=not magic or by_min_p) if temperature_value is None else gr.update(visible=not magic or by_min_p, value=temperature_value)
            return [warm, gr.update(visible=not magic and not by_min_p), gr.update(visible=by_min_p)]

        def panel(name, cut):
            timer = [gr.update(active=magicfetch.running())] if ticker is not None else []
            return [status_line(name), *(gr.update(visible=not is_magic(name)) for _ in unused), *sampling_updates(name, cut), *timer]

        def reload(current, writing, cut):
            head_fetch.forget_failures()  # a download that failed is tried again by the next job
            magicfetch.forget()
            fresh = [item.name for item in preset_files.load()]
            offered = writer_names()
            writing = resolve(writing)
            writing = writing if writing in offered else OWN_ENCODER
            return [gr.update(choices=fresh, value=current if current in fresh else (fresh[0] if fresh else None)), gr.update(choices=offered, value=writing), *panel(writing, cut)]

        def pick_writer(name, cut):
            remember(LAST_WRITER, name)
            if magicfetch.is_choice(name):
                magicfetch.start()  # choosing the entry starts the download; the line shows its progress
            return panel(name, cut)

        def tick(name):
            """While the download runs: the line again. When it is over: the list again, with the downloaded file chosen."""
            if magicfetch.running():
                return status_line(name), gr.skip(), gr.update(active=True)
            offered = writer_names()
            now = resolve(name)
            if now != name and now in offered:
                remember(LAST_WRITER, now)
                return status_line(now), gr.update(choices=offered, value=now), gr.update(active=False)
            return status_line(name), gr.skip(), gr.update(active=False)

        def pick_cutoff(cut, name):
            """Min p is meant for temperature 1; going back to Top p brings back the usual 0.6."""
            return sampling_updates(name, cut, TEMPERATURE.get(cut))

        panel_boxes = [state_text, *unused, *sampling_boxes, *([ticker] if ticker is not None else [])]
        if ticker is not None:
            ticker.tick(fn=tick, inputs=[writer], outputs=[state_text, writer, ticker], show_progress=False)
        preset.change(fn=pick, inputs=[preset], outputs=[instruction, begin], show_progress=False)
        writer.change(fn=pick_writer, inputs=[writer, cutoff], outputs=panel_boxes, show_progress=False)
        refresh.click(fn=reload, inputs=[preset, writer, cutoff], outputs=[preset, writer, *panel_boxes], show_progress=False)
        cutoff.change(fn=pick_cutoff, inputs=[cutoff, writer], outputs=sampling_boxes, show_progress=False)
        # opening the panel: the line and the hidden controls follow the writer shown, whatever the page started with
        enabled.change(fn=panel, inputs=[writer, cutoff], outputs=panel_boxes, show_progress=False)
        random.click(fn=lambda: -1, inputs=[], outputs=[seed], show_progress=False)
        reuse.click(fn=lambda: -1 if substitute.last_start_seed is None else substitute.last_start_seed, inputs=[], outputs=[seed], show_progress=False)

        # bound when the tab's output gallery is built (after_component): ImageStitch's panel comes after this one
        panel_values = [writer, preset, instruction, words, seed, do_sample, temperature, top_p, max_tokens, rows, thinking, begin, variety, cutoff, min_p]
        self.__dict__["pending"] = (expand_now, restore, expand_note, expanded, typed, panel_values)

        # newer controls come last: a call through the API that does not know them gets the checkpoint's text encoder,
        # no Variety, the Top p cut-off and no mark of Expand now
        return [enabled, preset, instruction, words, seed, do_sample, temperature, top_p, max_tokens, rows, thinking, begin, encode_all, writer, variety, cutoff, min_p, expanded]

    # --- Expand now

    def after_component(self, component, **kwargs):
        """The page's components the button reads: the prompt box, Width and Height, the img2img picture (the
        background of its canvas, the first one after the canvas) and ImageStitch's switch and gallery."""
        page = self.__dict__.setdefault("page", {})
        elem_id = str(getattr(component, "elem_id", None) or "")
        tab = "img2img" if self.is_img2img else "txt2img"
        if elem_id in (f"{tab}_prompt", f"{tab}_width", f"{tab}_height"):
            page[elem_id.split("_", 1)[1]] = component
        elif elem_id == "img2img_image":
            page["canvas"] = True
        elif page.get("canvas") is True and "logical_image_background" in (getattr(component, "elem_classes", None) or []):
            page["canvas"], page["picture"] = False, component
        elif elem_id.startswith("input-accordion-") and elem_id.endswith("-checkbox"):
            page["last switch"] = component
        elif "imagestitch" in elem_id.replace("_", "").lower() and elem_id.endswith("ref_latent"):
            page["stitch"], page["stitch on"] = component, page.get("last switch")
        elif elem_id == f"{tab}_gallery" and self.__dict__.get("pending"):
            # every script panel of the tab is built by now
            pending, self.__dict__["pending"] = self.__dict__["pending"], None
            self.bind_expand_now(*pending)

    def bind_expand_now(self, expand_now, restore, note, expanded, typed, panel_values):
        page = self.__dict__.get("page", {})
        prompt, width, height = page.get("prompt"), page.get("width"), page.get("height")
        if prompt is None:
            expand_now.interactive = restore.interactive = False
            return
        sizes = [box for box in (width, height) if box is not None]
        pictures = [box for box in (page.get("picture"),) if box is not None and self.is_img2img]
        stitch = [box for box in (page.get("stitch on"), page.get("stitch")) if box is not None] if page.get("stitch on") is not None else []
        layout = (len(sizes), len(pictures), len(stitch))

        def run(*values):
            from modules import call_queue

            return call_queue.wrap_queued_call(lambda: self.expand_now(layout, *values))()

        expand_now.click(fn=run, inputs=[prompt, typed, expanded, *sizes, *pictures, *stitch, *panel_values], outputs=[prompt, expanded, typed, note])

        def back(kept, current):
            box, mark, held = expandnow.restored(kept, current)
            return box, mark, held, "" if box == current else "The typed prompt is back."

        restore.click(fn=back, inputs=[typed, prompt], outputs=[prompt, expanded, typed, note], show_progress=False)

    def expand_now(self, layout, prompt, kept, mark, *values):
        """The button: the expansion of the typed prompt (of the prompt kept from the last press, while the box holds
        what the button wrote), into the prompt box."""
        sizes, pictures, stitch = layout
        values = list(values)
        width, height = (values[:2] + [None, None])[:2] if sizes == 2 else (None, None)
        values = values[sizes:]
        picture = values[0] if pictures else None
        values = values[pictures:]
        stitched = []
        if stitch and values[0] and values[1]:
            stitched = [item[0] if isinstance(item, (tuple, list)) else item for item in values[1]]
        values = values[stitch:]
        source = kept if expandnow.marked(mark) and kept else prompt
        if not str(source or "").strip():
            return gr.skip(), gr.skip(), gr.skip(), "The prompt box is empty."
        job, settings = None, None
        console = expandnow.Console(sys.stdout)
        with console.listening():
            try:
                from modules import sd_models

                model = sd_models.forge_model_reload()[0]
                job = expandnow.job(source, width, height, model, picture, stitched)
                writer, preset, instruction, words, seed, do_sample, temperature, top_p, max_tokens, rows, thinking, begin, variety, cutoff, min_p = values
                settings = self.settings_for(job, preset, instruction, words, seed, do_sample, temperature, top_p, max_tokens, rows, thinking, begin, writer, variety, cutoff, min_p)
                if settings is not None:
                    weights = getattr(shared.opts, "emphasis", "Original") != "None"
                    report = substitute.expand(job, settings, state=shared.state, comments_follow=False, weights=weights)
                    print(f"[{TITLE}] {report.line()}")
            except Exception as problem:  # noqa: BLE001 - the prompt box keeps what it has
                print(f"[{TITLE}] Expand now failed: {problem}")
                return gr.skip(), gr.skip(), gr.skip(), console.last()
        text = expandnow.written(job, source) if settings is not None else None
        if text is None:
            return gr.skip(), gr.skip(), gr.skip(), console.last("The prompt stayed as typed.")
        return text, text, source, f"{console.last()} The next job uses this text as it stands; Restore brings back the typed prompt."

    @staticmethod
    def warn_tags(p):
        """A Magic Prompt LoRA used as a <lora:...> tag: it is not a LoRA for the image model. Its PEFT names match no
        key Forge knows, so Forge only reports a mismatch; a file with other names might be applied to the text
        encoder for the whole job. Either way it is not what the file is for."""
        prompts = list(getattr(p, "all_prompts", None) or [])
        if not any("<lora:" in (prompt or "").lower() for prompt in prompts):
            return
        try:
            usable, refused = magic_files()
            names = magic_prompt.tagged(prompts, [*usable.values(), *refused])
        except Exception:  # noqa: BLE001 - a warning is not worth an error
            return
        for name in names:
            print(f"[{TITLE}] <lora:{name}> is Ideogram 4.6's magic-prompt LoRA, not a LoRA for the image model; as a tag Forge either ignores it or applies it to the text encoder for the whole job. Remove the tag and choose it as the Writer instead.")

    @staticmethod
    def magic_file(p, writer) -> str:
        """The magic-prompt LoRA file of a job whose writer is Magic Prompt, or "" (then the prompts are used as typed,
        and the console says why). The download entry starts the download, and the job goes on as typed until the
        file is complete (it says so once); the first job after the download uses it."""
        usable = magic_files()[0]
        name = resolve(writer, usable)
        found = usable.get(name)
        if found is not None:
            path = found.path
        elif magicfetch.is_choice(name):
            model = getattr(p, "sd_model", None)
            if not getattr(model, "is_ideogram4", False):
                print(f"[{TITLE}] Magic Prompt runs only with an Ideogram 4 checkpoint; the prompts are used as typed.")
                return ""
            path, note = magicfetch.for_job()
            if note:
                print(f"[{TITLE}] {note}")
            if not path:
                return ""
        else:
            shown = name[len(MAGIC_CHOICE) :] if name.startswith(MAGIC_CHOICE) else name
            print(f"[{TITLE}] {shown} is not in the LoRA folders any more; the prompts are used as typed. Choose another writer in the panel.")
            return ""
        if magicfetch.head_record() is not None and magic_prompt.missing_head(getattr(p, "sd_model", None), path):
            from lib_prompt_expansion.headfile import loaded_files

            note = magicfetch.head_for_job(loaded_files())
            if note:
                print(f"[{TITLE}] {note}")
            return ""
        return path

    def scripts_after_me(self, p) -> set[str]:
        """Names ("Class@file.py") of the scripts whose process step runs after this one."""
        try:
            order = [callback.callback for callback in p.scripts.ordered_callbacks("process")]
            mine = order.index(self)
        except Exception:  # noqa: BLE001 - only used for two precautions
            return set()
        return {f"{type(script).__name__}@{os.path.basename(script.filename or '')}" for script in order[mine + 1 :]}

    def before_process(self, p, *args):
        # the prompts as typed, before Dynamic Prompts and the comment remover read a JSON prompt as their syntax
        p.prompt_expansion_typed = typedjson.capture(p)

    def keep_typed_json(self, p):
        """Put back a prompt typed as a JSON object (typedjson.py), whether or not the expansion is on."""
        typed = getattr(p, "prompt_expansion_typed", None)
        if not typed or not any(typedjson.split_object(typed.get(name)) for name in ("prompt", "negative_prompt", "hr_prompt", "hr_negative_prompt")):
            return
        later = self.scripts_after_me(p)
        if any(name.endswith("@dynamic_prompting.py") or name == "ScriptComments@comments.py" for name in later):
            return  # they would read it again after this
        try:
            from modules.processing_scripts.comments import strip_comments

            styles = shared.prompt_styles
            notes = typedjson.restore(p, typed, styles.apply_styles_to_prompt, styles.apply_negative_styles_to_prompt, strip_comments)
        except Exception as problem:  # noqa: BLE001 - a precaution must not stop the job
            notes = [f"a JSON prompt could not be checked ({problem})"]
        for note in notes:
            print(f"[{TITLE}] {note[0].upper()}{note[1:]}.")

    def settings_for(self, p, preset, instruction, words, seed, do_sample, temperature, top_p, max_tokens, rows, thinking, begin, writer, variety, cutoff, min_p):
        """The expansion settings of the panel for this job, or None when its prompts are used as typed (the console
        says why). Used by process() and by Expand now."""
        instruction = (instruction or "").strip()
        writer_file, magic_lora = "", ""
        if is_magic(writer):
            magic_lora = self.magic_file(p, writer)
            if not magic_lora:
                return None
        elif not instruction:
            print(f"[{TITLE}] The expansion prompt is empty; the prompts are used as typed.")
            return None
        elif writer and writer != OWN_ENCODER:
            writer_file = writer_files()[0].get(writer)
            if not writer_file:
                print(f"[{TITLE}] The writer \"{writer}\" is not in the text encoder folders any more; the prompts are used as typed. Choose another writer in the panel.")
                return None

        presets = preset_files.load()
        chosen = preset_files.find(presets, preset)
        settings = substitute.Settings(
            instruction="" if magic_lora else instruction,
            preset_name=magic_prompt.MODE if magic_lora else preset_files.name_of(presets, instruction),
            words=0 if magic_lora else preset_files.effective_words(instruction, int(words or 0), chosen.words if chosen else 0),
            seed=-1 if seed is None else int(seed),
            sampling=sampling_options(do_sample, temperature, top_p, cutoff, min_p),
            max_new_tokens=int(max_tokens),
            rows_per_pass=int(rows),
            thinking=bool(thinking),
            begin=bool(begin),
            replay=bool(getattr(shared.opts, "prompt_expansion_replay", True)),
            int8_kernel=bool(getattr(shared.opts, "prompt_expansion_int8_kernel", True)),
            writer_file=writer_file,
            after_writing=AFTER_WRITING_CHOICES.get(getattr(shared.opts, AFTER_WRITING, ""), "keep"),
            magic_lora=magic_lora,
            variety=max(0.0, min(1.0, float(variety or 0.0))),
        )
        return settings

    def process(self, p, enabled=False, preset=None, instruction="", words=0, seed=-1, do_sample=True, temperature=0.6, top_p=0.8, max_tokens=512, rows=10, thinking=False, begin=False, encode_all=True, writer=None, variety=0.0, cutoff=TOP_P, min_p=0.05, expanded="", *_):
        self.keep_typed_json(p)
        if not enabled:
            return
        if expandnow.marked(expanded):
            print(f"[{TITLE}] The prompt box holds what Expand now wrote: the prompts are used as they stand (Restore brings back the typed prompt).")
            return
        self.warn_tags(p)
        settings = self.settings_for(p, preset, instruction, words, seed, do_sample, temperature, top_p, max_tokens, rows, thinking, begin, writer, variety, cutoff, min_p)
        if settings is None:
            return

        later = self.scripts_after_me(p)
        comments_follow = "ScriptComments@comments.py" in later and bool(getattr(shared.opts, "enable_prompt_comments", False))
        if any(name.endswith("@dynamic_prompting.py") for name in later) and not PromptExpansionScript.warned_order:
            PromptExpansionScript.warned_order = True
            print(f"[{TITLE}] Dynamic Prompts runs after this extension, so wildcards are expanded as text. Check Settings > Callbacks, or the folder name (webui-prompt-expansion).")

        # with Emphasis set to "None" brackets are plain characters, for Forge and for weight extensions alike
        weights = getattr(shared.opts, "emphasis", "Original") != "None"
        report = substitute.expand(p, settings, state=shared.state, comments_follow=comments_follow, weights=weights)
        print(f"[{TITLE}] {report.line()}")

        if encode_all and report.expanded:

            def stopped():
                state = shared.state
                return bool(getattr(state, "interrupted", False) or getattr(state, "skipped", False) or getattr(state, "stopping_generation", False))

            def announce(line):
                shared.state.textinfo = line

            p.prompt_expansion_encode_once = encode_once.install(p, weighted=report.weighted, should_stop=stopped, announce=announce)

    def postprocess(self, p, processed, *args):
        helper = getattr(p, "prompt_expansion_encode_once", None)
        if helper is not None:
            helper.release()
            p.prompt_expansion_encode_once = None

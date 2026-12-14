"""Expand now: the expansion written into the prompt box before the job, and the typed prompt kept for Restore.

The button runs the same expansion a job runs, on a job of its own: one prompt (the prompt box), the panel's seed,
the page's size, and for an Ideogram 4.6 dev edit the img2img picture and ImageStitch's. What it wrote goes into the
prompt box, and two hidden values of the panel remember it: the text written (the mark) and the prompt as typed. A
job whose mark is set uses its prompts as they stand, whatever the user changed in the box since: the box was
expanded once. Restore puts the typed prompt back and clears the mark. Nothing of this is kept anywhere but in the
page's own components (no browser storage); a reload of the page clears it.
"""

import contextlib
import logging
from types import SimpleNamespace

TAG = "[Prompt Expansion]"


def job(prompt: str, width, height, model, picture=None, stitched=None):
    """The job the button expands: what substitute.expand and Magic Prompt read of a real one. An img2img picture is
    shown at its own size (as the Ideogram extension's edits are made since its 0.3.0), so the page's Width and
    Height do not squash it."""
    width, height = int(width or 1024), int(height or 1024)
    if picture is not None:
        width, height = picture.size
    return SimpleNamespace(
        prompt=prompt,
        all_prompts=[prompt],
        main_prompt=prompt,
        all_hr_prompts=[],
        width=width,
        height=height,
        init_images=[picture] if picture is not None else [],
        resize_mode=0,
        sd_model=model,
        extra_generation_params={},
        scripts=None,
        script_args=None,
        prompt_expansion_stitched=list(stitched or []),
        n_iter=1,
        batch_size=1,
        styles=[],
    )


def written(p, typed: str):
    """The text the button wrote, or None when the prompt stayed as typed."""
    prompts = list(getattr(p, "all_prompts", None) or [])
    if not prompts or prompts[0] == typed or not str(prompts[0]).strip():
        return None
    return prompts[0]


def marked(mark) -> bool:
    """Whether the prompt box holds what the button wrote (the job then uses it as it stands)."""
    return bool(str(mark or "").strip())


def restored(typed, current):
    """(the prompt box, the mark, the typed prompt) after Restore: the typed prompt back, nothing marked. Without a
    typed prompt kept, the box stays as it is."""
    if typed is None or not str(typed).strip():
        return current, "", ""
    return typed, "", ""


class Console(logging.Handler):
    """The console lines of Prompt Expansion while the button runs: printed as usual, and kept for the panel. Forge
    turns print() into its "system" logger, so the lines are taken from there, and from stdout where print is
    print."""

    LOGGER = "system"

    def __init__(self, original):
        super().__init__(level=logging.INFO)
        self.original = original
        self.lines = []

    def take(self, text):
        for line in str(text).splitlines():
            if line.startswith(TAG):
                self.lines.append(line[len(TAG):].strip())

    def emit(self, record):
        try:
            self.take(record.getMessage())
        except Exception:  # noqa: BLE001 - a note for the panel is not worth an error
            pass

    def write(self, text):
        self.original.write(text)
        self.take(text)
        return len(text)

    @contextlib.contextmanager
    def listening(self):
        logger = logging.getLogger(self.LOGGER)
        logger.addHandler(self)
        try:
            with contextlib.redirect_stdout(self):
                yield self
        finally:
            logger.removeHandler(self)

    def flush(self):
        self.original.flush()

    def last(self, default: str = "") -> str:
        return self.lines[-1] if self.lines else default

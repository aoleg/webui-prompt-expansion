"""Ideogram 4.6's magic-prompt LoRA, downloaded on first use.

When no magic-prompt LoRA is in Forge's LoRA folders and an Ideogram checkpoint is selected, the Writer list offers one
entry, "Magic Prompt (Ideogram 4.6): downloads on first use (x.x GB)". Choosing it, or the first job that needs it,
starts the download in a worker thread (fetch.start) into `<LoRA folder>/qwen3vl_8b/`, where the list finds it from then
on. The panel's status line and the console show the progress and name the licence. A job that arrives before the file
is complete uses the prompts as typed and says so once; the next job after it uses Magic Prompt. Interrupt does not
stop the download; the panel's refresh button lets a failed one be tried again.

The record of the file (LORA) is empty until the file is published: while it is empty nothing is offered or downloaded,
and the LoRA is put into a LoRA folder by hand, as the README says. The same holds for the output head of Qwen3-VL 8B
(HEAD), which is needed only when the loaded encoder file was saved without it.
"""

import os
from typing import Callable, Optional

from . import fetch
from .fetch import FileDownload

SUBFOLDER = "qwen3vl_8b"  # below Forge's LoRA folder
LABEL = "Ideogram 4.6's magic-prompt LoRA"
LICENCE = "Ideogram 4.6 Non-Commercial licence"
LICENCE_URL = "https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"

# The file to download, offered in the Writer list: Ideogram's ComfyUI release of the weights (a copy of
# Comfy-Org/Ideogram-4.6 at 4570f36602b8ad9ab5bef7f151490bb97e7614f7). The repository is gated; an HF_TOKEN in Forge's
# environment of an account that accepted its terms is sent. Emptied (repo=""), nothing is offered or downloaded.
LORA = FileDownload(
    repo="ideogram-ai/Ideogram-4.6-dev-Comfy",
    revision="f4cb7fbaaf5284f451e78f5d0e0370dfc8add81a",
    filename="loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
    size=840052936,
    sha256="6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0",
    licence=LICENCE,
    licence_url=LICENCE_URL,
    kind=fetch.LORA,
    subfolder=SUBFOLDER,
    what=LABEL,
)

# The output head of Qwen3-VL 8B (lm_head, 151936 x 4096, bf16, 1.24 GB, Qwen's, Apache 2.0), for an encoder file saved
# without it (Ideogram's own bf16 encoder). Qwen keeps it in a shard with 361 other tensors, so a file that holds the
# head alone is needed. Empty until there is one; it goes into the text encoder folder the encoder came from.
HEAD = FileDownload(
    repo="",
    revision="",
    filename="",
    size=0,
    sha256="",
    save_as="qwen3vl_8b_lm_head.safetensors",
    licence="Apache 2.0",
    kind=fetch.HEAD,
    what="the output head of Qwen3-VL 8B",
)

PREFIX = "downloads on first use"


def record() -> Optional[FileDownload]:
    """The LoRA's record when it is filled in, else None."""
    return LORA if LORA.ready else None


def head_record() -> Optional[FileDownload]:
    return HEAD if HEAD.ready else None


def choice() -> str:
    """The entry in the Writer list."""
    from .magiclora import MAGIC_CHOICE

    size = f" ({LORA.size / 1e9:.1f} GB)" if LORA.size else ""
    return f"{MAGIC_CHOICE}{PREFIX}{size}"


def is_choice(name) -> bool:
    from .magiclora import MAGIC_CHOICE

    return bool(name) and str(name).startswith(MAGIC_CHOICE + PREFIX)


def target(folders=None) -> Optional[str]:
    """Where the LoRA is saved: `<first LoRA folder>/qwen3vl_8b/<its name>`. folders: the LoRA folders."""
    source = record()
    return None if source is None else fetch.target_path(source, (), folders)


def ideogram_selected(sd_model=None, checkpoint: Optional[str] = None) -> bool:
    """Whether the loaded checkpoint is Ideogram 4 (the Ideogram extension marks it), or, before one is loaded, the
    checkpoint selected at the top of the page is named for Ideogram."""
    if getattr(sd_model, "is_ideogram4", False):
        return True
    if checkpoint is None:
        try:
            from modules import shared

            checkpoint = str(getattr(shared.opts, "sd_model_checkpoint", "") or "")
        except Exception:  # noqa: BLE001 - outside Forge nothing is selected
            checkpoint = ""
    loaded = sd_model is not None and type(sd_model).__name__ != "FakeInitialModel"
    return not loaded and "ideogram" in checkpoint.lower()


def offer(usable: dict, sd_model=None, checkpoint: Optional[str] = None, folders=None) -> Optional[str]:
    """The download entry for the Writer list, or None: offered while the record is filled in, downloads are on, no
    usable magic-prompt LoRA and no file at the download's place is on disk, and an Ideogram checkpoint is selected
    (or this session's download of it is running or failed, so that the entry chosen stays in the list)."""
    source = record()
    if source is None or not fetch.allowed() or usable:
        return None
    path = target(folders)
    if path is None or os.path.exists(path):
        return None
    if fetch.job(source) is None and not ideogram_selected(sd_model, checkpoint):
        return None
    return choice()


def downloaded(usable: dict, folders=None) -> Optional[str]:
    """The Writer entry of the downloaded LoRA, when it is on disk and usable."""
    path = target(folders)
    if path is None:
        return None
    for name, found in usable.items():
        if os.path.normcase(os.path.abspath(found.path)) == os.path.normcase(os.path.abspath(path)):
            return name
    return None


_said: set = set()  # what a job has said once


def _once(key: str, text: str) -> Optional[str]:
    if key in _said:
        return None
    _said.add(key)
    return text


def for_job(*, log: Callable[[str], None] = print, folders=None, endpoint: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """For a job whose writer is the download entry: (the LoRA's path when it is on disk, a line for the console or
    None). Starts the download when it has not started; then the job uses the prompts as typed, and says so once."""
    source = record()
    if source is None:
        return None, "Ideogram 4.6's magic-prompt LoRA cannot be downloaded by this version; put it into a LoRA folder by hand (see the README). The prompts are used as typed."
    path = target(folders)
    if path is None:
        return None, "Forge's LoRA folder is not known, so the magic-prompt LoRA cannot be downloaded. The prompts are used as typed."
    if os.path.isfile(path):
        return path, None
    where = os.path.dirname(path)
    if not fetch.allowed():
        return None, _once("off", f"Magic Prompt needs {LABEL}, and {fetch.OFF}. The prompts are used as typed. {fetch.by_hand(source, where, endpoint)}")
    if fetch.failure(source) is not None:
        return None, _once("failed:" + fetch.failure(source), f"The download of {LABEL} failed ({fetch.failure(source)}). The prompts are used as typed; press the panel's refresh button to try again.")
    task = fetch.start(source, path, log=log, endpoint=endpoint)
    if task is None:
        return None, None
    if task.done and os.path.isfile(path):
        return path, None
    return None, _once("downloading", f"{LABEL} is still downloading ({task.share()}), so this job uses the prompts as typed. The first job after the download uses Magic Prompt. Licence: {source.licence_text()}.")


def start(*, log: Callable[[str], None] = print, folders=None, endpoint: Optional[str] = None) -> Optional[fetch.Job]:
    """Start the download when its entry is chosen in the panel. Nothing happens when it runs, is done or failed."""
    source = record()
    path = target(folders)
    if source is None or path is None or os.path.isfile(path):
        return None
    return fetch.start(source, path, log=log, endpoint=endpoint)


def running() -> bool:
    """Whether the LoRA (or the head) is downloading now; the panel then updates its status line every few seconds."""
    tasks = [fetch.job(source) for source in (LORA, HEAD) if source.ready]
    return any(task is not None and task.running for task in tasks)


def status(folders=None) -> str:
    """The panel's line for the download entry: what will happen, the progress, or why it failed. Names the licence."""
    source = record()
    if source is None:
        return f"{LABEL} cannot be downloaded by this version; put it into a LoRA folder by hand (see the README) and press refresh."
    path = target(folders)
    where = os.path.dirname(path) if path else "Forge's LoRA folder"
    licence = f"Licence: {source.licence_text(markdown=True)}; read it before you use the LoRA."
    if path and os.path.isfile(path):
        return f"{LABEL} is downloaded to {where}. Press refresh to choose it."
    if not fetch.allowed():
        return f"{fetch.OFF}, so {LABEL} is not downloaded. Get [the file]({source.url()}) by hand and put it into {where}, then press refresh."
    task = fetch.job(source)
    if fetch.failure(source) is not None:
        return f"The download of {LABEL} failed: {fetch.failure(source)}. Press refresh to try again, or get [the file]({source.url()}) by hand and put it into {where}."
    if task is not None and task.done:
        return f"{LABEL} is downloaded to {where}. Press refresh to choose it."
    if task is not None:
        return f"Downloading {LABEL}: {task.share()}, to {where}. {licence} Until the file is complete, jobs use the prompts as typed; the first job after it uses Magic Prompt."
    return f"Magic Prompt with {LABEL}: it is downloaded once ({source.gigabytes()}, {source.describe()}) into {where}, in the background, when you choose this entry or generate. {licence}"


def head_for_job(loaded, *, log: Callable[[str], None] = print, folders=None, endpoint: Optional[str] = None) -> Optional[str]:
    """For a Magic Prompt job whose Qwen3-VL 8B encoder was saved without its output head: start the head's download in
    the background (into the text encoder folder the encoder came from) and say so once. None when there is no record."""
    source = head_record()
    if source is None:
        return None
    path = fetch.target_path(source, list(loaded), folders)
    if path is None or os.path.isfile(path):
        return None
    if not fetch.allowed():
        return _once("head-off", f"Qwen3-VL 8B was saved without its output head, and {fetch.OFF}. The prompts are used as typed. {fetch.by_hand(source, os.path.dirname(path), endpoint)}")
    if fetch.failure(source) is not None:
        return _once("head-failed:" + fetch.failure(source), f"The download of {source.what} failed ({fetch.failure(source)}). The prompts are used as typed; press the panel's refresh button to try again.")
    task = fetch.start(source, path, log=log, endpoint=endpoint)
    if task is None or task.done:
        return None
    return _once("head-downloading", f"Qwen3-VL 8B was saved without its output head; {source.what} is downloading ({task.share()}), so this job uses the prompts as typed.")


def forget() -> None:
    """The refresh button: the next job says again what it does."""
    _said.clear()

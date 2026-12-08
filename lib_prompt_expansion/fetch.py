"""Download a file the extension needs and the user does not have: an encoder's own output head, or Ideogram 4.6's
magic-prompt LoRA.

Each file has a record (FileDownload): the Hugging Face repository, the pinned revision it is taken from, its size and
SHA-256, its name on disk and its licence, and a kind that says which of Forge's folders it goes to: an output head
into the text encoder folder the encoder came from, the LoRA into `<LoRA folder>/qwen3vl_8b/`, where the Writer list
looks for it.

Qwen publishes the head of Qwen3-8B as one shard of its repository: a file that holds that tensor and nothing else.
When FLUX.2 Klein 9B is first used for writing and the head is not on disk, that shard is downloaded during the job
(ensure). The magic-prompt LoRA is downloaded in a worker thread instead (start), so that a job does not wait for it.

Every download resumes a `.part` file, is checked against its size and SHA-256, honours `HF_ENDPOINT` (a mirror) and
an `HF_TOKEN` already in the environment, and can be switched off with the setting "Download missing files". Nothing
here raises into a generation: a failed download is explained in the console and the job goes on (with a borrowed
head when one is at hand, else with the prompts as typed).
"""

import hashlib
import os
import re
import shutil
import threading
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

CHUNK = 1 << 20
TAG = "[Prompt Expansion]"
SETTING = "prompt_expansion_download"  # Settings > Prompt Expansion > Download missing files
SETTING_LABEL = "Download missing files"

HEAD, LORA = "head", "lora"  # the kinds of file, each with its own folder


class FetchError(Exception):
    """A download that did not happen; the text is written for the console."""


class Stopped(FetchError):
    """The user interrupted the job while the download ran."""


@dataclass(frozen=True)
class FileDownload:
    repo: str = ""  # the Hugging Face repository
    revision: str = ""  # the commit the file is taken from, so that it is always the same file
    filename: str = ""  # its name in the repository (may include a folder)
    size: int = 0
    sha256: str = ""
    save_as: str = ""  # its name on disk; empty: the file name in the repository
    licence: str = ""
    kind: str = HEAD  # HEAD: into a text encoder folder; LORA: into the LoRA folder
    subfolder: str = ""  # below that folder
    what: str = "the output head"  # for the console
    licence_url: str = ""

    @property
    def ready(self) -> bool:
        """Whether the record is filled in. An empty record downloads nothing, and nothing offers it."""
        return bool(self.repo and re.fullmatch(r"[0-9a-f]{40}", self.revision or "") and self.filename and self.size > 0 and re.fullmatch(r"[0-9a-f]{64}", self.sha256 or ""))

    @property
    def name(self) -> str:
        """Its name on disk."""
        return self.save_as or os.path.basename(self.filename)

    def url(self, endpoint: Optional[str] = None) -> str:
        endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
        return f"{endpoint}/{self.repo}/resolve/{self.revision}/{self.filename}"

    def describe(self) -> str:
        return f"{os.path.basename(self.filename)} of {self.repo} on Hugging Face"

    def gigabytes(self) -> str:
        return f"{self.size / 1e9:.2f} GB"

    def licence_text(self, markdown: bool = False) -> str:
        """The licence, with its address when it has one: as a link for the panel, in brackets for the console."""
        if not self.licence_url:
            return self.licence
        return f"[{self.licence}]({self.licence_url})" if markdown else f"{self.licence}, {self.licence_url}"


HeadDownload = FileDownload  # the earlier name


def allowed() -> bool:
    """The setting "Download missing files" (on unless switched off; outside Forge always on)."""
    try:
        from modules import shared

        return bool(getattr(shared.opts, SETTING, True))
    except Exception:  # noqa: BLE001 - outside Forge there are no settings
        return True


OFF = f"{SETTING_LABEL} is off (Settings > Prompt Expansion)"

_lock = threading.Lock()
_failed: dict[str, str] = {}  # name on disk -> reason; a failed download is not tried again in this session
_told: set = set()  # (name on disk, what was said): what the console has been told once already


def forget_failures():
    """Called by the panel's refresh button: the next job (or choosing the entry again) tries a failed download again."""
    _failed.clear()
    _told.clear()
    with _jobs_lock:
        for name in [name for name, job in _jobs.items() if job.error]:
            del _jobs[name]


def failure(source: FileDownload) -> Optional[str]:
    """Why this download failed in this session, or None."""
    return _failed.get(source.name)


def unavailable(source: FileDownload) -> Optional[str]:
    """Why this file will not be downloaded now (it failed in this session, or downloads are switched off), or None."""
    if not allowed():
        return OFF
    return failure(source)


def configured_folders() -> list[str]:
    """Forge's text encoder folders: those given on the command line first, then models/text_encoder."""
    folders = []
    try:
        from modules import paths, shared

        folders += [str(folder) for folder in (getattr(shared.cmd_opts, "text_encoder_dirs", None) or [])]
        folders.append(os.path.join(paths.models_path, "text_encoder"))
    except Exception:  # noqa: BLE001 - outside Forge there is nothing to look at
        pass
    return [os.path.abspath(folder) for folder in folders]


def lora_folders() -> list[str]:
    """Forge's LoRA folders: `--lora-dir` (models/Lora by default) first, then every `--lora-dirs`."""
    from .magiclora import lora_folders as listed

    return [os.path.abspath(folder) for folder in listed()]


def _same(path: str) -> str:
    """A path for comparing: absolute, and on Windows without regard to case ("s:\\Models" is "S:\\models")."""
    return os.path.normcase(os.path.abspath(path))


def _inside(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([_same(path), _same(folder)]) == _same(folder)
    except ValueError:  # another drive
        return False


def target_folder(loaded: Iterable[str], folders: Optional[Iterable[str]] = None) -> Optional[str]:
    """Where a head is saved: the text encoder folder the loaded encoder came from.

    When no loaded file lies in a configured folder, a folder that is named for text encoders is taken before any
    other (an install that borrows ComfyUI's folders lists its old "clip" folder first), then the first one.
    """
    folders = [os.path.abspath(folder) for folder in (configured_folders() if folders is None else folders)]
    for path in loaded:
        for folder in folders:
            if path and _inside(path, folder):
                return folder
    named = [folder for folder in folders if "text_encoder" in os.path.basename(folder).lower()]
    return (named or folders or [None])[0]


def kind_folder(source: FileDownload, loaded: Iterable[str] = (), folders: Optional[Iterable[str]] = None) -> Optional[str]:
    """The folder this file goes to. folders: the text encoder folders for a head, the LoRA folders for the LoRA."""
    if source.kind == LORA:
        listed = [os.path.abspath(folder) for folder in (lora_folders() if folders is None else folders)]
        base = listed[0] if listed else None
    else:
        base = target_folder(loaded, folders)
    if base is None:
        return None
    return os.path.join(base, source.subfolder) if source.subfolder else base


def target_path(source: FileDownload, loaded: Iterable[str] = (), folders: Optional[Iterable[str]] = None) -> Optional[str]:
    folder = kind_folder(source, list(loaded), folders)
    return None if folder is None else os.path.join(folder, source.name)


def _token() -> Optional[str]:
    """A Hugging Face token the user already has in the environment. The extension never asks for one."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return None


def _explain(problem: Exception, host: str) -> str:
    """One readable sentence for a network or disk error."""
    import requests

    if isinstance(problem, FetchError):
        return str(problem)
    if isinstance(problem, requests.exceptions.HTTPError):
        code = getattr(problem.response, "status_code", 0)
        gated = "the repository may be gated: accept its terms on the website and set HF_TOKEN in Forge's environment"
        meaning = {401: f"the server asks for a login; {gated}", 403: f"the server refused access; {gated}", 404: "the file is not there any more", 429: "the server is limiting downloads right now"}.get(code, "the server reported an error" if code >= 500 else "the request was refused")
        return f"{host} answered {code} ({meaning})"
    if isinstance(problem, requests.exceptions.SSLError):
        return f"no secure connection to {host} ({type(problem).__name__})"
    if isinstance(problem, requests.exceptions.Timeout):
        return f"{host} did not answer in time"
    if isinstance(problem, requests.exceptions.ConnectionError):
        return f"no connection to {host} (offline, blocked, or the address does not resolve)"
    if isinstance(problem, requests.exceptions.RequestException):
        return f"the download from {host} broke off ({type(problem).__name__})"
    if isinstance(problem, PermissionError):
        return f"no permission to write there ({problem.strerror or problem})"
    if isinstance(problem, OSError):
        return f"the file could not be written ({problem.strerror or problem})"
    return f"{type(problem).__name__}: {problem}"


def download(
    source: FileDownload,
    target: str,
    *,
    should_stop: Optional[Callable[[], bool]] = None,
    endpoint: Optional[str] = None,
    progress: bool = True,
    on_bytes: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Download `source` to `target`, resuming a part file, and check size and SHA-256. Raises FetchError.

    on_bytes: called with (bytes on disk, size) as the file arrives.
    """
    import requests

    url = source.url(endpoint)
    host = url.split("/")[2]
    part = target + ".part"
    try:
        if os.path.exists(target):
            raise FetchError(f"{target} exists but is not the expected file; delete or rename it")
        os.makedirs(os.path.dirname(target), exist_ok=True)

        digest, have = hashlib.sha256(), 0
        if os.path.exists(part):
            if os.path.getsize(part) > source.size:
                os.remove(part)
            else:
                with open(part, "rb") as handle:
                    while block := handle.read(CHUNK):
                        digest.update(block)
                        have += len(block)
        free = shutil.disk_usage(os.path.dirname(target)).free
        if free < source.size - have + (64 << 20):
            raise FetchError(f"not enough free space in {os.path.dirname(target)}: {free / 1e9:.2f} GB free, {(source.size - have) / 1e9:.2f} GB needed")
        if on_bytes is not None:
            on_bytes(have, source.size)

        if have < source.size:
            headers = {"User-Agent": "webui-prompt-expansion"}
            token = _token()
            if token:
                headers["Authorization"] = f"Bearer {token}"  # requests drops it when a redirect leaves the host
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60), allow_redirects=True) as response:
                if have and response.status_code == 416:  # the part file is already the whole file or longer
                    response.close()
                    os.remove(part)
                    return download(source, target, should_stop=should_stop, endpoint=endpoint, progress=progress, on_bytes=on_bytes)
                response.raise_for_status()
                if have and response.status_code != 206:  # the server sent the whole file again
                    digest, have = hashlib.sha256(), 0
                bar = None
                if progress:
                    try:
                        from tqdm import tqdm

                        bar = tqdm(total=source.size, initial=have, unit="B", unit_scale=True, unit_divisor=1000, desc=source.name, leave=False)
                    except Exception:  # noqa: BLE001 - a progress bar is not worth a failed download
                        bar = None
                try:
                    with open(part, "ab" if have else "wb") as handle:
                        for block in response.iter_content(CHUNK):
                            if should_stop is not None and should_stop():
                                raise Stopped("the job was interrupted")
                            handle.write(block)
                            digest.update(block)
                            have += len(block)
                            if bar is not None:
                                bar.update(len(block))
                            if on_bytes is not None:
                                on_bytes(have, source.size)
                            if have > source.size:
                                break
                finally:
                    if bar is not None:
                        bar.close()

        if have < source.size:
            raise FetchError(f"the connection to {host} closed after {have / 1e9:.2f} of {source.gigabytes()}; what was downloaded is kept and the download resumes next time")
        if have != source.size or digest.hexdigest() != source.sha256:
            os.remove(part)
            raise FetchError(f"what {host} sent is not the expected file (size or SHA-256 differs); it was deleted")
        os.replace(part, target)
        return target
    except FetchError:
        raise
    except Exception as problem:  # noqa: BLE001 - every failure becomes one sentence for the console
        raise FetchError(_explain(problem, host)) from problem


def existing(source: FileDownload, loaded: Iterable[str] = (), folders: Optional[Iterable[str]] = None) -> list[str]:
    """The downloaded file, when it is on disk. Forge's own file lists only learn of it at their next refresh."""
    if not source.ready:
        return []
    path = target_path(source, list(loaded), folders)
    return [path] if path and os.path.isfile(path) else []


def by_hand(source: FileDownload, where: str, endpoint: Optional[str] = None) -> str:
    """The sentence that says how to get the file without the extension."""
    return f"To get it by hand, download {source.url(endpoint)} and put it into {where}."


def ensure(
    source: FileDownload,
    loaded: Iterable[str],
    *,
    encoder: str = "the text encoder",
    fallback: str = "",
    should_stop: Optional[Callable[[], bool]] = None,
    announce: Optional[Callable[[str], None]] = None,
    log: Callable[[str], None] = print,
    folders: Optional[Iterable[str]] = None,
    endpoint: Optional[str] = None,
    progress: bool = True,
) -> Optional[str]:
    """The path of the downloaded head, downloading it first during the job when needed; None when that failed or
    downloads are switched off. Never raises.

    encoder: its name for the console. fallback: what happens to the job if the download fails, as a sentence.
    announce: called with one line for the UI's progress text while the download runs.
    """
    with _lock:
        try:
            target = target_path(source, list(loaded), folders)
            if target is None:
                raise FetchError("Forge's text encoder folder is not known")
            if source.name in _failed:
                return None
            if not allowed():
                if (source.name, OFF) not in _told:
                    _told.add((source.name, OFF))
                    log(f"{TAG} {encoder} was saved without its output head, and {OFF}.")
                    if fallback:
                        log(f"{TAG} {fallback}")
                    log(f"{TAG} {by_hand(source, os.path.dirname(target), endpoint)}")
                return None
            if os.path.exists(target + ".part"):
                log(f"{TAG} Going on with the download of the output head of {encoder}: {source.describe()} ({source.gigabytes()}) to {target}")
            else:
                log(f"{TAG} {encoder} was saved without its output head. Downloading it once: {source.describe()} ({source.gigabytes()}, {source.licence_text()}) to {target}")
            if announce is not None:
                announce(f"Prompt Expansion: downloading the output head ({source.gigabytes()})")
            download(source, target, should_stop=should_stop, endpoint=endpoint, progress=progress)
            log(f"{TAG} The output head is saved and its SHA-256 is verified. It is used from now on.")
            return target
        except Stopped:
            log(f"{TAG} The download of the output head was interrupted. What was downloaded is kept, and the next job goes on from there.")
            return None
        except Exception as problem:  # noqa: BLE001 - a download must never stop a generation
            reason = str(problem) if isinstance(problem, FetchError) else f"{type(problem).__name__}: {problem}"
            _failed[source.name] = reason
            where = os.path.dirname(target) if "target" in locals() and target else "a text encoder folder"
            log(f"{TAG} The output head could not be downloaded: {reason}.")
            if fallback:
                log(f"{TAG} {fallback}")
            log(f"{TAG} {by_hand(source, where, endpoint)} The download is tried again after a restart of Forge, or when you press the refresh button of the Prompt Expansion panel.")
            return None


# --- in the background --------------------------------------------------------------------------------------------


class Job:
    """One download in a worker thread. Read by the panel's status line; the job's own fields are its state."""

    def __init__(self, source: FileDownload, target: str):
        self.source, self.target = source, target
        self.have = 0
        self.done = False
        self.error = ""
        self.thread: Optional[threading.Thread] = None
        self._tenth = -1

    @property
    def running(self) -> bool:
        return not self.done and not self.error

    def share(self) -> str:
        """How much is on disk, for the console and the panel."""
        size = max(1, self.source.size)
        return f"{self.have / 1e9:.2f} of {self.source.gigabytes()} ({100 * self.have // size} %)"


_jobs: dict[str, Job] = {}  # name on disk -> its download in this session
_jobs_lock = threading.Lock()


def job(source: FileDownload) -> Optional[Job]:
    """The background download of this file in this session, running, done or failed; None if there is none."""
    return _jobs.get(source.name)


def start(source: FileDownload, target: str, *, log: Callable[[str], None] = print, endpoint: Optional[str] = None) -> Optional[Job]:
    """Download `source` to `target` in a worker thread, unless that is already running, done or failed in this
    session (the refresh button forgets a failure). Returns the job; None when the record is empty or downloads are
    switched off. The worker never raises; an interrupt of a generation does not stop it."""
    if not source.ready or not allowed():
        return None
    with _jobs_lock:
        known = _jobs.get(source.name)
        if known is not None:
            return known
        task = Job(source, target)
        _jobs[source.name] = task
        task.thread = threading.Thread(target=_work, args=(task, log, endpoint), name=f"prompt-expansion-download-{source.name}", daemon=True)
        task.thread.start()
    return task


def _work(task: Job, log: Callable[[str], None], endpoint: Optional[str]) -> None:
    source, target = task.source, task.target
    folder = os.path.dirname(target)

    def arrived(have: int, size: int) -> None:
        task.have = have
        tenth = 10 * have // max(1, size)
        if tenth != task._tenth:
            if task._tenth >= 0 and tenth < 10:
                log(f"{TAG} Downloading {source.what}: {task.share()}")
            task._tenth = tenth

    try:
        going_on = os.path.exists(target + ".part")
        log(f"{TAG} {'Going on with the download of' if going_on else 'Downloading'} {source.what}, once, in the background: {source.describe()} ({source.gigabytes()}) to {target}")
        if source.licence:
            log(f"{TAG} Licence: {source.licence_text()}. Read it before you use the file.")
        download(source, target, endpoint=endpoint, progress=False, on_bytes=arrived)
        task.done = True
        log(f"{TAG} {source.what[0].upper()}{source.what[1:]} is saved and its SHA-256 is verified. The next job uses it.")
    except Exception as problem:  # noqa: BLE001 - a worker thread has nobody to raise to
        reason = str(problem) if isinstance(problem, FetchError) else f"{type(problem).__name__}: {problem}"
        _failed[source.name] = reason
        task.error = reason
        log(f"{TAG} {source.what[0].upper()}{source.what[1:]} could not be downloaded: {reason}.")
        log(f"{TAG} {by_hand(source, folder, endpoint)} The download is tried again after a restart of Forge, or when you press the refresh button of the Prompt Expansion panel.")

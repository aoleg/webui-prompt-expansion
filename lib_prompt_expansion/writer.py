"""One writing session with the text encoder: load it, hold the output head, answer requests in batched passes."""

import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import torch
from backend import memory_management

from . import int8kernel, lean
from .adapters import Adapter, plain
from .generator import Head, encoder_device, execution_dtype, generate_batch
from .sampling import SamplingOptions


@dataclass(frozen=True)
class WriteOptions:
    max_new_tokens: int = 512
    thinking: bool = False
    sampling: SamplingOptions = SamplingOptions()


@dataclass
class Written:
    text: str  # the answer without the reasoning block; empty when the reasoning never finished
    raw: str  # everything the model wrote
    finish: str  # stop | length | interrupted | loop
    tokens: int
    seconds: float  # of the pass this text was written in
    replayed: bool = False  # the pass ran from a recorded step


BEGUN_MINIMUM = 12  # an answer that was begun with the request must add at least this many tokens


def split_reasoning(raw: str, thinking: bool) -> str:
    if "</think>" in raw:
        return raw.rpartition("</think>")[2].strip()
    if thinking or raw.lstrip().startswith("<think>"):
        return ""  # the token limit cut the reasoning off before any answer
    return raw.strip()


_said_lean: set = set()


def _say_lean(fits: bool, pictures: bool) -> None:
    """One console line per kind of lean loading (lean.py)."""
    key = (fits, pictures)
    if key in _said_lean:
        return
    _said_lean.add(key)
    kept = "its word table" if pictures else "its word table and vision tower"
    if fits:
        print(f"[Prompt Expansion] The text encoder does not fit on the GPU whole: {kept} stay in RAM while it writes, "
              "and its layers fit.")
    else:
        print(f"[Prompt Expansion] The text encoder does not fit on the GPU whole: {kept} stay in RAM while it writes, "
              "and still not all of its layers fit; writing is slower.")


class Writer:
    """Use as a context manager around all requests of one job: the head is built once and released at the end."""

    def __init__(self, adapter: Adapter, lora=None, pictures: bool = True):
        """lora: a magiclora.MagicLora to add to the language model for this session (Ideogram's Magic Prompt), or None.
        pictures: whether requests of this session may show pictures; without them a text encoder that does not fit
        on the GPU leaves its vision tower in RAM too (lean.py)."""
        self.adapter = adapter
        self.lora = lora
        self.pictures = pictures
        self._lean: Optional[lean.Lean] = None
        self.head: Optional[Head] = None
        self._mode = None
        self._kernel: Optional[list] = None  # the layers switched to the int8 kernel; None = not decided yet
        self._side = None  # the LoRA's side path while it is on
        self._seen: dict = {}  # vision.digest of a request's pictures -> what the vision tower made of them, this session

    def __enter__(self):
        # The whole session runs in inference mode, as Forge's own encode path does. Forge creates a model's
        # weights in inference mode; a script's process() hook runs outside it. Asking Forge to move the encoder
        # to the GPU from out there leaves the weights half-converted (they look like ordinary tensors but have
        # no version counter), and the first operation that takes a view of one fails with "Inference tensors do
        # not track version counter". Qwen3.5's 1-D convolution does that.
        self._mode = torch.inference_mode()
        self._mode.__enter__()
        try:
            if self.adapter.patcher is not None:
                memory_management.load_model_gpu(self.adapter.patcher)
                device = getattr(self.adapter.patcher, "load_device", None)
                self._lean = lean.Lean(self.adapter, self.pictures, device) if device is not None else None
                if self._lean is not None and self._lean.enter(memory_management.load_model_gpu):
                    _say_lean(self._lean.fits(), self.pictures)
            self.head = Head(self.adapter.transformer, self.adapter.tied, head_file=self.adapter.head_file)
        except BaseException:
            self._leave()
            raise
        return self

    def _leave(self):
        if self._mode is not None:
            mode, self._mode = self._mode, None
            mode.__exit__(None, None, None)

    def __exit__(self, *_):
        try:
            # the LoRA wraps the forward the kernel left, so it comes off first, putting the kernel's back
            if self._side is not None:
                side, self._side = self._side, None
                side.off()
        finally:
            if self._kernel:
                int8kernel.switch_off(self._kernel)
            self._kernel = None
            if self.head is not None:
                self.head.release()
                self.head = None
            self._seen = {}
            try:
                if self._lean is not None:
                    self._lean.leave()
            finally:
                self._lean = None
                self._leave()
        return False

    def write_many(
        self,
        system: Union[str, Sequence[str]],
        users: list[str],
        options: WriteOptions = WriteOptions(),
        seeds: Optional[list[int]] = None,
        rows_per_pass: int = 10,
        should_stop: Optional[Callable[[], bool]] = None,
        on_progress: Optional[Callable[[int, int, int], None]] = None,
        starts: Optional[list[str]] = None,
        replay: bool = True,
        int8_kernel: bool = True,
        stop_on_loop: bool = True,
        variety=None,
        groups: Optional[list] = None,
        pictures: Optional[list] = None,
    ) -> list[Written]:
        """One answer per request, in passes of at most `rows_per_pass` requests. Request i is sampled with seeds[i].

        system: one instruction for all requests, or one per request.

        starts: for each request, the first words of its answer. They are put where the encoder's answer begins, so
        that it continues them (word for word, with nothing to obey or to forget); the returned text includes them.
        Not used while the encoder reasons first: its answer then begins with the reasoning.

        replay: write from a recorded step (replay.py). int8_kernel: run an int8 ConvRot encoder's layers through
        the fused int8 kernel while writing (int8kernel.py); decided at the first request of the session.
        stop_on_loop: end a row that repeats a short stretch over and over (generator.LOOP_RULES). Off for JSON
        answers, whose lists repeat their shape legitimately; the token limit ends those instead.

        variety: a variety.Siblings, to steer each request away from what the requests of its group wrote before it
        (in earlier passes, earlier calls with the same Siblings, and earlier rows of its own pass); groups: one
        group per request (requests of the same prompt share one); a group that is the request's text (as substitute
        and magic give it) also keeps that text's digits from being steered. Every text written here is added to it.

        pictures: vision.Picture objects that every request shows before its text (Magic Prompt's edit call). They are
        encoded once per session by the encoder's vision tower, with the LoRA's vision part on; rows of one pass then
        have the same length (passes are made of requests of equal length), and starts and thinking are not used.

        on_progress(pass number, passes, tokens written in this pass) is called after every token step.
        After an interrupt the requests of later passes come back empty with finish "interrupted".
        """
        adapter = self.adapter
        seeds = list(seeds) if seeds is not None else list(range(len(users)))
        if len(seeds) != len(users):
            raise ValueError("one seed per request is needed")
        systems = [system] * len(users) if isinstance(system, str) else list(system)
        if len(systems) != len(users):
            raise ValueError("one instruction, or one per request, is needed")
        thinking = options.thinking and adapter.can_think
        rows_per_pass = max(1, int(rows_per_pass))
        steering = variety is not None and variety.strength > 0.0
        if steering and (groups is None or len(groups) != len(users)):
            raise ValueError("variety needs one group per request")
        if self._kernel is None:
            stack = getattr(adapter.transformer, "model", None)
            wanted = int8_kernel and getattr(stack, "layers", None) is not None
            self._kernel = int8kernel.switch_on(stack, execution_dtype(next(adapter.transformer.parameters()).device)) if wanted else []
        if self.lora is not None and self._side is None:
            # after the kernel, so that the LoRA's term is added to what the kernel computes; on the encoder's device
            # before any step is recorded (replay.py records the layers' forward as it is)
            device = next(adapter.transformer.parameters()).device
            self._side = self.lora.switch_on(adapter.transformer, device, execution_dtype(device))
        laid_out = None
        if pictures:
            from . import vision

            thinking, starts = False, None
            laid_out = [vision.layout(adapter, systems[row], users[row], pictures) for row in range(len(users))]
            seen = vision.digest(pictures)
            if seen not in self._seen:
                self._seen[seen] = vision.encode(adapter.transformer, pictures, self.lora)
            encoded = self._seen[seen]
            # a pass shares one Prefill: its rows have the same length (the pictures are the same, and come first)
            by_length: dict[int, list[int]] = {}
            for row, (ids, _) in enumerate(laid_out):
                by_length.setdefault(len(ids), []).append(row)
            passes = [rows[start : start + rows_per_pass] for rows in by_length.values() for start in range(0, len(rows), rows_per_pass)]
        else:
            passes = [list(range(start, min(start + rows_per_pass, len(users)))) for start in range(0, len(users), rows_per_pass)]
        written: list[Optional[Written]] = [None] * len(users)
        stopped = False
        for number, rows in enumerate(passes, start=1):
            if stopped or (should_stop is not None and should_stop()):
                stopped = True
                for row in rows:
                    written[row] = Written("", "", "interrupted", 0, 0.0)
                continue
            begun = ["" if thinking or starts is None else plain(starts[row]) for row in rows]
            if laid_out is not None:
                prompts = [laid_out[row][0] for row in rows]
                device = encoder_device(adapter.transformer)
                shown = vision.prefill(encoded, laid_out[rows[0]][1], len(prompts[0]), device, execution_dtype(device))
            else:
                prompts = [adapter.encode(adapter.prompt(systems[row], users[row], thinking) + start) for row, start in zip(rows, begun)]
                shown = None
            steer = {}
            if steering:
                from . import variety as siblings

                table = siblings.table_for(adapter.tokenizer, self.head.vocab_size)
                kept = [siblings.request_digits(adapter.encode, groups[row], table) for row in rows]
                steer["variety"] = siblings.PassVariety(variety.strength, table, [groups[row] for row in rows], [variety.before(groups[row]) for row in rows], kept)
            started = time.perf_counter()
            results = generate_batch(
                adapter.transformer,
                self.head,
                prompts,
                max_new_tokens=options.max_new_tokens,
                stop_ids=adapter.stop_ids,
                seeds=[seeds[row] for row in rows],
                pad_id=adapter.pad_id,
                sampling=options.sampling,
                should_stop=should_stop,
                on_token=(lambda count, number=number: on_progress(number, len(passes), count)) if on_progress is not None else None,
                min_new_tokens=BEGUN_MINIMUM if any(begun) else 0,
                replay=replay,
                stop_on_loop=stop_on_loop,
                **steer,
                **({"pictures": shown} if shown is not None else {}),
            )
            seconds = time.perf_counter() - started
            if steering:
                for row, result in zip(rows, results):
                    if result.finish != "interrupted":
                        variety.add(groups[row], result.marked)
            for row, result, start in zip(rows, results, begun):
                raw = start + adapter.decode(result.tokens)
                written[row] = Written(split_reasoning(raw, thinking), raw, result.finish, len(result.tokens), seconds, result.replayed)
            stopped = any(result.finish == "interrupted" for result in results)
        return written

    def write(self, system: str, user: str, options: WriteOptions = WriteOptions(), seed: int = 0, should_stop: Optional[Callable[[], bool]] = None, on_token: Optional[Callable[[int], None]] = None) -> Written:
        """One request, one answer."""
        progress = (lambda _number, _passes, count: on_token(count)) if on_token is not None else None
        return self.write_many(system, [user], options, [seed], should_stop=should_stop, on_progress=progress)[0]

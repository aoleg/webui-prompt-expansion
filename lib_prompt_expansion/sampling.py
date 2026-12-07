"""Next-token sampling: penalties, temperature, top k, min p, top p.

The set of filters and their order follow ComfyUI's text generation (comfy/text_encoders/llama.py, GPL-3.0).
Sampling runs on the CPU in float32 with its own generator, so a seed gives the same choice on every device
for the same logits.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class SamplingOptions:
    do_sample: bool = True
    temperature: float = 0.6
    top_k: int = 20  # 0 = no limit
    top_p: float = 0.8  # 1 = no limit
    min_p: float = 0.0  # 0 = off
    repetition_penalty: float = 1.05  # 1 = off
    presence_penalty: float = 0.0  # 0 = off

    def key(self) -> tuple:
        """What the result depends on. With sampling off only the penalties matter."""
        penalties = (self.repetition_penalty, self.presence_penalty)
        if not self.do_sample or self.temperature <= 0.0:
            return (False, *penalties)
        return (True, self.temperature, self.top_k, self.top_p, self.min_p, *penalties)


def describe(options: SamplingOptions) -> Optional[str]:
    """The infotext's word on the sampling when it is not the usual top k and top p: min p, with its temperature."""
    if not options.do_sample or options.temperature <= 0.0 or options.min_p <= 0.0:
        return None
    return f"min p {options.min_p:g}, temperature {options.temperature:g}"


class TokenSampler:
    """Picks one token id from a vector of logits. `history` holds the ids written so far."""

    def __init__(self, options: SamplingOptions, seed: int = 0):
        self.options = options
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed) % (2**63))

    def __call__(self, logits: torch.Tensor, history: list[int]) -> int:
        options = self.options
        logits = logits.detach().to(device="cpu", dtype=torch.float32).clone()
        if not torch.isfinite(logits).any():
            raise FloatingPointError("the text encoder produced no finite logits")
        logits = torch.nan_to_num(logits, nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)

        # Penalties apply to the text written so far only. The request is left out on purpose:
        # penalising its tokens would push the rewrite away from the user's own words.
        if history and (options.repetition_penalty != 1.0 or options.presence_penalty != 0.0):
            used = torch.tensor(sorted(set(history)), dtype=torch.long)
            values = logits[used]
            if options.repetition_penalty != 1.0:
                values = torch.where(values < 0, values * options.repetition_penalty, values / options.repetition_penalty)
            if options.presence_penalty != 0.0:
                values = values - options.presence_penalty
            logits[used] = values

        if self.greedy:
            return int(torch.argmax(logits))

        # Candidates in descending order. With top k set this is a short list, so the later filters cost nothing.
        if 0 < options.top_k < logits.numel():
            values, candidates = torch.topk(logits, options.top_k)
        else:
            values, candidates = torch.sort(logits, descending=True)
        return self.pick(values, candidates)

    @property
    def greedy(self) -> bool:
        return not self.options.do_sample or self.options.temperature <= 0.0

    def pick(self, values: torch.Tensor, candidates: torch.Tensor) -> int:
        """Sample among candidates whose logits `values` are in descending order (penalties and top k already applied)."""
        options = self.options
        values = values.to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(values[0])):
            raise FloatingPointError("the text encoder produced no finite logits")

        if options.temperature != 1.0:
            values = values / options.temperature

        if options.min_p > 0.0:
            probabilities = torch.softmax(values, dim=-1)
            values = values.masked_fill(probabilities < options.min_p * probabilities[0], -torch.inf)

        if options.top_p < 1.0:
            probabilities = torch.softmax(values, dim=-1)
            # drop a token when the ones before it already reach top_p; the most likely token always stays
            drop = (torch.cumsum(probabilities, dim=-1) - probabilities) >= options.top_p
            drop[0] = False
            values = values.masked_fill(drop, -torch.inf)

        choice = torch.multinomial(torch.softmax(values, dim=-1), num_samples=1, generator=self.generator)
        return int(candidates[choice])


MIN_P_CAP = 256  # with min p and no top k, the device hands this many candidates to the CPU (more when they all pass)


class BatchSampler:
    """One TokenSampler per row of a batched pass, with the heavy part done once for all rows on the device.

    Penalties and the candidate selection (top k) run on the device for the whole batch; only the short candidate
    lists go to the CPU, where each row samples with its own seeded generator. For one row this picks the same
    token as TokenSampler.

    variety (variety.PassVariety): steer each row away from the words its siblings wrote (see variety.py). Siblings
    of earlier passes come in `variety.carried`; siblings earlier in this pass count with what they have written so
    far, and within one step the rows pick in order, each seeing the picks of the rows before it. `prompts` (each
    row's prompt ids) is needed with it: a row's own prompt tokens are never steered.
    """

    def __init__(self, options: SamplingOptions, seeds: list[int], vocab_size: int, device, variety=None, prompts: Optional[list[list[int]]] = None):
        self.options = options
        self.rows = [TokenSampler(options, seed) for seed in seeds]
        self.penalised = options.repetition_penalty != 1.0 or options.presence_penalty != 0.0
        # which tokens each row has written so far (the request is left out on purpose, see TokenSampler)
        self.used = torch.zeros((len(seeds), vocab_size), dtype=torch.bool, device=device) if self.penalised else None
        self.variety = variety if variety is not None and variety.strength > 0.0 else None
        if self.variety is not None:
            self._open_variety(len(seeds), vocab_size, device, prompts)

    def _open_variety(self, rows: int, vocab_size: int, device, prompts):
        from . import variety as steer

        spec = self.variety
        if len(spec.groups) != rows or len(spec.carried) != rows or prompts is None or len(prompts) != rows:
            raise ValueError("variety needs one group, one carried count and one prompt per row")
        if spec.table.size != vocab_size:
            raise ValueError(f"the variety table has {spec.table.size} tokens, the vocabulary {vocab_size}")
        self.scale = spec.strength * steer.LOGITS
        self.word, self.digit = spec.table.on(device)
        self.word_cpu, self.digit_cpu = spec.table.word, spec.table.digit
        # a row's own prompt: its word starts are never steered; of its digits only the request's own (spec.keep)
        keep = spec.keep if spec.keep is not None else [set()] * rows
        if len(keep) != rows:
            raise ValueError("variety needs one set of kept digits per row")
        digits = self.digit_cpu
        self.own_sets = [{token for token in prompt if not (token < digits.numel() and bool(digits[token]))} | set(kept) for prompt, kept in zip(prompts, keep)]
        self.own = torch.zeros((rows, vocab_size), dtype=torch.bool, device=device)
        for row, own in enumerate(self.own_sets):
            if own:
                self.own[row, torch.tensor(sorted(own), dtype=torch.long, device=device)] = True
        self.prev_digit = [bool(prompt) and bool(self.digit_cpu[prompt[-1]]) for prompt in prompts]
        self.marked: list[set] = [set() for _ in range(rows)]  # what each row has written that steers its siblings
        self.wrote = torch.zeros((rows, vocab_size), dtype=torch.bool, device=device)
        # earlier[r]: the rows of this pass before r in its group
        self.earlier = [[other for other in range(row) if spec.groups[other] == spec.groups[row]] for row in range(rows)]
        self.margin = max(len(before) for before in self.earlier)
        before = torch.zeros((rows, rows), dtype=torch.float32)
        for row, others in enumerate(self.earlier):
            for other in others:
                before[row, other] = 1.0
        self.before = before.to(device) if self.margin else None
        carried = torch.zeros((rows, vocab_size), dtype=torch.float32)
        for row, counts in enumerate(spec.carried):
            if counts:
                ids = torch.tensor(list(counts.keys()), dtype=torch.long)
                carried[row, ids] = torch.tensor(list(counts.values()), dtype=torch.float32)
        self.carried = carried.to(device) if bool(carried.any()) else None

    def _steers(self, row: int, token: int) -> bool:
        """Whether `token`, written now by `row`, is one its siblings are steered away from."""
        if token in self.own_sets[row] or token >= self.word_cpu.numel():
            return False
        return bool(self.word_cpu[token]) or (bool(self.digit_cpu[token]) and not self.prev_digit[row])

    def record(self, tokens: list[int], active: list[bool]):
        """Note the token each active row has just written."""
        rows = [row for row, on in enumerate(active) if on]
        if self.used is not None and rows:
            self.used[rows, [tokens[row] for row in rows]] = True
        if self.variety is not None:
            for row in rows:
                token = tokens[row]
                if token not in self.marked[row] and self._steers(row, token):
                    self.marked[row].add(token)
                    self.wrote[row, token] = True
                self.prev_digit[row] = token < self.digit_cpu.numel() and bool(self.digit_cpu[token])

    def _steer(self, logits: torch.Tensor):
        """Take the siblings' penalty off the logits. Returns (logits, counts, steerable) for the in-step picks."""
        counts = self.carried if self.carried is not None else torch.zeros_like(logits)
        if self.before is not None:
            counts = counts + self.before @ self.wrote.float()
        prev = torch.tensor(self.prev_digit, dtype=torch.bool, device=logits.device).unsqueeze(1)
        steerable = (self.word.unsqueeze(0) | (self.digit.unsqueeze(0) & ~prev)) & ~self.own
        from .variety import curve

        return logits - self.scale * curve(counts) * steerable, counts, steerable

    def _count(self, size: int) -> int:
        """How many candidates the device hands to the CPU per row."""
        options = self.options
        if self.rows[0].greedy:
            base = 1
        elif 0 < options.top_k < size:
            base = options.top_k
        elif options.min_p > 0.0 and options.top_p >= 1.0:
            base = MIN_P_CAP
        else:
            base = size
        return min(base, size)

    def __call__(self, logits: torch.Tensor, active: list[bool]) -> list[int]:
        """logits: (rows, vocabulary). Returns one token per row; the value for an inactive row is meaningless."""
        options = self.options
        logits = torch.nan_to_num(logits.detach().float(), nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
        if self.used is not None:
            logits = logits.to(self.used.device)
            penalised = logits
            if options.repetition_penalty != 1.0:
                penalised = torch.where(logits < 0, logits * options.repetition_penalty, logits / options.repetition_penalty)
            if options.presence_penalty != 0.0:
                penalised = penalised - options.presence_penalty
            logits = torch.where(self.used, penalised, logits)

        if self.variety is not None:
            return self._steered(logits, active)

        if self.rows[0].greedy:
            values, tokens = logits.max(dim=-1)
            if not bool(torch.isfinite(values).all()):
                raise FloatingPointError("the text encoder produced no finite logits")
            return tokens.tolist()

        size = logits.shape[-1]
        count = self._count(size)
        values, candidates = torch.topk(logits, count, dim=-1)
        if count < size and self._past_cap(values, 0):
            values, candidates = torch.topk(logits, size, dim=-1)
        values, candidates = values.cpu(), candidates.cpu()
        return [self.rows[row].pick(values[row], candidates[row]) if on else 0 for row, on in enumerate(active)]

    def _past_cap(self, values: torch.Tensor, top: int) -> bool:
        """Whether min p might keep a token past the capped candidate list: its last candidate still passes against
        the candidate at `top`."""
        options = self.options
        if options.top_k > 0 or options.min_p <= 0.0:
            return False
        temperature = options.temperature if options.temperature > 0.0 else 1.0
        best = values[:, min(top, values.shape[-1] - 1)]
        gap = (values[:, -1] - best) / temperature
        return bool((torch.isfinite(best) & (gap >= math.log(options.min_p))).any())

    def _steered(self, logits: torch.Tensor, active: list[bool]) -> list[int]:
        from . import variety as steer

        logits, counts, steerable = self._steer(logits)
        size = logits.shape[-1]
        base = self._count(size)
        count = min(size, base + self.margin)
        values, candidates = torch.topk(logits, count, dim=-1)
        capped = count < size and base == MIN_P_CAP and not (0 < self.options.top_k < size)
        # the list holds every token min p keeps before the in-step picks; a token that would pass only because a
        # sibling's pick in this very step lowered the top one stays out (exact for the first row of a group)
        if capped and self._past_cap(values, 0):
            base = count = size
            values, candidates = torch.topk(logits, count, dim=-1)
        # top k keeps its k after the in-step picks; min p's capped list keeps all of it, min p filters it
        keep = count if capped else base
        if not bool(torch.isfinite(values[:, 0]).all()):
            raise FloatingPointError("the text encoder produced no finite logits")
        near = counts.gather(1, candidates).long().cpu()
        allowed = steerable.gather(1, candidates).cpu()
        values, candidates = values.cpu(), candidates.cpu()

        picks = [0] * len(active)
        fresh: dict[int, int] = {}  # row -> the token it picked in this step that steers its later siblings
        for row, on in enumerate(active):
            if not on:
                continue
            row_values, row_candidates = values[row], candidates[row]
            bumps: dict[int, int] = {}
            for other in self.earlier[row]:
                token = fresh.get(other)
                if token is not None:
                    bumps[token] = bumps.get(token, 0) + 1
            if bumps:
                row_values = row_values.clone()
                ids = row_candidates.tolist()
                for token, more in bumps.items():
                    if token in ids:
                        at = ids.index(token)
                        if bool(allowed[row, at]):
                            row_values[at] -= self.scale * steer.step(int(near[row, at]), more)
                row_values, order = torch.sort(row_values, descending=True, stable=True)
                row_candidates = row_candidates[order]
            row_values, row_candidates = row_values[:keep], row_candidates[:keep]
            sampler = self.rows[row]
            token = int(row_candidates[0]) if sampler.greedy else sampler.pick(row_values, row_candidates)
            picks[row] = token
            if token not in self.marked[row] and self._steers(row, token):
                fresh[row] = token
        return picks

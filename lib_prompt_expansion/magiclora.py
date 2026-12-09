"""Ideogram 4.6's magic-prompt LoRA on the writer: recognised by its tensors, loaded once, added for a writing session.

Ideogram 4 reads a structured JSON caption. Ideogram 4.6 dev comes with a LoRA for Qwen3-VL 8B, the text encoder the
image model loads anyway, that turns a short request into that caption: Ideogram 4.6's magic-prompt LoRA. Its weights
are Ideogram's, under the Ideogram 4.6 Non-Commercial licence; this extension ships none of them and reads the user's
copy (put into a LoRA folder by hand, or downloaded on first use by magicfetch.py).

The system prompts the LoRA was trained with are Ideogram's too. Their text comes with the extension, as ComfyUI
publishes it under the GPL-3.0 (ideogram/system_prompts.json, see NOTICE). They are used when the LoRA file brings
none: a single file, such as the one of Ideogram's ComfyUI release, carries only the tensors. Prompts in the file's
metadata or in a system_prompts.json beside it come first. The trained sampling values are the constants in TRAINED.

Two forms are read:
- Ideogram's adapter folder as shipped: `adapter_model.safetensors` (PEFT, fp32) with `adapter_config.json`,
  `system_prompts.json` and `generation_config.json` beside it;
- one file made by `python -m lib_prompt_expansion.magiclora` (convert() below): the same tensors in fp16 under
  the same names, with the three JSON files in its metadata.
Key names are read loosely, so that a file converted elsewhere is recognised as well: any prefix in front of
`layers.N.<part>`, dots or underscores between the parts, `lora_A` / `lora_B` or `lora_down` / `lora_up`, and the
scale from the configuration, from the metadata or from per-layer `alpha` tensors.

The LoRA is never merged into the encoder's weights. For each of the 252 adapted linears of the language model the
writing session adds the low-rank term next to the layer's own forward, whatever that forward is at the time (Forge's
cast path, a scaled fp8 layer, the int8 kernel of int8kernel.py, Forge's own patched LoRA path), and takes it away
when the session ends, so the conditioning that follows is computed by the untouched layers:

    y = layer(x) + (x @ A^T) @ (scale * B)^T

The fused form: the scale is folded into B once; q, k and v read the same input, as gate and up do, so their A
matrices are stacked and multiplied once; the product with B and the addition to the layer's output are one call
(addmm_ on the output, accumulated in fp32 inside the GEMM). Eleven kernels per layer instead of twenty-eight; on
an RTX 5090 with the int8 kernel the LoRA then costs 13 % per token step instead of 20 %.
"""

import json
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Optional

FORMAT = "ideogram4-magic-prompt-lora"  # the metadata marker of a converted file
FORMAT_VERSION = "1"
CONVERTED_NAME = "ideogram4_magic_prompt_lora_fp16.safetensors"
LABEL = "Ideogram 4.6's magic-prompt LoRA"
BUNDLED = "bundled"  # MagicFile.prompts_from when the system prompts are the ones that come with the extension
BUNDLED_PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ideogram", "system_prompts.json")

LAYERS = 36
# the adapted linears of one layer of Qwen3-VL 8B's language model: (out, in)
PARTS = {
    "self_attn.q_proj": (4096, 4096),
    "self_attn.k_proj": (1024, 4096),
    "self_attn.v_proj": (1024, 4096),
    "self_attn.o_proj": (4096, 4096),
    "mlp.gate_proj": (12288, 4096),
    "mlp.up_proj": (12288, 4096),
    "mlp.down_proj": (4096, 12288),
}
# linears that read the same input: their A matrices are multiplied as one
GROUPS = {"self_attn.q_proj": "qkv", "self_attn.k_proj": "qkv", "self_attn.v_proj": "qkv", "mlp.gate_proj": "gate_up", "mlp.up_proj": "gate_up", "self_attn.o_proj": "o", "mlp.down_proj": "down"}
ORDER = list(PARTS)

SYSTEM_KEYS = ("text_to_image_brief", "text_to_image_caption", "image_to_image")
TRAINED = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.0}  # generation_config.json as shipped
# adapter settings the side path does not implement; a LoRA trained with one of them is refused
UNSUPPORTED = (("use_dora", "DoRA"), ("use_rslora", "rsLoRA"), ("fan_in_fan_out", "fan_in_fan_out"))

ADAPTER_CONFIG, SYSTEM_PROMPTS, GENERATION_CONFIG = "adapter_config.json", "system_prompts.json", "generation_config.json"
BESIDE_LIMIT = 1_000_000  # a JSON file beside the adapter larger than this is not read

# layers.N.<attention or mlp part>.<lora name>[.default].weight, with dots or underscores between the parts
_PAIR = re.compile(r"(?:^|[._])layers[._](\d+)[._](self_attn|mlp)[._](q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)[._](lora_A|lora_B|lora_down|lora_up)(?:[._]default)?[._]weight$")
_ALPHA = re.compile(r"(?:^|[._])layers[._](\d+)[._](self_attn|mlp)[._](q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)[._]alpha$")
_VISION = re.compile(r"(?:^|[._])(?:visual|vision_tower|vision_model)[._]")
_DOWN = {"lora_A": "A", "lora_down": "A", "lora_B": "B", "lora_up": "B"}
# the vision tower's tensors, by their module path below `visual` (dotted names only, as PEFT and ComfyUI write them):
# blocks.N.attn.qkv, blocks.N.attn.proj, blocks.N.mlp.linear_fc1/2, merger.linear_fc1/2, deepstack_merger_list.N.linear_fc1/2
_VISION_PAIR = re.compile(r"(?:^|\.)visual\.([\w.]+?)\.(lora_A|lora_B|lora_down|lora_up)(?:\.default)?\.weight$")
_VISION_ALPHA = re.compile(r"(?:^|\.)visual\.([\w.]+?)\.alpha$")


class MagicLoraError(Exception):
    """The file cannot be used as Ideogram 4.6's magic-prompt LoRA; the message says why."""


def _part(attention_or_mlp: str, name: str) -> str:
    return f"{attention_or_mlp}.{name}"


def _key_of(key: str) -> Optional[tuple]:
    """(layer, part, "A" | "B") of a language-model LoRA tensor, or None."""
    if _VISION.search(key):
        return None
    match = _PAIR.search(key)
    if match is None:
        return None
    return int(match.group(1)), _part(match.group(2), match.group(3)), _DOWN[match.group(4)]


def _alpha_of(key: str) -> Optional[tuple]:
    if _VISION.search(key):
        return None
    match = _ALPHA.search(key)
    return (int(match.group(1)), _part(match.group(2), match.group(3))) if match else None


# --- what a header says -------------------------------------------------------------------------------------------


def header_facts(tensors: dict, metadata: Optional[dict] = None) -> Optional[dict]:
    """What a .safetensors header says about the file as a Magic Prompt LoRA, or None for a file that holds no LoRA
    of a Qwen-style language model. Plain JSON, so that it can be remembered (writers.py keeps it with a file's
    other facts). tensors: name to {"shape": [...]}."""
    found: dict[tuple, list] = {}
    alphas = 0
    vision = 0
    for key, entry in tensors.items():
        if not isinstance(entry, dict):
            continue
        where = _key_of(key)
        if where is None:
            if _alpha_of(key) is not None:
                alphas += 1
            elif _VISION.search(key) and ("lora" in key):
                vision += 1
            continue
        found[where] = list(entry.get("shape") or [])
    if not found:
        return None
    metadata = metadata or {}
    facts = {
        "pairs": 0, "rank": None, "problem": "", "brief": "", "alpha_tensors": alphas > 0, "vision": vision > 0,
        "metadata": {name: bool(metadata.get(name)) for name in ("adapter_config", "system_prompts", "generation_config")},
        "converted": metadata.get("format_name") == FORMAT,
    }
    layers = {layer for layer, _, _ in found}
    widths = {shape[1] for (layer, part, side), shape in found.items() if side == "A" and len(shape) == 2 and part != "mlp.down_proj"}
    if widths and 4096 not in widths:
        width = sorted(widths)[0]
        facts["problem"] = f"is a LoRA of another model: its layers are {width} wide, Qwen3-VL 8B's are 4096"
        facts["brief"] = "a LoRA of another model"
        return facts
    if max(layers) >= LAYERS:
        facts["problem"] = f"is a LoRA of another model: it has {max(layers) + 1} layers, Qwen3-VL 8B has {LAYERS}"
        facts["brief"] = "a LoRA of another model"
        return facts
    ranks = set()
    missing = 0
    for layer in range(LAYERS):
        for part, (out_features, in_features) in PARTS.items():
            a, b = found.get((layer, part, "A")), found.get((layer, part, "B"))
            if a is None or b is None:
                missing += 1
                continue
            if len(a) != 2 or len(b) != 2 or a[1] != in_features or b[0] != out_features or a[0] != b[1]:
                facts["problem"] = f"does not fit Qwen3-VL 8B: layer {layer}'s {part.split('.')[1]} has the shapes {a} and {b}"
                facts["brief"] = "a LoRA of another shape"
                return facts
            ranks.add(a[0])
            facts["pairs"] += 1
    if missing:
        facts["problem"] = f"is not a whole magic-prompt LoRA: {missing} of the {LAYERS * len(PARTS)} adapted layers of the language model are missing"
        facts["brief"] = "a partial LoRA"
        return facts
    if len(ranks) != 1:
        facts["problem"] = f"has layers of different ranks ({', '.join(str(r) for r in sorted(ranks))}), which Ideogram 4.6's magic-prompt LoRA does not"
        facts["brief"] = "a LoRA of mixed ranks"
        return facts
    facts["rank"] = ranks.pop()
    return facts


def read_header(path: str) -> tuple[dict, dict]:
    """(tensors, metadata) of a .safetensors file. Only the header is read."""
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        if size > 100_000_000:
            raise ValueError("not a safetensors header")
        header = json.loads(handle.read(size))
    metadata = header.pop("__metadata__", None) or {}
    return header, metadata


# --- the files around it --------------------------------------------------------------------------------------------


def _read_json(path: str) -> Optional[Any]:
    try:
        if os.path.getsize(path) > BESIDE_LIMIT:
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _prompts_ok(prompts: Any) -> bool:
    return isinstance(prompts, dict) and all(isinstance(prompts.get(key), dict) and isinstance(prompts[key].get("text"), str) and prompts[key]["text"].strip() for key in SYSTEM_KEYS)


_bundled: Optional[dict] = None


def bundled_prompts() -> Optional[dict]:
    """Ideogram's system prompts as they come with the extension (read once), or None when the file is missing."""
    global _bundled
    if _bundled is None:
        document = _read_json(BUNDLED_PROMPTS)
        _bundled = document if _prompts_ok(document) else {}
    return _bundled or None


def _beside(path: str, name: str, metadata: dict, key: str, accept=None) -> tuple[Optional[Any], str]:
    """A JSON document for the adapter: from the file's metadata, else the file of that name beside it, else (when
    `accept` is given) any JSON file beside it that `accept` takes. Returns (document, where it came from)."""
    text = metadata.get(key)
    if text:
        try:
            return json.loads(text), "metadata"
        except ValueError:
            pass
    folder = os.path.dirname(os.path.abspath(path))
    named = os.path.join(folder, name)
    if os.path.isfile(named):
        document = _read_json(named)
        if document is not None and (accept is None or accept(document)):
            return document, named
    if accept is not None:
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            names = []
        for other in names:
            if other.lower().endswith(".json") and other != name:
                document = _read_json(os.path.join(folder, other))
                if document is not None and accept(document):
                    return document, os.path.join(folder, other)
    return None, ""


def _config_problem(config: dict) -> str:
    for key, name in UNSUPPORTED:
        if config.get(key):
            return f"was trained with {name}, which the extension does not apply"
    if str(config.get("bias") or "none") != "none":
        return "has bias terms, which the extension does not apply"
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        return "has a rank or alpha pattern per layer, which the extension does not apply"
    base = str(config.get("base_model_name_or_path") or "")
    if base and "vl" not in base.lower():
        return f"was trained on {base.rsplit('/', 1)[-1]}, not on Qwen3-VL 8B"
    return ""


@dataclass(frozen=True)
class MagicFile:
    """A Magic Prompt LoRA as its header and the files around it show it."""

    path: str
    rank: Optional[int] = None
    alpha: Optional[float] = None  # None: read from the per-layer alpha tensors when loaded
    problem: str = ""  # why it cannot be used, as the rest of a sentence that begins with its name
    brief: str = ""
    converted: bool = False  # made by convert()
    vision: bool = False  # it also adapts the vision tower (needed for edits)
    prompts_from: str = ""
    sampling: dict = field(default_factory=lambda: dict(TRAINED))
    sampling_from: str = ""  # empty: the trained values, no generation_config.json was found

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def refusal(self) -> str:
        return f"{self.name} {self.problem}"

    @property
    def scale(self) -> Optional[float]:
        return None if self.alpha is None or not self.rank else self.alpha / self.rank


def describe(path: str, facts: dict, metadata_reader=None) -> MagicFile:
    """The MagicFile of a file whose header gave `facts` (header_facts); the JSON files are read now."""
    metadata = {}
    if any(facts.get("metadata", {}).values()) and metadata_reader is not None:
        metadata = metadata_reader(path)
    if facts.get("problem"):
        return MagicFile(path, facts.get("rank"), problem=facts["problem"], brief=facts.get("brief", ""), converted=bool(facts.get("converted")), vision=bool(facts.get("vision")))
    rank = int(facts["rank"])
    config, _ = _beside(path, ADAPTER_CONFIG, metadata, "adapter_config")
    alpha = None
    if isinstance(config, dict):
        problem = _config_problem(config)
        if problem:
            return MagicFile(path, rank, problem=problem, brief="an adapter of another kind")
        if config.get("r") not in (None, rank):
            return MagicFile(path, rank, problem=f"has rank {rank} in its tensors and {config.get('r')} in {ADAPTER_CONFIG}", brief="an adapter that contradicts itself")
        if isinstance(config.get("lora_alpha"), (int, float)):
            alpha = float(config["lora_alpha"])
    if alpha is None and not facts.get("alpha_tensors"):
        return MagicFile(path, rank, problem=f"says nothing of its scale: no {ADAPTER_CONFIG} beside it, no alpha in its metadata or tensors", brief="a LoRA without its alpha")
    prompts, prompts_from = _beside(path, SYSTEM_PROMPTS, metadata, "system_prompts", accept=_prompts_ok)
    if not _prompts_ok(prompts):
        prompts, prompts_from = bundled_prompts(), BUNDLED
    if not _prompts_ok(prompts):
        return MagicFile(path, rank, alpha, problem=f"has no system prompts: its {SYSTEM_PROMPTS} is missing, and so is the extension's own copy (the LoRA was trained with Ideogram's words and no others)", brief="a LoRA without its system prompts")
    generation, sampling_from = _beside(path, GENERATION_CONFIG, metadata, "generation_config")
    sampling = dict(TRAINED)
    if isinstance(generation, dict):
        for key in TRAINED:
            if isinstance(generation.get(key), (int, float)):
                sampling[key] = generation[key]
    return MagicFile(path, rank, alpha, converted=bool(facts.get("converted")), vision=bool(facts.get("vision")), prompts_from=prompts_from, sampling=sampling, sampling_from=sampling_from if isinstance(generation, dict) else "")


def _metadata(path: str) -> dict:
    return read_header(path)[1]


def look(path: str) -> Optional[MagicFile]:
    """What a file is as a Magic Prompt LoRA; None for a file that holds no LoRA of this kind of model. Headers only,
    each file's once (remembered with the writer files' facts, writers.py); the JSON files beside it are read now."""
    from . import writers

    entry = writers._known(path)
    facts = entry.get("magic") if entry else None
    if not facts:
        return None
    return describe(str(path), facts, _metadata)


def files(paths) -> tuple[list[MagicFile], list[MagicFile]]:
    """(the Magic Prompt LoRAs among `paths` that can be used, those that cannot, each with its reason), by name."""
    from . import writers

    usable, refused, seen = [], [], set()
    for path in paths:
        if not path or not str(path).lower().endswith((".safetensors", ".sft")):
            continue
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        found = look(path)
        if found is not None:
            (refused if found.problem else usable).append(found)
    writers.flush()
    order = lambda item: item.name.lower()  # noqa: E731
    return sorted(usable, key=order), sorted(refused, key=order)


def lora_folders() -> list[str]:
    """Forge's LoRA folders: `--lora-dir` (models/Lora by default) and every `--lora-dirs`."""
    try:
        from modules import shared

        options = shared.cmd_opts
        folders = [getattr(options, "lora_dir", None), *(getattr(options, "lora_dirs", None) or [])]
    except Exception:  # noqa: BLE001 - outside Forge there is nothing to look at
        return []
    return [str(folder) for folder in folders if folder]


def folder_files(folders) -> list[str]:
    """The .safetensors files in these folders and their subfolders."""
    found = []
    for folder in folders:
        for root, dirs, names in os.walk(folder, followlinks=True):
            dirs.sort()
            found += [os.path.join(root, name) for name in sorted(names) if name.lower().endswith((".safetensors", ".sft"))]
    return found


MAGIC_CHOICE = "Magic Prompt (Ideogram 4.6): "  # the beginning of every Magic Prompt entry in the writer list
OLD_CHOICE = "Magic Prompt (Ideogram 4): "  # the same before version 1.0.0, as a remembered choice or an API call may name it


def offered(folders=None) -> tuple[dict, list]:
    """({name in the writer list: MagicFile} of the usable Magic Prompt LoRAs in Forge's LoRA folders, the ones that
    cannot be used). An entry is named by the file's path below its LoRA folder, so two of Ideogram's folders, both
    with an adapter_model.safetensors, stay apart. Headers only, each file's once."""
    folders = [folder for folder in (lora_folders() if folders is None else folders) if folder and os.path.isdir(folder)]
    paths = folder_files(folders)
    usable, refused = files(paths)
    roots = sorted((os.path.abspath(folder) for folder in folders), key=len, reverse=True)
    listed = []
    for found in usable:
        where = os.path.abspath(found.path)
        root = next((root for root in roots if os.path.normcase(where).startswith(os.path.normcase(root) + os.sep)), None)
        listed.append((os.path.relpath(where, root).replace(os.sep, "/") if root else found.name, found))
    choices: dict[str, MagicFile] = {}
    for shown, found in sorted(listed, key=lambda item: item[0].lower()):  # stable: an equal name keeps its folder's order
        name, number = MAGIC_CHOICE + shown, 2
        while name in choices:
            name, number = f"{MAGIC_CHOICE}{shown} ({number})", number + 1
        choices[name] = found
    return choices, refused


def beside_heads(path: str, vocab: int = 151936, hidden: int = 4096) -> list[str]:
    """The files beside the adapter that hold an output head of Qwen3-VL 8B's size (Ideogram ships the model's own
    head as lm_head.safetensors, for its own encoder file, which has none)."""
    from .headfile import head_shape

    folder = os.path.dirname(os.path.abspath(path))
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [os.path.join(folder, name) for name in names if name.lower().endswith(".safetensors") and head_shape(os.path.join(folder, name)) == [vocab, hidden]]


# --- loading --------------------------------------------------------------------------------------------------------


class MagicLora:
    """The language-model part of the LoRA in memory (fp16 on the CPU), with its system prompts and sampling."""

    def __init__(self, pairs: dict, scale: float, prompts: dict, sampling: Optional[dict] = None, path: str = "", rank: int = 0, vision: Optional[dict] = None, vision_scale: Optional[float] = None):
        self.pairs = pairs  # (layer, part) -> (A [r, in], B [out, r]), fp16 on the CPU
        self.scale = float(scale)
        self.vision = dict(vision or {})  # module path below `visual` -> (A, B), fp16 on the CPU; empty: none in the file
        self.vision_scale = float(scale if vision_scale is None else vision_scale)
        self.prompts = prompts
        self.sampling = dict(sampling or TRAINED)
        self.path = path
        self.rank = rank or next(iter(pairs.values()))[0].shape[0]

    @property
    def name(self) -> str:
        return os.path.basename(self.path) if self.path else LABEL

    def system(self, key: str) -> str:
        return self.prompts[key]["text"]

    def sampling_options(self, do_sample: bool = True):
        from .sampling import SamplingOptions

        s = self.sampling
        return SamplingOptions(do_sample=do_sample, temperature=float(s["temperature"]), top_k=int(s["top_k"]), top_p=float(s["top_p"]), min_p=0.0, repetition_penalty=float(s["repetition_penalty"]), presence_penalty=0.0)

    def switch_on(self, transformer, device=None, dtype=None) -> "SidePath":
        """Add the LoRA to the encoder's language model for a writing session. Call off() on the result."""
        import torch

        stack = getattr(transformer, "model", transformer)
        if device is None:
            device = next(transformer.parameters()).device
        if dtype is None:
            from .generator import execution_dtype

            dtype = execution_dtype(device)
        side = SidePath(stack, self.pairs, self.scale, torch.device(device), dtype)
        side.on()
        return side

    def vision_on(self, visual) -> "VisionPath":
        """Add the LoRA's vision part to the encoder's vision tower while pictures are encoded. Call off() on the
        result. Raises MagicLoraError when a tensor names a layer the tower does not have, or does not fit it."""
        path = VisionPath(visual, self.vision, self.vision_scale)
        path.on()
        return path


_loaded: Optional[tuple] = None  # ((path, time, size), MagicLora): the one LoRA kept in memory


def _stamp(path: str) -> Optional[tuple]:
    try:
        return os.path.normcase(os.path.abspath(path)), os.path.getmtime(path), os.path.getsize(path)
    except (OSError, TypeError):
        return None


def load(path: str) -> MagicLora:
    """The LoRA of this file, read once per Forge session (kept while the file is unchanged). Raises MagicLoraError."""
    global _loaded
    stamp = _stamp(path)
    if stamp is None:
        raise MagicLoraError(f"{os.path.basename(str(path))} is no longer there")
    if _loaded is not None and _loaded[0] == stamp:
        return _loaded[1]
    found = look(path)
    if found is None:
        raise MagicLoraError(f"{os.path.basename(path)} is not Ideogram 4.6's magic-prompt LoRA")
    if found.problem:
        raise MagicLoraError(found.refusal())
    _loaded = None  # the old one goes before the new one is read
    lora = read(path, found)
    _loaded = (stamp, lora)
    return lora


def release() -> None:
    global _loaded
    _loaded = None


def read(path: str, found: MagicFile) -> MagicLora:
    """Read the language model's A and B matrices one tensor at a time, as fp16."""
    import torch
    from safetensors import safe_open

    pairs: dict[tuple, list] = {}
    alphas: dict[tuple, float] = {}
    vision: dict[str, list] = {}
    vision_alphas: dict[str, float] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            where = _key_of(key)
            if where is not None:
                layer, part, side = where
                pairs.setdefault((layer, part), [None, None])[0 if side == "A" else 1] = handle.get_tensor(key).to(torch.float16)
            elif (seen := _VISION_PAIR.search(key)) is not None:
                vision.setdefault(seen.group(1), [None, None])[0 if _DOWN[seen.group(2)] == "A" else 1] = handle.get_tensor(key).to(torch.float16)
            elif (seen := _VISION_ALPHA.search(key)) is not None:
                vision_alphas[seen.group(1)] = float(handle.get_tensor(key).float().reshape(-1)[0])
            elif found.alpha is None and (place := _alpha_of(key)) is not None:
                alphas[place] = float(handle.get_tensor(key).float().reshape(-1)[0])
    if found.alpha is not None:
        scale = found.alpha / found.rank
    else:
        values = set(alphas.values())
        if len(alphas) != len(pairs) or len(values) != 1:
            raise MagicLoraError(f"{found.name} has an alpha tensor for {len(alphas)} of its {len(pairs)} layers, or different alphas")
        scale = values.pop() / found.rank
    prompts, _ = _beside(path, SYSTEM_PROMPTS, _metadata(path), "system_prompts", accept=_prompts_ok)
    if not _prompts_ok(prompts):
        prompts = bundled_prompts()
    # the vision part: only whole pairs; one scale, from the configuration or the vision tower's own alpha tensors
    vision = {place: (a, b) for place, (a, b) in vision.items() if a is not None and b is not None}
    vision_scale = scale
    if vision and found.alpha is None:
        values = set(vision_alphas.values())
        if len(values) == 1 and set(vision_alphas) >= set(vision):
            vision_scale = values.pop() / next(iter(vision.values()))[0].shape[0]
        else:
            vision = {}  # no scale to trust: the pictures are encoded without the LoRA (vision_note says so)
    return MagicLora({place: (a, b) for place, (a, b) in pairs.items()}, scale, prompts, found.sampling, path=str(path), rank=found.rank, vision=vision, vision_scale=vision_scale)


# --- the side path --------------------------------------------------------------------------------------------------


def _features(module) -> tuple:
    out_features = getattr(module, "out_features", None)
    in_features = getattr(module, "in_features", None)
    if out_features is None or in_features is None:
        shape = tuple(getattr(getattr(module, "weight", None), "shape", ()) or ())
        if len(shape) == 2:
            out_features, in_features = shape
    return out_features, in_features


class SidePath:
    """The LoRA's term added next to every adapted linear's own forward, for one writing session.

    on() puts the matrices on the device and wraps the layers; off() takes the wrappers away again, restores the
    forward each layer had before (the int8 kernel's, when that was on), and lets the matrices go.
    """

    def __init__(self, stack, pairs: dict, scale: float, device, dtype):
        import torch

        layers = getattr(stack, "layers", None)
        if layers is None:
            raise MagicLoraError("this encoder has no layer stack to add the LoRA to")
        targets = {}
        for (layer, part), (a, b) in pairs.items():
            if layer >= len(layers):
                raise MagicLoraError(f"the LoRA adapts layer {layer}, and this encoder has {len(layers)} layers: it is not a Qwen3-VL 8B")
            module = layers[layer].get_submodule(part)
            out_features, in_features = _features(module)
            if (out_features, in_features) != (b.shape[0], a.shape[1]):
                raise MagicLoraError(f"the LoRA does not fit this encoder: layer {layer}'s {part.split('.')[1]} is {out_features} x {in_features}, the LoRA's {b.shape[0]} x {a.shape[1]}")
            targets[(layer, part)] = (module, a, b)
        self.device, self.dtype = device, dtype
        self._targets = targets
        self._scale = float(scale)
        self._torch = torch
        self.saved: Optional[list] = None
        self.holders: list[dict] = []

    def on(self):
        if self.saved is not None:
            return
        torch = self._torch
        groups: dict[tuple, list] = {}
        for (layer, part) in self._targets:
            groups.setdefault((layer, GROUPS[part]), []).append(part)
        self.saved, self.holders = [], []
        try:
            for (layer, _), parts in groups.items():
                parts.sort(key=ORDER.index)
                members = [self._targets[(layer, part)] for part in parts]
                stacked = torch.cat([a.to(device=self.device, dtype=self.dtype) for _, a, _ in members], 0).contiguous()
                holder = {"x": None, "h": None}
                self.holders.append(holder)
                low = 0
                for index, (module, a, b) in enumerate(members):
                    high = low + a.shape[0]
                    bt = (b.to(device=self.device, dtype=torch.float32) * self._scale).to(self.dtype).t().contiguous()  # (rank, out)
                    had = module.__dict__.get("forward")
                    module.forward = _wrap(module, had, holder, index == 0, index == len(members) - 1, stacked, low, high, bt)
                    self.saved.append((module, had))
                    low = high
        except BaseException:
            self.off()
            raise

    def off(self):
        for module, had in reversed(self.saved or []):
            if had is None:
                module.__dict__.pop("forward", None)
            else:
                module.forward = had
        for holder in self.holders:
            holder["x"] = holder["h"] = None
        self.saved, self.holders = None, []

    @property
    def on_device(self) -> bool:
        return self.saved is not None


def _wrap(module, had, holder, first, last, stacked, low, high, bt):
    """The forward of one adapted linear: its own forward, then the LoRA's term added to the result."""
    import torch

    inner = had if had is not None else (lambda x, *args, **kwargs: type(module).forward(module, x, *args, **kwargs))
    rank = high - low

    def forward(x, *args, **kwargs):
        y = inner(x, *args, **kwargs)
        # the first linear of a group multiplies the stacked A matrices; the others take their slice when they get the
        # same input (q, k and v are called one after the other with the same tensor), else compute their own
        if first or holder["x"] is not x:
            h = torch.nn.functional.linear(x.to(stacked.dtype), stacked)
            holder["x"], holder["h"] = x, h
        h = holder["h"][..., low:high].reshape(-1, rank)
        if last:  # nothing of a group outlives its last linear: 144 groups x a prefill's input would fill the GPU
            holder["x"] = holder["h"] = None
        if y.dtype == bt.dtype and y.is_contiguous() and y.device == bt.device:
            y.view(-1, y.shape[-1]).addmm_(h, bt)
            return y
        return y + (h @ bt).view(*y.shape[:-1], bt.shape[1]).to(y.dtype)

    return forward


class VisionPath:
    """The LoRA's vision part on the vision tower, for the time pictures are encoded (once per writing session, so
    the plain form: each adapted linear's forward plus scale * B(A x), computed in fp32). off() restores the forwards."""

    def __init__(self, visual, pairs: dict, scale: float):
        self.targets = []
        for place, (a, b) in sorted(pairs.items()):
            try:
                module = visual.get_submodule(place)
            except AttributeError as problem:
                raise MagicLoraError(f"the LoRA adapts the vision tower's {place}, which this encoder does not have") from problem
            out_features, in_features = _features(module)
            if (out_features, in_features) != (b.shape[0], a.shape[1]):
                raise MagicLoraError(f"the LoRA does not fit this encoder's vision tower: {place} is {out_features} x {in_features}, the LoRA's {b.shape[0]} x {a.shape[1]}")
            self.targets.append((module, a, b))
        self.scale = float(scale)
        self.saved: Optional[list] = None

    def on(self):
        if self.saved is not None:
            return
        self.saved = []
        try:
            for module, a, b in self.targets:
                had = module.__dict__.get("forward")
                module.forward = _vision_wrap(module, had, a, b, self.scale)
                self.saved.append((module, had))
        except BaseException:
            self.off()
            raise

    def off(self):
        for module, had in reversed(self.saved or []):
            if had is None:
                module.__dict__.pop("forward", None)
            else:
                module.forward = had
        self.saved = None

    def __enter__(self):
        self.on()
        return self

    def __exit__(self, *_):
        self.off()
        return False


def _vision_wrap(module, had, a, b, scale):
    import torch

    inner = had if had is not None else (lambda x, *args, **kwargs: type(module).forward(module, x, *args, **kwargs))
    held: dict = {}

    def forward(x, *args, **kwargs):
        y = inner(x, *args, **kwargs)
        if held.get("device") != x.device:
            held["a"] = a.to(device=x.device, dtype=torch.float32)
            held["b"] = (b.to(device=x.device, dtype=torch.float32) * scale)
            held["device"] = x.device
        delta = torch.nn.functional.linear(torch.nn.functional.linear(x.float(), held["a"]), held["b"])
        return (y.float() + delta).to(y.dtype)

    return forward


# --- the converter --------------------------------------------------------------------------------------------------


def convert(folder: str, out: Optional[str] = None) -> str:
    """One fp16 file from Ideogram's adapter folder: every tensor (language model and vision tower) under its own
    name, rounded to fp16, and the three JSON files in the metadata. Returns the path written.

    fp16 rather than bf16: the LoRA's values are small (the largest is about 0.12), and fp16 keeps them about eight
    times closer to fp32 at the same size.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = os.path.join(folder, "adapter_model.safetensors") if os.path.isdir(folder) else folder
    folder = os.path.dirname(os.path.abspath(source))
    out = out or os.path.join(folder, CONVERTED_NAME)
    if os.path.abspath(out) == os.path.abspath(source):
        raise MagicLoraError("the converted file would overwrite the adapter")
    facts = header_facts(*read_header(source))
    if not facts or facts.get("problem"):
        raise MagicLoraError(f"{os.path.basename(source)} {facts['problem'] if facts else 'is not a LoRA of Qwen3-VL 8B'}")
    metadata = {"format": "pt", "format_name": FORMAT, "format_version": FORMAT_VERSION}
    for key, name in (("adapter_config", ADAPTER_CONFIG), ("system_prompts", SYSTEM_PROMPTS), ("generation_config", GENERATION_CONFIG)):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            json.loads(text)  # must be JSON
            metadata[key] = text
    if "system_prompts" not in metadata:
        raise MagicLoraError(f"{SYSTEM_PROMPTS} is missing beside {os.path.basename(source)}")
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key).to(torch.float16).contiguous()
    partial = out + ".partial"
    save_file(tensors, partial, metadata=metadata)
    os.replace(partial, out)
    return out


def main(arguments: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m lib_prompt_expansion.magiclora", description="Convert Ideogram 4.6's magic-prompt LoRA folder into one fp16 file with its system prompts and settings in the metadata.")
    parser.add_argument("folder", help="the adapter folder (adapter_model.safetensors, adapter_config.json, system_prompts.json, generation_config.json), or the adapter file in it")
    parser.add_argument("--out", help=f"the file to write (default: {CONVERTED_NAME} in the folder)")
    options = parser.parse_args(arguments)
    try:
        written = convert(options.folder, options.out)
    except (MagicLoraError, OSError, ValueError) as problem:
        print(f"Not converted: {problem}")
        return 1
    print(f"Written: {written} ({os.path.getsize(written) / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

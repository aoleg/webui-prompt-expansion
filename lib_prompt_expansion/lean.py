"""The text encoder on a small GPU: its word table looked up in RAM and, for a request without pictures, its vision
tower left there, so that their room holds layers instead.

Forge loads as much of a model as fits, biggest modules first, and keeps the rest in RAM, bringing it to the GPU at
every call. Writing calls the whole stack once per token, so a text encoder that does not fit writes several times
slower than one that does, and without the recorded step (replay.py), which needs every layer on the GPU. The two
biggest modules are the ones writing needs least: the word table (1.2 GB in Qwen3-VL 8B), of which a token reads one
row, and the vision tower (0.6 GB), which a request without pictures never calls. With both left in RAM the layers
of Qwen3-VL 8B fit on a GPU about 1.8 GB smaller in bf16, 1.2 GB with an int8 ConvRot file (its table is int8 too).

When the encoder does not fit (some of its layers stayed in RAM after Forge loaded it), the writer unloads it, puts a
stand-in without weights where the table was (rows are looked up in RAM and sent over), takes the vision tower out
when no pictures are coming, and has Forge load it again. When writing ends the encoder is unloaded once more and
everything is put back; the next generation loads it as usual. On a GPU where everything fits, nothing of this
happens.

Not used when the table is part of the output head (a tied head needs the whole table on the GPU anyway), or when a
LoRA that Forge applies patches the table or the vision tower (it has to stay where Forge patches it). The lookup in
RAM is the table's own module, so a quantized table (int8 ConvRot) is read the way Forge reads it.

The idea, a stand-in without parameters in the table's place, is eduardoabreu81's (ideogram-forge-neo, AGPL-3.0, its
magic_prompt.writing); the code was written here for this writer.
"""

from typing import Optional

import torch

TAG = "[Prompt Expansion]"


class TableInRam(torch.nn.Module):
    """Stands in for the word table while the writer works. It has no parameters, so Forge leaves the real table in
    RAM and gives its room to the layers; the rows a call needs are looked up there, by the table's own module (which
    knows how a quantized table is read), and sent to the GPU."""

    in_ram = True

    def __init__(self, real, device):
        super().__init__()
        object.__setattr__(self, "real", real)  # not a submodule: Forge must not see it, or move it
        self.compute_device = torch.device(device)

    @property
    def weight(self):
        return self.real.weight

    def forward(self, ids):
        return self.real(ids.to(self.real.weight.device)).to(self.compute_device)


def device_of(embedding) -> torch.device:
    """Where the writer computes: the stand-in's device, or the table's own (generator.encoder_device)."""
    return getattr(embedding, "compute_device", None) or embedding.weight.device


def parts(transformer):
    """(the module that holds the word table, the table, the module that holds the vision tower or None)."""
    stack = getattr(transformer, "model", None)
    table = getattr(stack, "embed_tokens", None)
    return stack, table, (transformer if getattr(transformer, "visual", None) is not None else None)


def all_on(module, device) -> bool:
    """Is every weight and buffer of the module on the device (the layers Forge left in RAM are not)?"""
    device = torch.device(device)
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor.device.type != device.type or (device.index is not None and tensor.device.index != device.index):
            return False
    return True


def unsuited(adapter) -> Optional[str]:
    """Why the lean loading cannot be used for this adapter, or None."""
    patcher = getattr(adapter, "patcher", None)
    if patcher is None:
        return "the encoder is not one of Forge's models"
    if adapter.tied:
        return "the output head is the word table"
    stack, table, _ = parts(adapter.transformer)
    weight = getattr(table, "weight", None)
    if stack is None or not torch.is_tensor(weight) or type(table) is TableInRam:
        return "the encoder has no word table of its own"
    patched = list(getattr(patcher, "patches", {}) or {}) + list(getattr(patcher, "weight_wrapper_patches", {}) or {})
    if any(".embed_tokens." in key or ".visual." in key for key in patched):
        return "a LoRA patches the word table or the vision tower"
    return None


def unload(patcher) -> None:
    """The model off the GPU, all of it, and out of Forge's list of loaded models (Forge's unload_model only forgets
    a model, without moving it)."""
    from backend import memory_management

    loaded = memory_management.current_loaded_models
    for index in reversed(range(len(loaded))):
        if loaded[index].model is patcher:
            try:
                loaded[index].model_unload()
            finally:
                loaded.pop(index)
    memory_management.soft_empty_cache()


class Lean:
    """The encoder loaded lean for one writing session: enter() after Forge has loaded it, leave() at the end."""

    def __init__(self, adapter, pictures: bool, device):
        self.adapter, self.pictures, self.device = adapter, pictures, torch.device(device)
        self.table = None  # the real table, while the stand-in is in its place
        self.visual = None  # the vision tower, while it is out
        self.active = False

    def enter(self, load) -> bool:
        """Swap the parts and load again, when the encoder did not fit. load: Forge's load_model_gpu. Returns whether
        it did; leaves everything as it was when it cannot."""
        transformer = self.adapter.transformer
        stack, table, holder = parts(transformer)
        if stack is None or all_on(stack, self.device):
            return False
        reason = unsuited(self.adapter)
        if reason:
            print(f"{TAG} The text encoder does not fit on the GPU, and its word table cannot stay in RAM ({reason}): "
                  "writing is slower.")
            return False
        patcher = self.adapter.patcher
        unload(patcher)
        self.active = True
        try:
            self.table = table
            stack.embed_tokens = TableInRam(table, self.device)
            if holder is not None and not self.pictures:
                self.visual = holder.visual
                holder.visual = torch.nn.Module()
            load(patcher)
        except BaseException:
            self.leave()
            raise
        return True

    def leave(self) -> None:
        """Unload the lean encoder and put every part back. Never leaves a part out, whatever fails on the way."""
        if not self.active:
            return
        self.active = False
        try:
            unload(self.adapter.patcher)
        finally:
            stack = getattr(self.adapter.transformer, "model", None)
            if self.table is not None:
                stack.embed_tokens = self.table
                self.table = None
            if self.visual is not None:
                self.adapter.transformer.visual = self.visual
                self.visual = None

    def fits(self) -> bool:
        """Does the lean encoder's layer stack sit on the GPU whole?"""
        stack = getattr(self.adapter.transformer, "model", None)
        return stack is not None and all_on(stack, self.device)

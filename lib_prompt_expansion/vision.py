"""The pictures of Magic Prompt's edit call: prepared as Ideogram 4.6's magic-prompt LoRA was trained, encoded by the
text encoder's own vision tower (Forge Neo's Qwen3-VL has one), and placed in the request.

An edit is one call. The user turn holds every reference picture first, in order, then one text part:

    REFERENCE IMAGE ASPECT RATIOS:
      image 1: 3:2

    USER PROMPT:
    <the edit request>

The ratios come from the pictures' own sizes, in lowest terms and held between 1:6 and 6:1, because the writer sees
only smaller copies. A picture whose long side is over 1,024 pixels is shrunk to 1,024 (PIL's thumbnail, bicubic) and
re-encoded as a JPEG of quality 90, as in training; a smaller one is used as it is. Qwen3-VL's processor, with the
settings that ship with the LoRA, then sizes it to whole 32-pixel cells (antialiased bicubic) between 65,536 and 16,777,216
pixels, normalises it to [-1, 1] and cuts it into 16-pixel patches; four patches make one token. A 1,024-pixel square
is 1,024 tokens.

In the token sequence each picture is <|vision_start|>, one <|image_pad|> per token, <|vision_end|>, with nothing
between the pictures and the text (the LoRA's chat template). The pad tokens' embeddings are replaced by the vision
tower's output, and its three deepstack features are added to the hidden states of those positions after the first
three layers. Positions are Qwen3-VL's three-part ones: text counts up as usual, a picture's tokens share one time
index and take their row and column, and the text after a picture resumes past its larger side. After the request
every new token's position is its place in the sequence plus a fixed shift (negative: a picture of 1,024 tokens
takes 32 positions).
"""

import hashlib
import io
from dataclasses import dataclass
from typing import Optional, Sequence

MAX_SIDE = 1024  # training shrank larger pictures to this long side
JPEG_QUALITY = 90
PATCH, MERGE, TEMPORAL = 16, 2, 2
FACTOR = PATCH * MERGE
MIN_PIXELS, MAX_PIXELS = 65_536, 16_777_216  # the processor's "shortest_edge" and "longest_edge", pixel counts
MEAN = STD = (0.5, 0.5, 0.5)
VISION_START, IMAGE_PAD, VISION_END = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
USER_MARK = "<|im_start|>user\n"


class PictureError(Exception):
    """A picture cannot be used for the edit call; the message says why."""


def shrink(image):
    """A reference picture as training saw it: unchanged up to 1,024 pixels on its long side, else shrunk to that and
    re-encoded as a JPEG of quality 90."""
    from PIL import Image

    if max(image.size) <= MAX_SIDE:
        return image
    image = image.copy()
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    buffer.seek(0)
    shrunk = Image.open(buffer)
    shrunk.load()
    return shrunk


def smart_size(height: int, width: int) -> tuple[int, int]:
    """(height, width) as Qwen's image processor sizes a picture: whole 32-pixel cells, near the picture's own size,
    between MIN_PIXELS and MAX_PIXELS."""
    import math

    if max(height, width) / max(1, min(height, width)) > 200:
        raise PictureError(f"a picture of {width}x{height} is too narrow for the vision tower")
    h_bar = max(FACTOR, round(height / FACTOR) * FACTOR)
    w_bar = max(FACTOR, round(width / FACTOR) * FACTOR)
    if h_bar * w_bar > MAX_PIXELS:
        beta = math.sqrt((height * width) / MAX_PIXELS)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    return h_bar, w_bar


@dataclass
class Picture:
    """One reference picture, ready for the vision tower."""

    size: tuple  # (width, height) of the picture as the job has it: its ratio is listed in the request
    pixels: object  # (patches, 3 * 2 * 16 * 16) float32 on the CPU
    grid: object  # (1, 3) long on the CPU: 1, rows of patches, columns of patches
    digest: str  # of what the writer sees, for the cache

    @property
    def tokens(self) -> int:
        _, rows, columns = (int(value) for value in self.grid[0])
        return rows * columns // (MERGE * MERGE)


def patches(image):
    """(patches, grid) of a picture as Qwen's processor makes them: resized to whole cells, [-1, 1], cut into patches
    in the order Forge Neo's vision tower reads (its own process_qwen2vl_images, given the size already made, so its
    resize changes nothing). The resize is the fast image processor's, which transformers 5 uses (the LoRA's files
    were written by 5.8): torchvision's antialiased bicubic on the 8-bit picture. Without torchvision, PIL's bicubic."""
    import numpy as np
    import torch

    image = image.convert("RGB")
    height, width = smart_size(image.height, image.width)
    pixels = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1)
    if (width, height) != image.size:
        try:
            from torchvision.transforms import InterpolationMode
            from torchvision.transforms.v2 import functional as tv

            pixels = tv.resize(pixels, [height, width], interpolation=InterpolationMode.BICUBIC, antialias=True)
        except ImportError:
            from PIL import Image

            pixels = torch.from_numpy(np.array(image.resize((width, height), Image.BICUBIC), dtype=np.uint8)).permute(2, 0, 1)
    array = (pixels.permute(1, 2, 0).float() / 255.0).unsqueeze(0)
    return flatten(array)


def flatten(array):
    """(patches, grid) of a (1, height, width, 3) picture in [0, 1] whose sides are whole 32-pixel cells."""
    from backend.nn.llm.qwen_vl import process_qwen2vl_images

    _, height, width, _ = array.shape
    if height % FACTOR or width % FACTOR:
        raise PictureError(f"{width}x{height} is not whole {FACTOR}-pixel cells")
    return process_qwen2vl_images(array, min_pixels=1, max_pixels=height * width, patch_size=PATCH, temporal_patch_size=TEMPORAL, merge_size=MERGE, image_mean=list(MEAN), image_std=list(STD))


def prepare(images: Sequence) -> list[Picture]:
    """The job's reference pictures (PIL, in order) ready for the vision tower."""
    prepared = []
    for image in images:
        size = (int(image.width), int(image.height))
        seen = shrink(image).convert("RGB")
        pixels, grid = patches(seen)
        digest = hashlib.sha1(f"{size}|{seen.size}".encode() + seen.tobytes()).hexdigest()
        prepared.append(Picture(size, pixels, grid, digest))
    return prepared


def user_text(request: str, pictures: Sequence[Picture]) -> str:
    """The text part of the edit call's user turn."""
    from .jsoncaption import aspect_ratio

    lines = [f"  image {number}: {aspect_ratio(*picture.size)}" for number, picture in enumerate(pictures, start=1)]
    return "REFERENCE IMAGE ASPECT RATIOS:\n" + "\n".join(lines) + "\n\nUSER PROMPT:\n" + request


def special_ids(tokenizer) -> tuple[int, int, int]:
    """The ids of <|vision_start|>, <|image_pad|> and <|vision_end|>."""
    ids = []
    for token in (VISION_START, IMAGE_PAD, VISION_END):
        value = tokenizer.convert_tokens_to_ids(token)
        if not isinstance(value, int) or value == getattr(tokenizer, "unk_token_id", None):
            raise PictureError(f"the tokenizer has no {token}")
        ids.append(value)
    return tuple(ids)


def layout(adapter, system: str, text: str, pictures: Sequence[Picture]) -> tuple[list[int], list[tuple]]:
    """(token ids, spans) of one edit request in the LoRA's chat template: the system prompt as it is (Ideogram's edit
    prompt ends with a line break, which the template keeps), the pictures at the start of the user turn, then the
    text. Control tokens are taken out of both texts. spans: (index of the first pad token, tokens, grid) per picture."""
    from .adapters import _CONTROL, plain

    instruction = _CONTROL.sub("", system or "")
    head = (f"<|im_start|>system\n{instruction}<|im_end|>\n" if instruction.strip() else "") + USER_MARK
    tail = f"{plain(text)}<|im_end|>\n<|im_start|>assistant\n"
    start_id, pad_id, end_id = special_ids(adapter.tokenizer)
    ids = adapter.encode(head)
    spans = []
    for picture in pictures:
        ids.append(start_id)
        spans.append((len(ids), picture.tokens, picture.grid))
        ids += [pad_id] * picture.tokens
        ids.append(end_id)
    return ids + adapter.encode(tail), spans


def positions(length: int, spans: Sequence[tuple]):
    """((3, length) positions of a sequence with these pictures, shift of every later position)."""
    import torch

    table = torch.empty((3, length), dtype=torch.long)
    cursor, last = 0, 0
    for start, count, grid in spans:
        text = start - last
        table[:, last:start] = torch.arange(cursor, cursor + text)
        cursor += text
        rows, columns = int(grid[0][1]) // MERGE, int(grid[0][2]) // MERGE
        if rows * columns != count:
            raise PictureError("a picture's tokens do not match its grid")
        table[0, start : start + count] = cursor
        table[1, start : start + count] = cursor + torch.arange(rows).repeat_interleave(columns)
        table[2, start : start + count] = cursor + torch.arange(columns).repeat(rows)
        cursor += max(rows, columns)
        last = start + count
    table[:, last:] = torch.arange(cursor, cursor + length - last)
    return table, cursor + (length - last) - length


@dataclass
class Prefill:
    """What the decoder needs to feed a request with pictures (identical for every row of a pass)."""

    index: object  # (pictures' tokens,) long: where the picture tokens are in the row
    embeds: object  # (pictures' tokens, hidden)
    deepstack: list  # per early layer: (pictures' tokens, hidden), added after that layer
    positions: object  # (3, length) long
    shift: int  # added to the place of every later token to give its position


def encode(transformer, pictures: Sequence[Picture], lora=None) -> list[tuple]:
    """(embeddings, deepstack features) of each picture from the encoder's vision tower, with the LoRA's vision part on
    while it runs (when the LoRA has one). Raises PictureError when the encoder cannot see."""
    import contextlib

    import torch

    visual = getattr(transformer, "visual", None)
    if visual is None:
        raise PictureError(f"{type(transformer).__name__} has no vision tower")
    weight = getattr(getattr(getattr(visual, "patch_embed", None), "proj", None), "weight", None)
    if weight is None:
        raise PictureError("the vision tower has no patch embedding")
    device = weight.device
    added = lora.vision_on(visual) if lora is not None and getattr(lora, "vision", None) else contextlib.nullcontext()
    out = []
    with added:
        for picture in pictures:
            result = visual(picture.pixels.to(device=device, dtype=torch.float32), picture.grid)
            merged, deepstack = result if isinstance(result, tuple) else (result, [])
            if merged.shape[0] != picture.tokens or not bool(torch.isfinite(merged).all()):
                raise PictureError("the vision tower gave no usable output (are its weights in the encoder file?)")
            out.append((merged, list(deepstack)))
    return out


def prefill(encoded: Sequence[tuple], spans: Sequence[tuple], length: int, device, dtype) -> Prefill:
    """The Prefill of a request laid out with `spans`, from the encoded pictures (in the same order)."""
    import torch

    index = torch.cat([torch.arange(start, start + count) for start, count, _ in spans]).to(device)
    embeds = torch.cat([merged for merged, _ in encoded]).to(device=device, dtype=dtype)
    depth = min((len(deepstack) for _, deepstack in encoded), default=0)
    deepstack = [torch.cat([features[layer] for _, features in encoded]).to(device=device, dtype=dtype) for layer in range(depth)]
    table, shift = positions(length, spans)
    return Prefill(index, embeds, deepstack, table.to(device), shift)


def digest(pictures: Optional[Sequence[Picture]]) -> Optional[str]:
    return "|".join(picture.digest for picture in pictures) if pictures else None

# Prompt Expansion for Forge Neo

![Version 1.2.0](https://img.shields.io/badge/version-1.2.0-blue)

Newer image models work best with long, concrete prompts: every shop with a name on its sign, every bus with a route, the light coming from somewhere. This extension writes that prompt for you, and it uses the model you already have loaded to do it.

Models such as Z-Image, Krea 2, FLUX.2 Klein, Qwen-Image 2.1 and MOSS-Image use a 4B to 9B chat LLM as their text encoder. Forge Neo only ever asks that LLM to read. This extension also asks it to write: at Generate, the encoder expands each prompt, and the expanded text is what gets encoded. There is no second model to download and nothing extra to keep in memory between runs.

For a checkpoint whose text encoder cannot write, or when you prefer another writer, any file of your text encoder folders that can write (Qwen3, Qwen3-VL, Qwen3.5, Molmo2) can do the writing instead, as [a writer of its own](#a-writer-of-its-own).

```
a bus stop on a rainy street at night
```

becomes, with the MOSS-Image encoder and the "Legible world" preset:

```
a bus stop on a rainy street at night, featuring a translucent yellow plastic shelter with water droplets beading on its surface, positioned on the left side of the frame. A single streetlamp casts a dim, cool blue light from above, reflecting off the wet asphalt and puddles scattered across the road. In the background, blurred red taillights of distant cars streak horizontally due to motion blur. A silver sedan is parked nearby, displaying a license plate reading "742-XJN" in black characters on a white background. Above the shelter, a rectangular digital display shows the route number "42" and destination "DOWNTOWN" in bright green LED text against a dark screen. The camera is positioned at eye level, capturing a medium shot that includes the empty bench inside the shelter and the rain-slicked pavement stretching into the foggy distance under an overcast sky.
```

## What's New

**1.2.0**

- **Expand now.** A button in the panel writes the expansion into the prompt box before you generate, with the panel's seed, for every writer and preset; for an edit on Ideogram 4.6 dev it reads the img2img picture and ImageStitch's. Read it, change it, and generate: a job whose prompt the button wrote is not expanded again. **Restore** brings back the prompt you typed. See [Use](#use)
- **Writing on smaller GPUs.** A text encoder that does not fit on the GPU whole used to write from RAM, several times slower. Now its word table and, without pictures, its vision tower stay in RAM while it writes, so its layers fit: with about 8 GB free, Magic Prompt on Qwen3-VL 8B int8 wrote a caption in 22 to 28 s instead of 162 s, four in 32 s instead of 409 s. Where the encoder fits nothing changes. See [Speed and memory](#speed-and-memory). The idea is from eduardoabreu81's [Ideogram for Forge Neo](https://github.com/eduardoabreu81/ideogram-forge-neo)

**1.1.0**

- [Magic Prompt](#ideogram-4-magic-prompt) for edits on Ideogram 4.6 dev. A job with an img2img picture or ImageStitch pictures, with Enable Reference on, is an edit: the writer now sees the reference pictures through the text encoder's own vision tower, with the LoRA's vision part, and writes Ideogram's edit instruction in one call, as Ideogram's pipeline does. Before, edit prompts were used as typed.
- The infotext gives the number of pictures the writer saw (`Expansion pictures`).
- Magic Prompt keeps negative weights for NegPiP. Phrases with a weight of zero or less are still kept from the writer, and with NegPiP on for the job they now go back after the caption as typed, where NegPiP reads them; before, they were dropped. Their effect against a long caption is small: see [Negative weights and NegPiP](#ideogram-4-magic-prompt).
- A caption pasted back as the prompt now reproduces the picture with sd-dynamic-prompts installed and Forge's comment remover on. Both used to break it, at its braces and at the `#` of its colours; the extension now puts a prompt typed as a JSON object back as typed.

**1.0.0**

- Ideogram 4.6 dev by name. [Magic Prompt](#ideogram-4-magic-prompt) runs Ideogram 4.6's magic-prompt LoRA on the checkpoint's own text encoder, for text to image; edit prompts are used as typed for now.
- The LoRA is downloaded on first use. With an Ideogram checkpoint selected and no LoRA on disk, the Writer list offers *Magic Prompt (Ideogram 4.6): downloads on first use*; the file arrives in the background, and the panel and the console show the progress and name its licence.
- The system prompts the LoRA was trained with come with the extension (Ideogram's prompts, as ComfyUI publishes them under the GPL-3.0), so a LoRA file that does not carry them works too; the official single file does not.
- A setting, **Settings > Prompt Expansion > Download missing files**, switches every download off for offline or metered machines.

## Examples

The pictures below were made in Forge Neo by the extension's author with one short prompt each. The lathe pictures are consecutive seeds, not a selection. The expanded tram is the best of four tries made while the wording of the preset was being tuned. The first three sheets were made with an earlier wording of the presets, which allowed more ornament than the present one (the "warm, golden tones" in the Krea 2 texts below); the last sheet shows the present wording.

### Krea 2: the same seeds without and with expansion

![Krea 2, four seeds as typed and the same four seeds expanded](img/krea2_lathe.jpg)

Prompt as typed:

> A close-up of a working man in a helmet working at a lathe, shot on Kodachrome.

Expanded prompt of the first image in the lower row (preset *Faithful detail*; each image gets a text of its own):

> A close-up of a working man in a helmet working at a lathe, shot on Kodachrome. A close-up of a working man in a helmet, sweat glistening on his brow as he grips the handle of a lathe with calloused hands, his focused gaze fixed on the spinning metal rod; the helmet’s visor reflects faint industrial light, its surface slightly dusty from prolonged use. The lathe hums softly beneath him, its metallic body gleaming under warm, golden Kodachrome tones that saturate every curve and shadow. His work clothes are coarse denim, frayed at the elbows, stained with grease and grit. Behind him, a dimly lit workshop holds shelves of tools and coiled wires, bathed in soft ambient glow. The camera hovers just above eye level, capturing the motion blur of the rotating spindle and the rhythmic clink of metal against steel, all rendered in Kodachrome’s rich, saturated hues — deep reds, amber yellows, and cool grays — with sharp detail and a slight vignette framing the scene.

What changes. The typed prompt gives four flash-lit snapshots: a man, a machine part, and a nearly black or plain background; one helmet carries garbled lettering. With the expanded prompt every picture has a workshop around the man (tool racks, shelves, a lamp, a window), a visor or face shield on the helmet, grease on the denim and on the hands, a brass workpiece and metal chips, and a named light source. The four pictures also differ more from one another: a three-quarter view of the whole lathe, a profile, a tight close-up of the hands, a view along the spindle. The price is a shared look: every text speaks of warm, golden Kodachrome tones, so all four are warm and golden, and one gained a slide-film border.

### MOSS-Image: a new text for every image

![MOSS-Image, nine seeds, each with its own expanded prompt](img/moss_lathe.jpg)

The same typed prompt. Expanded prompt of the first image (preset *Attribute caption*):

> A close-up of a working man in a helmet working at a lathe, shot on Kodachrome. A close-up captures a working man wearing a yellow hard helmet, his face partially obscured by safety goggles as he operates a large industrial lathe. The machine itself is painted a matte grey with visible silver metallic gears and black rubber belts connecting its components. His hands grip a lever on the lathe's control panel, which features circular dials and rectangular switches arranged in a grid pattern. Sparks fly from the contact point between the spinning metal workpiece and the cutting tool, illuminating the immediate area with bright orange light against the darker machinery. The man wears a blue work shirt with rolled-up sleeves, revealing forearms dusted with fine grey particles. Behind him, a blurred wall of pale green panels provides a neutral backdrop to the mechanical activity. The entire scene is rendered in the rich, saturated tones characteristic of Kodachrome film, emphasizing deep reds in the shadows and vibrant highlights on the metal surfaces.

What you get. Each picture follows its own text closely: the yellow helmet, the sparks and the control panel with round dials in the first image, the blue wall with the stack of crates in the third, the white helmet with ventilation holes in the sixth are all in the texts. The set is varied in framing, colour and setting, and every image is clean and evenly lit. The look is that of a present-day industrial photograph rather than of 1950s Kodachrome, and in two of the nine images the close-up turned into a wider shot, because a caption that lists the things in the background asks for them to be shown.

### Lettering: the Legible world preset, earlier wording

![Krea 2, a tram as typed and with the Legible world preset](img/krea2_tram.jpg)

Prompt as typed:

> A classic red-and-yellow tram from the 1950s on tracks on a town square.

Expanded prompt of the right image (preset *Legible world*):

> A classic red-and-yellow tram from the 1950s glides along tracks embedded in a sunlit town square, its polished metal body gleaming under overhead lamps. The tram’s front window reflects the pale blue sky and scattered clouds, while its side panels bear faded lettering: “TOWNLINE TRAMWAY” in bold black capitals above “ROUTE 3 TO CENTRAL STATION.” Its wheels click softly against the rails as it moves past a stone bench and a lamppost with a brass globe. A small sign beside the tram reads “OPEN DAILY 8 AM–6 PM” in green letters on white background. Behind it, a café awning displays “COFFEE & CROISSANTS” in cursive script. The tram’s destination board flickers with “CENTRAL STATION” in bright yellow, and its license plate reads “TRM-5472.”

What changes. Left to itself, the model knows that a tram has a route number and a destination board but not what they say: the board reads "ARPE", the number is "06", and the lettering along the side is a squiggle. With the expanded prompt every piece of writing has been decided beforehand, in capitals, and the model draws it: the company name on the roof board, the destination, the plate "TRM-5472", the kerb sign and the café awning. One board lost a letter ("CENTRAL TATION"); short texts in capitals are what the image models get right most often, which is why the preset asks for them.

### Legible world, present wording

![Krea 2, one prompt, two seeds, with the present Legible world preset](img/krea2_tram_legible.jpg)

Prompt as typed:

> A classic red-and-yellow tram from the 1950s on tracks on a market square, surrounded by shops and businesses.

Expanded prompt of the left image:

> A classic red-and-yellow tram from the 1950s on tracks on a market square, surrounded by shops and businesses. The tram’s body is painted in glossy red with bold yellow stripes along its sides, featuring chrome accents on the front grille and side mirrors; its wheels are black with visible steel rims, rolling along dark metal tracks embedded in a paved square. To the left, a shopfront displays a sign reading “KLEINER BÄCKEREI” in black serif lettering on a white background, while to the right, another storefront has a sign that says “MÜLLER’S GASTHAUS” in red capital letters on a wooden panel. Above the tram, a street sign reads “MAINSTRASSE 123” in white text on a green background, mounted on a wrought-iron post. The tram’s destination board above the windshield shows “ZENTRALBAHNHALLE” in black font on a yellow panel.

Expanded prompt of the right image:

> A classic red-and-yellow tram from the 1950s on tracks on a market square, surrounded by shops and businesses. The tram’s body is painted in glossy red with bold yellow stripes along its sides, featuring chrome accents and round headlights; its front displays a black sign with white lettering reading "LINE 7 TO CENTRAL STATION". The tracks are made of dark steel, embedded in a paved square with cobblestone edges. Shops lining the square have wooden facades and glass windows, one displaying a faded poster with “OPEN DAILY” in black ink on a yellow background. A small blue sign above a shop door reads “Café & Bakery” in white sans-serif font. The tram’s side mirror reflects a blurred passerby, and its rear has a weathered metal plate with “TRAM NO. 421” engraved in raised letters.

What you get. Both texts begin with the typed prompt, word for word, and go on in plain statements: what a thing is, its colour, its material, where it is. Each seed decides for itself where the square is, and the lettering follows. The left text put it in a German-speaking town: a bakery, an inn, a street sign and the tram's destination, all in German, and the model drew them as written: one letter of the destination came out slightly malformed, and the street sign is too small to read. The German is mostly right ("Kleiner Bäckerei" should be "Kleine Bäckerei", and the destination is an invented word). The right text chose English: the line and destination on the roof board, a poster, a shop sign and the tram's number plate.

### Ideogram 4.6 dev: as typed and with Magic Prompt

![Ideogram 4.6 dev, four prompts as typed and with Magic Prompt, same seeds](img/ideogram4_magic_prompt.jpg)

Ideogram 4.6 dev, int8, through the [Ideogram 4 extension](https://github.com/aoleg/forge-neo-ideogram): 12 steps, CFG 1, Euler with the Ideogram 4.6 schedule, 1024 x 1024, the same seed in each row, one try each. On the right the prompt was rewritten by [Magic Prompt](#ideogram-4-magic-prompt) (expansion seed 7) into one of Ideogram's JSON captions; the prompts are under the rows.

Caption of the tram, as Magic Prompt wrote it (shown indented here; the prompt is one line of 3,564 characters):

<details>
<summary>The caption</summary>

```json
{
 "high_level_description": "A 35mm film photograph of a Soviet-era trolleybus pulling into a tram stop on snow-covered Nevsky Prospekt in Leningrad in 1975, with apartment buildings flanking the street and a lone pedestrian walking away in the cold.",
 "compositional_deconstruction": {
  "background": "A winter morning in Leningrad in 1975, captured on 35mm film with a cool-neutral palette of pale grey sky, snow-white ground, and muted cream tones. Soft overcast daylight with no harsh shadows, gentle snowfall visible as faint particles drifting through the air, and mild atmospheric haze softening the distant facades. The street recedes diagonally toward a vanishing point in the upper-left third. Fine medium film grain across the frame with slight desaturation characteristic of 1970s Soviet documentary photography.",
  "elements": [
   {"type": "obj", "desc": "Two-story Leningrad apartment buildings flanking the street on both sides, pale grey concrete facades with rows of small rectangular windows. Snow piled against the lower walls along the curb. Mild atmospheric haze softens the facades in the deep background."},
   {"type": "obj", "desc": "Bare birch trees lining the sidewalk along the right side of the street, slender white trunks with dark vertical bark markings, branches dusted with snow, receding into the distance."},
   {"type": "obj", "desc": "Snow-covered Nevsky Prospekt running diagonally through the frame, packed snow along the tram tracks and curbs. The tracks cut diagonally from the lower-left toward the upper-right vanishing point."},
   {"type": "obj", "desc": "A distant figure in a fur hat shoveling snow near a doorway on the left side of the street, small in scale, bundled against the cold, facing away from the camera toward the doorway."},
   {"type": "obj", "desc": "A single tram stop shelter on the right side of the street, wooden bench with a small sign mounted above it, snow piled on its pitched roof. Small in scale, receding with the street perspective."},
   {"type": "obj", "desc": "Soviet-era trolleybus, the focal subject, anchored slightly right of center and moving in from the right edge of the frame, in three-quarter front view angled toward the camera. Boxy Leningrad trolleybus silhouette, deep teal-green upper body with a cream lower panel, tall vertical windshield, single front headlight cluster with faint halation, overhead trolley poles gripping the catenary wires above, faint snow dusted across the roof and bumper."},
   {"type": "obj", "desc": "Cream enamel signboard mounted above the trolleybus windshield, rectangular with rounded corners and framed by a thin black border, the primary signage element on the vehicle."},
   {"type": "obj", "desc": "A lone pedestrian walking away from the camera down the street toward the vanishing point in the upper-left third, small in scale, in three-quarter rear view. Long dark coat and wide-brimmed felt hat, bundled against the cold, gaze directed forward down the street."},
   {"type": "obj", "desc": "Out-of-focus snow-dusted lamppost slicing in from the lower-left foreground edge, dark metal pole with a small lantern head, blurred by proximity to the camera."},
   {"type": "text", "text": "ЛЕНИНГРАД", "desc": "Medium-sized text on the cream enamel signboard above the trolleybus windshield, centered on the board. Bold sans-serif Cyrillic lettering in dark teal-green, horizontal, centered alignment."},
   {"type": "text", "text": "20", "desc": "Small route number on the front of the trolleybus below the windshield, centered. Bold sans-serif Cyrillic numerals in cream against the teal-green body panel, horizontal."}
  ]
 }
}
```

</details>

What changes. At these settings the typed prompts already give good pictures: Ideogram 4.6 dev spells short lettering well by itself (both trams carry "ЛЕНИНГРАД"; the typed one has a garbled roof board). Magic Prompt decides the picture before it is drawn: the poster gains a layout with a saxophone, a third line and a venue; the bookshop gains a name over the door, shelf labels, a cat, a ladder and a teapot; the tram a route number, a stop shelter and passers-by; every object and every piece of lettering is placed. The writer makes things up with confidence: the tram is called a trolleybus throughout (the picture is a tram all the same, on rails), and the street is "Nevsky Prospekt", lined with birches and two-storey houses, which it is not. The dew drop kept its web and sunrise but moved to a misty meadow. Each caption costs time: about 13 to 30 seconds of writing for one prompt, against 4.5 seconds for the picture itself; in a batch the prompts are written together (see [Ideogram 4: Magic Prompt](#ideogram-4-magic-prompt)).

### Ideogram 4.6 dev: Variety

![Ideogram 4.6 dev, one prompt, jobs of eight pictures at Variety 0, 0.5 and 1 with Magic Prompt and at 0 and 0.5 with Legible world](img/ideogram4_variety.jpg)

One prompt, "An old tram on a city square in snowy winter", in jobs of eight pictures: Ideogram 4.6 dev, int8, 12 steps, CFG 1, Euler with the Ideogram 4.6 schedule, 1536 x 1536. Every row has the same picture seeds and the same expansion seed; only [Variety](#variety) and the writer change. The top three rows were written by Magic Prompt, the bottom two by the Legible world preset on the checkpoint's own encoder (Qwen3-VL 8B).

What changes. At Variety 0, Magic Prompt makes 7 of the 8 trams green, gives 6 of them route 14 and frames them alike: the tram in the middle, a few walkers, a spire behind. At 0.5 the trams are green, red, cream, orange and brown, with routes 14, 24, 27 and 47, and the scenes vary: a tram shelter, a long avenue, closer views. At 1 the views also change: a tram head-on, a wet street, a dark green tram in fog. The first picture of each row stays close to the writer's usual choice, as it should. Legible world already gives every tram a route number of its own (the preset draws them at random); at 0 all eight trams are green and cream, at 0.5 three of them are blue, red and silver. The framing stays alike there, because the preset puts the tram close up. Writing the eight captions took 82 seconds at Variety 0, 99 at 0.5 and 112 at 1; the prose preset took 4 seconds at either setting.

## Supported text encoders

| Image model | Text encoder | Notes |
|---|---|---|
| Z-Image, FLUX.2 Klein 4B | Qwen3-4B | |
| Krea 2 | Qwen3-VL 4B | |
| Qwen-Image 2.1 | Qwen3-VL 8B | |
| MOSS-Image | Qwen3.5 9B | |
| P-Image-OSS (formerly P-H3-Image), and MiniMax-H3-Image run with its encoder | Qwen3-VL 4B | Through the [MiniMax H3 extension](https://github.com/aoleg/pruna-P-H3-Image-forge-neo). A better-writing encoder can be built, see below |
| FLUX.2 Klein 9B | Qwen3-8B | Downloads its output head (1.24 GB) at first use, see below |
| Ideogram 4, Ideogram 4.6 dev | Qwen3-VL 8B | Through the [Ideogram 4 extension](https://github.com/aoleg/forge-neo-ideogram); with Ideogram 4.6's magic-prompt LoRA it writes Ideogram's own JSON captions, see [Ideogram 4: Magic Prompt](#ideogram-4-magic-prompt). For an edit on Ideogram 4.6 dev it sees the reference pictures and writes Ideogram's edit instruction |

All six were run on real encoder files through Forge Neo's own loader.

**FLUX.2 Klein 9B.** Qwen3-8B keeps its output table (`lm_head`) apart from its input table, and the usual fp8 and fp4 encoder files for Klein 9B were saved without it. Qwen publishes that table as a file of its own, and the extension downloads it for you: the first time you generate with Klein 9B and the panel switched on, it fetches `model-00005-of-00005.safetensors` (1.24 GB, Apache 2.0) from [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) into the text encoder folder your Klein 9B encoder was loaded from, as `qwen_3_8b_lm_head.safetensors`. The file is checked against its SHA-256, and from then on it is found on disk. Apart from Ideogram 4.6's magic-prompt LoRA (see [Ideogram 4: Magic Prompt](#ideogram-4-magic-prompt)), this is the only time the extension goes online, and **Settings > Prompt Expansion > Download missing files** switches both off. The encoder in the Klein 9B files is the unmodified Qwen3-8B, so this is its true head.

The console shows the download and its progress; Interrupt stops it, and the next job goes on where it stopped. If it fails (no connection, a full disk, a folder that cannot be written), the console says why and how to get the file by hand, the job goes on, and the download is tried again after a restart or when you press the panel's refresh button. To do it by hand, download [the file](https://huggingface.co/Qwen/Qwen3-8B/resolve/main/model-00005-of-00005.safetensors) and put it into a text encoder folder under any name; it is recognised by its content. A mirror set in `HF_ENDPOINT` is used, and so is an `HF_TOKEN` that is already in Forge's environment; the extension never asks for a token. With **Download missing files** off, nothing is downloaded and the console says which file to get by hand.

While the true head is not there, the extension borrows a head of the same size from another text encoder file in your folders, if there is one. The Qwen-Image 2.1 encoder (Qwen3-VL 8B) has one, and Qwen3-VL 8B is built on Qwen3-8B, so it works, but clearly worse: about one text in ten does not come to an end, and thinking is not available. The panel names the file it borrows from. With no head at all your prompts are used as typed. An encoder file that contains its own `lm_head` (the full-precision 16 GB file does) is used directly, and nothing is downloaded.

**P-Image-OSS and MiniMax-H3-Image: a stock encoder.** Pruna's text encoder is a Qwen3-VL 4B that was retrained for the image model, plus a small text connector that turns its hidden states into the conditioning. The retrained model writes poor text: invented words on signs, a tram with rubber tyres. The stock Qwen3-VL 4B behind the same connector writes well, and pictures made with it are good; its conditioning stays close to Pruna's (0.97 to 0.99 cosine per token, so results are not identical to Pruna's own encoder).

The extension builds that encoder for you. With a P-Image-OSS or MiniMax-H3-Image checkpoint loaded, open **Advanced**, choose under **Build as**, and press **Build stock encoder for P-Image-OSS**. The first press shows what will be built and from what, and the button then reads **Click again to build**; the second press does it.

| Build as | Made from | Download | Result |
|---|---|---|---|
| int8 with ConvRot (the default) | Qwen's full-precision model, rotated and quantised row by row | 8.9 GB, unless a bf16 stock file is on disk | 5.1 GB, the format of Pruna's own int8 file |
| bf16 | Qwen's model as it is | 8.9 GB, unless a bf16 stock file is on disk | 9.1 GB |
| A copy of a stock file on disk | A Qwen3-VL 4B file in your text encoder folders, as it is stored (the Krea 2 encoder is fp8) | none, if you have such a file | as large as that file |

int8 with ConvRot is the best of the three to run: measured against the bf16 build, its conditioning is 1.0 % off (cosine 0.99995), where the fp8 copy is 4.0 % off (0.9992). It is quantised with the same arithmetic Forge decodes it with (comfy-kitchen's), and its tensors have the names, types and shapes of Pruna's int8 file one for one.

- The stock model comes from [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) (two files, Apache 2.0), or from a stock file in your text encoder folders where one fits the choice. For int8 with ConvRot and for bf16 only a file that is stored whole in full precision fits: an fp8 file, or an nvfp4 file with some layers kept whole, is passed over and Qwen's files are downloaded.
- The connector is taken from Pruna's encoder file on disk, under either of its names (`p-image-oss_text_encoder_…` or the older `p-h3-image_text_encoder_…`). If there is none, only its 262 MB are downloaded from [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy).
- No model is loaded. Quantising takes well under a minute. Downloads are checked against their SHA-256, resume after an interruption, and are deleted after the build.
- The result, `p-image-oss_text_encoder_stock_qwen3vl_4b_<precision>.safetensors`, is built next to Pruna's encoder file (in a text encoder folder, if the connector had to be downloaded). Refresh the VAE / Text Encoder list and select it in place of Pruna's encoder.

Without the web UI: `python -m lib_prompt_expansion.hybrid <text encoder folder>` in the extension's folder, with Forge's Python; `--plan` only says what would be done, `--precision int8_convrot`, `bf16` or `copy` chooses the kind.

Licences: the Qwen3-VL-4B parts are under the Apache License 2.0. The text connector is part of P-Image-OSS by Pruna AI, based on MiniMax-H3, and under the [MiniMax H3 Community License Agreement](https://huggingface.co/PrunaAI/P-Image-OSS/blob/main/LICENSE), like the image model itself. The built file is for your own use under those terms; it is not Apache-licensed as a whole.

**MiniMax-H3-Image with its own 32B encoder** cannot be supported: that encoder is cut off after 50 of its 64 layers and has no output side at all.

Flux.1, Chroma, Wan, SD 1.5 and SDXL cannot be supported either: T5 and CLIP are encoders only and cannot write text. With such a checkpoint the extension does nothing and says so in its panel, unless a writer of its own is chosen (next section).

Quantised encoder files work: scaled fp8, fp8 mixed and int8 files were tested. GGUF files were not.

### A writer of its own

The writer need not be the checkpoint's text encoder. Every file in your text encoder folders that belongs to a model this extension can write with is listed under **Writer**, and can do the writing for any checkpoint, Flux.1, Chroma, Wan, SD 1.5 and SDXL included. The chosen file is loaded as a model of its own for the writing, without its vision tower.

| Model | Told by | Output head |
|---|---|---|
| Qwen3-4B | 36 layers of 2560, no vision tower in the file | none needed |
| Qwen3-VL 4B | the same with a vision tower | none needed |
| Qwen3-8B | 36 layers of 4096, no vision tower | in the file, in another file of your folders, or downloaded at the first job (as for FLUX.2 Klein 9B above) |
| Qwen3-VL 8B | the same with a vision tower | in the file, or in another file of your folders |
| Qwen3.5 2B and 4B | linear-attention layers: 24 layers of 2048, 32 layers of 2560 | none needed |
| Qwen3.5 9B | 32 layers of 4096 | in the file, or in another file of your folders |
| Molmo2-8B | allenai's tensor names, 36 layers | in the file |

- **Recognised by its tensors.** The name of a file plays no part. T5, CLIP, and the models that are not supported yet (Gemma, Mistral, Llama, gpt-oss, Qwen2.5-VL, Qwen3 0.6B, the 32B encoder of MiniMax H3) are passed over without a word. A file of a supported model that cannot write is named in the panel's status line with the reason: a copy cut down to fewer layers, an encoder saved without its final norm, a model without its output head when no other file holds one.
- **The scan reads headers only, and once.** What a header says is kept in Forge's cache folder, by the file's time and size. Measured on a folder of 52 files: 61 ms for the first scan, 4 ms from then on, also after a restart. The refresh button of the panel looks for new files.
- **Storage formats.** Twenty files were run: bf16, scaled fp8, fp8 mixed, fp4 mixed, nvfp4 and int8 ConvRot. All wrote. GGUF files are not listed.
- **Pruna's retrained encoder** is listed as "Qwen3-VL 4B, Pruna's retrained". It writes poorly (see below); the stock encoder built for P-Image-OSS is listed as plain Qwen3-VL 4B.
- **Memory.** The model's own size (about what the file takes on disk, less the vision tower), and 1 to 3 GB more while a pass is written. It is under Forge's memory management like a text encoder: it stays on the GPU while there is room, gives way when the image model needs the memory, and comes back for the next job. The file is read at the first job (a few seconds) and kept until you choose another writer.
- **After the writing.** Left alone, the writer stays on the GPU, and Forge moves a model to RAM when it needs the room for the image model; which model goes is Forge's choice, and it need not be the writer. **Settings > Prompt Expansion > When the prompts are written, a writer model of its own** decides it instead. *Is moved to RAM at once* frees its VRAM before the image model and its text encoder load, and the next job brings it back. *Is released at once* also lets go of the model, and the next job reads the file again. Other models on the GPU stay where they are, and the checkpoint's own text encoder is never moved. The price is time at the next job, measured here for four prompts (stays, to RAM, released): Molmo2-8B 3.9, 7.6 and 13.4 s; Qwen3.5 2B 3.2, 5.4 and 6.9 s; Qwen3-VL 4B in fp8 2.7, 4.8 and 7.2 s. In RAM a model takes about what it takes on the GPU. After a release the process keeps part of that memory for its own reuse instead of handing it back to Windows at once.
- **Text only.** No vision tower is loaded; reference images are not shown to the writer.
- **The infotext names the writer** (`Expansion writer`), with the file when it is a model of its own.

**A trained upsampler: Qwen3.5 2B.** [NidAll/moss-qwen3.5-2b-upsampler-v2-bf16](https://huggingface.co/NidAll/moss-qwen3.5-2b-upsampler-v2-bf16) is a Qwen3.5 2B trained to expand prompts for MOSS-Image (4.4 GB, bf16). Its `model.safetensors`, put into a text encoder folder under any name, is listed as Qwen3.5 2B. It writes with the presets as they are, and it is small and fast: six prompts in 3.3 s here, 7.3 GB of VRAM at the peak. To use it the way it was trained, put the one instruction its model card gives into the **Expansion prompt** box (or save it as a preset of your own, which also lifts the preset's length limit) and untick **Start with my prompt**. Its texts then open with the kind of picture ("Full-color outdoor photograph, ...") and run to 200 words and more, in the manner of MOSS-Image's captions; it gives the people in a scene an age and a skin colour unasked.

**The FLUX 3 prompt upsampler: Qwen3.5 9B.** [black-forest-labs/flux-3-image-klein-pup](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup) is a Qwen3.5 9B that was trained as a whole to write prompts for FLUX 3 Image Klein (Apache 2.0). A file of it in a text encoder folder is listed as Qwen3.5 9B; an int8 ConvRot build of 9.8 GB was run here. It keeps the form it was trained for whatever the preset says: about 215 words where 130 were asked, so most of its texts were cut back, and the opening in its own words. The preset *Flux.3 upsampler* asks for that form instead of fighting it. It is a short version, in this extension's own words, of the instruction the model was trained with (boxes, coordinates and JSON left out). With it, in a trial of 48 texts, the upsampler opened every photograph in its trained way, wrote about 220 words with nothing cut, wrote the words of a poster itself, and used no mood word. Stock writers follow the same preset in form (Qwen3.5 9B and Qwen3-VL 4B opened 40 of 40 photographs as asked) but less cleanly: they hedge, name moods and say what is missing more often. The form gives every person in focus an age, an ethnicity and a skin tone, and it was tuned on FLUX 3 Image Klein only; what it does for other image models was not tried.

**Molmo2-8B.** [Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B) (Allen Institute for AI, Apache 2.0) is a vision-language model whose language half is Qwen3-8B, trained on for dense captions of pictures. The extension runs that half on Forge Neo's own Qwen3-8B.

- **The file.** Tested with `molmo2_8b_int8_convrot.safetensors` of [Alissonerdx/Molmo2-8B-Minimax-H3](https://huggingface.co/Alissonerdx/Molmo2-8B-Minimax-H3) (INT8 ConvRot, all 36 layers, 9.3 GB). A file with plain bf16 or fp16 weights in allenai's layout is read the same way; none was at hand to test. The INT8 ConvRot layers are used as they are stored (they have the numbers of comfy-kitchen's INT8 ConvRot, which Forge runs).
- **Only a complete file can write**: all 36 layers, the final norm and the output head. A copy that is cut down for use as the text encoder of MiniMax-H3-Image (25 layers, 7.2 GB) is not offered as a writer, and the panel says so: text written without the last layers is a loop of garbage.
- **Memory.** 9.4 GB of VRAM, and about 2.2 GB more while ten prompts are written.
- **MiniMax-H3-Image with Molmo2-8B as its text encoder** (through the [MiniMax H3 extension](https://github.com/aoleg/pruna-P-H3-Image-forge-neo)): the encoder as loaded holds only the layers the image model reads and cannot write. If the file it was loaded from is complete, the extension uses that file as the writer by itself, loaded once more in full; the panel says so. With a cut-down file, choose a complete one under **Writer**. Lettering in Cyrillic that Molmo2 wrote correctly was drawn in Latin letters when Molmo2 was also the text encoder of the image model ("ВОКЗАЛ" as "VOKZAL", in four pictures of four): the fault is in the encoding for the image model, not in the written text.

Both speed-ups below apply to a writer of its own.

### Ideogram 4: Magic Prompt

Ideogram 4 reads its prompt best as a structured JSON caption: a high-level description, a style, and the picture taken apart into a background and elements, lettering included. Ideogram 4.6 dev comes with a LoRA for its Qwen3-VL 8B text encoder, Ideogram 4.6's magic-prompt LoRA, that writes such captions from a short request, in two steps: first a brief (the medium, the scene, the elements, the lettering), then the caption from the brief. This extension runs that LoRA on the checkpoint's own text encoder, so nothing else is loaded.

**Edits.** On Ideogram 4.6 dev a job with an img2img picture or ImageStitch pictures is an edit, as long as **[Ideogram 4] Enable Reference** is on (with it off the image model reads no reference, and Magic Prompt writes a text-to-image caption). For an edit the writer makes one call instead of two, as Ideogram's pipeline does: it is shown the reference pictures, in the order the image model gets them (the img2img picture first, then ImageStitch's), with their aspect ratios and your prompt, and writes Ideogram's edit instruction: a high-level instruction, what changes and what stays the same in content and in style, each part naming the picture it refers to ("image 1", "image 2"). The pictures go through the text encoder's own vision tower, with the LoRA's vision part added, so nothing else is loaded; a picture over 1024 pixels on its long side is shrunk first, as in Ideogram's pipeline. The img2img picture is shown as Forge prepares it for the image model, resized to the output size by the job's resize mode; ImageStitch's pictures as you gave them. Writing one instruction took 4 to 8 seconds here (250 to 420 tokens, one or two 1024-pixel pictures). An answer that is not valid is written once more with another seed; if that fails too, or the pictures cannot be shown to the writer, the prompt is used as typed and the console says why in one line. The infotext gives the number of pictures the writer saw (`Expansion pictures`). With the official LoRA on the int8 ConvRot encoder, the path was checked against Transformers' own Qwen3-VL with the LoRA on both towers: the same request to the token, and the same next-token choice at 97.6 and 99.0 % of the positions of two edit answers.

**The LoRA, downloaded on first use.** With an Ideogram checkpoint selected and no magic-prompt LoRA in your LoRA folders, the Writer list offers *Magic Prompt (Ideogram 4.6): downloads on first use*, with the file's size (0.8 GB). Choose it: the extension downloads the LoRA once, in the background, from Ideogram's ComfyUI release on Hugging Face, [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) (`loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`), into `qwen3vl_8b/` of the first LoRA folder (`models/Lora/qwen3vl_8b/` unless `--lora-dir` says otherwise), checks it against its SHA-256, and lists it from then on. The status line above the Writer list and the console show the progress and name the LoRA's licence, the Ideogram 4.6 Non-Commercial licence, with its link; read it before you use the LoRA (see Licence below). A job started while the file is still arriving uses its prompts as typed and says so once in the console; the first job after the download uses Magic Prompt. Interrupt does not stop the download, and a download cut off by closing Forge goes on from where it stopped the next time. If it fails, the status line and the console say why and how to get the file by hand, and the refresh button lets it be tried again. The repository is gated: sign in on Hugging Face, accept its terms on its page, and start Forge with an `HF_TOKEN` of that account in its environment, or the download is refused. A mirror set in `HF_ENDPOINT` is used too; the extension never asks for a token. With **Settings > Prompt Expansion > Download missing files** off, nothing is downloaded and the entry is not offered; put the LoRA into a LoRA folder by hand, as below.

**By hand.** Put Ideogram's `magic_prompt_lora` folder, as it comes with Ideogram 4.6 dev's weights, into a LoRA folder, for example `models/Lora/qwen3vl_8b/magic_prompt_lora/`, or `--lora-dir` and `--lora-dirs` folders and their subfolders. It needs `adapter_model.safetensors` and `adapter_config.json`; `system_prompts.json` and `generation_config.json` are read when they are there. The files are recognised by their content, not by name. Press the panel's refresh button, and the Writer list gains an entry `Magic Prompt (Ideogram 4.6): qwen3vl_8b/magic_prompt_lora/adapter_model.safetensors`, named by its path below the LoRA folder. A single-file LoRA, such as the downloaded one or the converted one below, is found the same way.

**System prompts and sampling.** The LoRA was trained with Ideogram's system prompts and works only with them. Their text comes with the extension, unchanged (`lib_prompt_expansion/ideogram/system_prompts.json`, taken from [ComfyUI](https://github.com/Comfy-Org/ComfyUI), which publishes Ideogram's prompts under the GPL-3.0, see [NOTICE](NOTICE)), and is used when the LoRA file carries none, as with the official single file; prompts in the file's metadata or in a `system_prompts.json` beside it come first. The sampling the LoRA was trained with (temperature 0.7, top p 0.8, top k 20) is built in, and a `generation_config.json` beside the LoRA or in its metadata comes first. The extension ships none of the LoRA's weights.

The folder can also be made into one file of 0.84 GB instead of 1.68 GB, with the three JSON files inside it, so that it can be moved alone:

```
python -m lib_prompt_expansion.magiclora <the magic_prompt_lora folder>
```

Run it in the extension's folder with Forge's Python. It writes `ideogram4_magic_prompt_lora_fp16.safetensors` into the folder; move it into a LoRA folder. The values are rounded to fp16, which keeps the LoRA's small numbers about eight times closer to the original than bf16 would.

**The text encoder.** Qwen3-VL 8B files in int8 ConvRot (8.9 GB) and scaled fp8 work as they are: they contain the model's output head. Ideogram's own bf16 encoder has none; then the `lm_head.safetensors` of Ideogram's LoRA folder is used, found beside the LoRA or in a text encoder folder. Without it the panel says that the encoder cannot write.

**Do not use it as a `<lora:...>` tag.** Forge's LoRA tab shows the file as a card, but it is not a LoRA for the image model. As a tag Forge finds none of its layers and applies nothing (`LoRA mismatch` in the console), and the extension warns once per job. Choose it under **Writer** instead.

**In the panel.** Choose the Magic Prompt entry under **Writer**. The status line says whether it can run with the loaded checkpoint: only an Ideogram 4 checkpoint. On Ideogram 4.6 dev a job with an img2img picture or an ImageStitch image is an edit, and the writer writes the edit instruction from the pictures (see Edits above). The LoRA comes with its own system prompts and sampling (temperature 0.7, top p 0.8, top k 20), so Preset, Expansion prompt, Start with my prompt, Length, Temperature, Top p, Max new tokens and Thinking are hidden while it is the writer; they come back, with what you had in them, when you choose another writer. **Expansion seed** works as before, **Sampling** off gives one fixed caption per request, **Prompts per pass** and **Encode all prompts at once** as below. **Variety** and the **Min p** cut-off act on the first of Magic Prompt's two steps, the brief, where the scene is decided (and on an edit's one call); with Min p, Temperature is live for that step. The caption step keeps the LoRA's own sampling, so lettering and layout words are written as trained. In a test with Min p, the name in `a shop sign that says "Bäckerei Müller"` was left out of 2 or 3 of 16 captions, against none with Top p. The image's aspect ratio is part of the request, in lowest terms as Ideogram's pipeline sends it (1000 x 1016 is 125:127); the caption never changes the image size.

**What happens to the caption.** It is checked against the rules of Ideogram's caption format, with the aspect ratio and the element boxes taken out and the keys put in order, as Ideogram's pipeline does. A brief or caption that is not valid JSON, breaks the rules or is cut off at 4,096 tokens is written once more with another seed; if that fails too, the prompt is used as typed. The prose clean-up of the other writers does not apply. Lettering stays in its own script (Cyrillic, CJK) and is not escaped. LoRA tags go back at the end; weights such as `(red:1.3)` are taken out and not put back, since a caption has no place for them.

**Negative weights and NegPiP.** A phrase with a weight of zero or less, such as `(blurry, grainy:-1)` or `(fog:-0.5)`, is never shown to the writer, which would only write more about it. With [NegPiP](https://github.com/aoleg/neo-krea2-negpip) switched on for the job, these phrases go back after the caption as you typed them: `{...caption...} (blurry, grainy:-1) (fog:-0.5)`. NegPiP takes the caption as data and reads the weights in the text after it, and the caption's own encoding stays as it was, since the text encoder reads front to back. With NegPiP off they are left out, because Ideogram's text engine would read `(fog:-0.5)` as words to draw; the console says so. Expect a small effect. In a test on Ideogram 4.6 dev with a caption of about 1,500 tokens, a negative phrase did not take out what the caption itself describes (`(people, person:-1)` and even `-3` left both people in a scene whose caption describes them, and `(text, lettering, sign:-1)` kept the shop signs), and it changed a detail the caption did not ask for only slightly (a phone the caption had not asked for came out closer to the paperback it did ask for). Any text after the caption, with a weight of either sign, also shifted the picture's colours a little. The writer does not know what you negated and may put it into the caption; a negative phrase cannot overrule the caption.

A prompt that already is a JSON caption, also one followed by text such as these phrases, is used as typed. Inside the caption's strings, what Forge's prompt syntax would misread is changed: an upper-case `AND` becomes `&`, `|` becomes `/`, square brackets become round ones, and anything shaped like `<name:value>` is dropped. Forge's comment remover runs before this extension when the extension is installed under its own folder name (see Install); otherwise `#` colours in a caption would be taken for comments, and they are left out.

**Speed and memory.** Measured on an RTX 5090 with the int8 ConvRot encoder. Magic Prompt writes far more than a prose preset: a brief of up to 860 tokens, then a caption of 340 to 1,700 (about 650 on average), one token at a time. One prompt took 13 to 29 seconds. The prompts of a job are written side by side, so a pass costs about the time of its longest brief and caption: four prompts took 20 to 28 seconds, ten in one pass 39 seconds. Memory: about 5.5 GB above the encoder for four prompts, 7 GB for ten at full length; with less free memory a pass holds fewer prompts. The LoRA's side path costs 13 to 21 % per step over the plain encoder. Validity, on a list of twenty requests (short ones, lettering in three scripts, counts, a named style) at two seeds and five aspect ratios: 40 of 40 captions valid on the fp8 encoder and on int8 without its kernel, 39 of 40 with the kernel (the one miss was stopped by a loop guard that Magic Prompt no longer uses). A later run of twelve requests through the whole path gave 12 valid captions that kept 60 of the requests' 64 key words and every quoted piece of lettering (one split over two lines). The writer adds lettering nobody asked for: signs, labels or titles in 4 of the 8 captions whose request had none, and Ideogram 4 draws them.

**Infotext.** The caption is the prompt saved with the image, with `Prompt expansion: Magic Prompt`, the writer and the LoRA's file in `Expansion writer`, and what you typed in `Expansion source`. Pasting the caption back reproduces the image with the extension off.

**A pasted JSON prompt is kept whole.** sd-dynamic-prompts reads the braces of a JSON prompt as its own variant syntax and drops them, and Forge's comment remover cuts the prompt at the first `#` of a colour. Both run before this extension. So when the prompt as typed begins with a JSON object (a pasted caption, or a MOSS-Image layout), this extension puts the object back as typed afterwards, with the job's styles, and says so in the console. This happens whenever the extension is installed, with its panel on or off. Text after the object still goes through the comment remover. If that text uses Dynamic Prompts syntax (`{red|blue}`, `__wildcard__`), the prompt is left as Dynamic Prompts made it, with a note in the console. The same applies to a JSON negative prompt and to a hires prompt. If Dynamic Prompts or the comment remover runs after this extension, for example because its folder has another name, nothing is put back.

**Licence.** Ideogram 4.6's magic-prompt LoRA is part of Ideogram 4.6 dev's weights, under the [Ideogram 4.6 Non-Commercial](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) licence. In Ideogram's own summary: "It allows non-commercial use, and commercial use if your total annual revenue (including affiliates) is under US$1M. Offering the model to others as an API or hosting service is not covered and needs a separate agreement with Ideogram. The license also covers what you may do with generated images, so read it before you build on the model." That is Ideogram's summary; the licence text decides. The LoRA the extension downloads is under the same licence. The converter's output is a modified copy (rounded to fp16, in one file) for your own use under the same terms. The system prompts that come with the extension are Ideogram's; their text is the one ComfyUI publishes under the GPL-3.0, this extension's own licence (see [NOTICE](NOTICE)). The Magic Prompt code follows Ideogram 4.6's inference code, which is under the Apache License 2.0 (see [LICENSE-APACHE](LICENSE-APACHE)).

## Install

Clone into Forge Neo's `extensions` folder and restart the UI:

```
git clone https://github.com/aoleg/webui-prompt-expansion
```

Keep the folder name `webui-prompt-expansion`. Forge names an extension after its folder, and the rule that runs this extension after Dynamic Prompts and after Forge's comment remover is written for that name. A link (junction or symlink) to a folder elsewhere does not keep it: Forge follows the link to the real folder, does not find the extension there, and the rule no longer applies.

There are no extra Python packages.

## Use

Open the **Prompt Expansion** panel in txt2img or img2img, tick **Enable**, and generate as usual.

- **Writer**: what writes the expansion. *This checkpoint's text encoder* is the default; every file of your text encoder folders that can write is listed below it, by model and name (see [A writer of its own](#a-writer-of-its-own)), after a Magic Prompt entry for each copy of Ideogram 4.6's magic-prompt LoRA in your LoRA folders, or one entry that downloads it on first use (see [Ideogram 4: Magic Prompt](#ideogram-4-magic-prompt)). The panel opens with the writer you chose last time, and the line above the list says whether it can write. The refresh button beside the list reloads the writers and the presets and checks the loaded checkpoint again.
- **Preset**: a ready-made instruction for the encoder. Choosing one fills the box below. The panel opens with the preset you chose last time.
- **Expansion prompt**: the instruction itself. Edit it freely; what is in the box is what is sent. Your own prompt follows it as the request. `{words}` is replaced by the length. An edit lasts until the page is loaded again: the text is not saved, and the panel then shows the preset's own text. To keep an edited instruction, save it as a preset of your own (see Presets below).
- **Start with my prompt**: the expansion begins with your prompt, word for word, and continues it. Each preset sets this; it is off for the presets that rewrite or translate.
- **Length (words)**: how long the result should be. 0 uses the preset's own length. It is a guide, not a count.
- **Expansion seed**: -1 picks a new random seed for every job. Any other value is the seed of the first prompt; each next prompt of the job gets the next number.
- **Variety**: 0 is off. Above 0, each further picture of the same prompt in a job avoids the details the earlier ones already used: another colour, another place, another route number. The first picture keeps the writer's usual choices. 0.5 is a good start (see [Variety](#variety) below).
- **Advanced**: sampling on or off, temperature, the cut-off (Top p or Min p), the token limit, how many prompts are written side by side, thinking, and whether all prompts of a job are encoded at once.

**Expand now** writes the expansion into the prompt box at once, without generating, and **Restore** brings back the prompt you typed. It uses the panel as it is: the writer, the preset, the seed (with -1 a random one each time), and for an edit on Ideogram 4.6 dev the img2img picture at its own size and ImageStitch's pictures. A job whose prompt the button wrote uses the prompt box as it stands, also after you change it by hand, and writes one prompt for the whole batch; a typed prompt gets an expansion per image as before. Pressing the button again expands your typed prompt again; with the seed at -1 that gives another text. The typed prompt is kept in the page only: reloading the page forgets it, and nothing is stored in the browser.

Every image of a batch gets its own expansion, so one typed prompt gives a varied batch. The console shows one line per job, for example `[Prompt Expansion] 8 of 8 prompts expanded by Qwen3-VL 4B in 9.7 s, seeds from 1234`.

## Presets

| Preset | What it asks for |
|---|---|
| Faithful detail | Your prompt, continued with the look of each subject, materials, setting, framing and light. Adds no lettering. |
| Legible world | The same, and things that carry writing in real life get short, plausible text in capitals: a name, a route number with its destination, a plate. At most four pieces; in the language and script of the place. A bus, tram or trolleybus gets a random route number, shown with its destination above the windscreen; a car, truck or van gets a random plate; so they differ from picture to picture. |
| Soviet era | A photograph from the Soviet Union, 1950s to 1980s, rewritten as an archive caption: "A color photograph from the 1970s in Kiev, Soviet Union, of …", with plain visual detail: clothing, setting, camera angle and light. A mild preset: it adds only what the image model gets wrong on its own. Schoolchildren get the Soviet school uniform, vehicles, tractors and combines their models of the request's decade, with plates, route numbers and destinations, signs their text in Russian. |
| Photographic | A real photograph: camera distance and angle, lens, depth of field, light source, time of day. |
| Cinematic still | A single frame from a film: shot size, staging, light sources, colour palette. |
| Illustration | A drawn or painted artwork. Uses the medium you name, or picks one that suits the subject. |
| Attribute caption | A careful caption: colour, shape, size, texture, quantity and position of every object. |
| Tags to prose | Turns a comma-separated tag list into sentences without adding anything. |
| Translate and expand | Takes a prompt in any language and writes the expansion in English. Text you put in quotes stays in its original script. |
| Minimal polish | Fixes grammar and order, adds nothing, keeps the length. |
| Flux.3 upsampler | A caption in the form FLUX 3's own prompt upsampler was trained to write: the kind of picture first ("Full-color outdoor photograph, ..."), then scene, light and camera, each subject with its place in the frame, people with age, ethnicity, skin tone, hair and clothing, and every text in quotes. About 200 words. Meant for that upsampler as the writer; see below. |

Faithful detail, Legible world, Photographic, Cinematic still, Illustration and Attribute caption continue your prompt: the result starts with it, word for word. The presets do not ask the encoder for that. The extension puts your prompt at the start of the encoder's answer and the encoder goes on from there, which keeps your words exactly and stops it from saying them a second time.

All presets ask for plain statements of what is in the picture, the way a precise user types a prompt: what a thing is, its colour, its material, where it is. No story, no comparisons, no sounds or smells, no mood.

Presets are plain text files in `presets/`. To add your own, put a `.txt` file in `presets/user/` (create the folder). The file name is the preset's name. Two optional first lines: `# words: 150` sets its default length, and `# begin: request` ticks **Start with my prompt**. A user preset with the name of a shipped one replaces it.

**Soviet era** follows the colour mode of the request strictly. A request that says black and white, b&w, bw, monochrome, sepia or чёрно-белое gets no colour words at all (no "red pioneer tie" in a black-and-white picture; one the encoder writes anyway is taken out, with the tones kept); any other request gets the colours of the main things named, so that the image model does not fall back to black and white. The school clothes follow one form, written for one child or for several: "The schoolgirls wear dark brown dresses with black aprons, white collars and cuffs." and "The schoolboys wear dark navy school suits with light blue shirts." On festive days, on the first of September and for first-graders the aprons are white, with white hair bows, and the shirts are white; in the 1950s the boys wear grey school tunics with belts, in the 1960s grey wool school suits. A group of schoolchildren whose request names neither girls nor boys is described as girls and boys together. Pioneers wear red pioneer ties, at the end of each line ("white collars, cuffs and red pioneer ties"); Octobrists and first-graders wear none. Pioneers at a parade, a rally or a guard of honour, or in a festive pioneer uniform, wear the festive pioneer school uniform: white shirts and blouses, red pioneer ties, dark blue skirts and trousers and white hair bows. Everywhere else the word "uniform" is kept out, because MOSS-Image draws a uniform as a military one: in the request it becomes "school clothes" ("школьная форма" becomes "школьная одежда"), and in the encoder's text too. A piece the request names itself (a dress, an apron, a suit, a shirt, a tie, in any colour or none) is left to the request: a dress or an apron leaves out the girls' line, a suit the boys' line, a shirt only the shirt, and none of its colours is changed. Each kind of vehicle the request names gets its own line: the models of the request's decade (GAZ-21 Volga, VAZ-2101 Zhiguli, LiAZ-677, ZiU-9 trolleybus and so on), a plate in the format of the decade in Cyrillic letters for cars, buses and trucks (two letters and four digits in the 1950s, "47-19 ЛДА" from the 1960s to the 1980s), and for a bus, trolleybus or tram the route number and a destination by name (drawn from ten, such as "ВОКЗАЛ") above the windscreen; a street gets the car line. Every taxi has a "ТАКСИ" sign on its roof, in colour and in black and white. In a colour picture it is yellow unless the request names its colour, and a taxi the encoder painted another colour is repainted yellow in its text. A pioneer's neckerchief or scarf counts as the tie. A plate is given to the encoder as a value on the bumper (`Give the car the plate "05-18 ЮГЗ" on its bumper.`); stated as a rule, the encoder copied the rule and left the plate out. A bus request hears nothing about trolleybuses or trams, and a trolleybus that the encoder calls "the bus" is called a trolleybus again. Tractors (Belarus MTZ, DT-75, T-150K, K-700 Kirovets) and combines (SK-4, SK-5 Niva, Don-1500) are named by the models of the decade as well. A shop has one sign, one Russian word; a pavilion or exhibition hall has one above its entrance ("КОСМОС" at the Space pavilion); a May Day banner reads one of four slogans, other demonstrations one of four others. A count is one number: "approximately twenty" becomes "twenty", "several" three and "a few" two. All text is in Russian unless the request names another language, and appears only where the request names it, on plates, above windscreens and on shop and pavilion signs. A request that names a Soviet city (Moscow, Leningrad, Kiev, Minsk, Riga and about forty more, in English or Russian) opens with "in [city], Soviet Union". The decade must be in the request ("1970s", "70s", "1975", "1970-е") for the vehicles and uniforms of that decade to be described. The preset describes no buildings.

A preset file can also steer what goes into the encoder and what comes out of it, without any code:

- **Blocks for some requests only.** Lines between `# if: black and white, b&w, bw, sepia` and `# end` go to the encoder only when the request contains one of the terms; `# else` starts the lines for all other requests, and blocks can sit inside blocks. A term matches whole words in any case; `school*` matches every word that begins with "school". Each request in a batch gets the instruction that fits it, so the encoder never sees a rule it would apply to every picture. A term written `!boy*` holds when the request has no such word: `# if: girl*, !boy*` means girls are named, or no boys are. Groups joined by ` & ` must all hold: `# if: pioneer*, пионер* & parade*, rally` means pioneers at a parade or a rally, and its `# else` is every other request (the spaces around `&` matter, so `b&w` stays one term).
- **What must be said.** Lines between `# add if missing: dress, dresses, apron*` and `# end` never go to the encoder. After the expansion they are put at the end of the text when it contains none of the terms. Soviet era uses this for the school uniform: a group of schoolchildren whose text describes only the boys' suits gets "The schoolgirls wear dark brown dresses with black aprons, white collars and cuffs." added (in tones for a black-and-white picture), and the other way round; a schoolgirl alone gets only the girls' line. The console line of the job says "a missing description was added".
- **Rewrites.** `# replace in request: *children => *children, *boys and *girls` changes the request the encoder gets: "a group of schoolchildren" would go to it as "a group of schoolchildren, schoolboys and schoolgirls". A `*` stands for the rest of a word and is carried into each `*` of the replacement; the words match in any case, and a match that begins with a capital keeps it. `# replace in answer: "TAXI" => "ТАКСИ"` changes the encoder's text after the clean-up; Soviet era uses such rules for Cyrillic signs and to keep the uniform colours exact. Both work inside `# if:` blocks, which look at your prompt as typed. In a pattern `{colour}` stands for a colour with its shade ("dark blue", "cream-colored", "red-and-white"): `# replace in answer: {colour} Volga taxi => yellow Volga taxi`. Inside an `# add if missing:` block a `# replace in answer:` rule runs only when that block is used: Soviet era turns "each child wears a navy suit" into "each boy wears a navy suit" only when the text has no dress or apron, and then adds the girls' uniform. Your prompt as typed is what goes into the infotext.
- **Values.** `# set: tie = and a red pioneer tie` gives `{tie}` that value in every line and addition, when the blocks around the `# set:` line hold for the request; otherwise `{tie}` is left out, with its space (also the space before ",", "." and ";"). When several `# set:` lines for one name hold, the last one counts, so a default can come first and a later block can change it. A value may hold other values: Soviet era sets `{red}` to "red" only in colour, so `# set: tie = and a {red} pioneer tie` gives "and a pioneer tie" in black and white. It sets the tie only for requests that name pioneers (not Octobrists, not a tie of your own), so "The schoolboy wears {suit} {shirt} {tie}." becomes "The schoolboy wears a dark navy school suit with a light blue shirt and a red pioneer tie." A small encoder copies such a line for each child; a rule of its own ("Pioneers wear a red pioneer tie") reached only the boy.
- **Random samples.** `{random:47-19 ЛДА}` is replaced, for every request, by a new value of the same form (each digit by a random digit, each Cyrillic or Latin capital by a random capital of the same alphabet), `{number:2-99}` by a number in that range, and `{pick:ЦЕНТР|ВОКЗАЛ|СТАДИОН}` by one of its choices (a word, not a number: it stays when your prompt brings a number of its own). A small encoder copies the sample it is given, so plates and route numbers then differ from picture to picture instead of coming out as "12", "42" or "AAA 123" again and again. The values follow the Expansion seed, so a fixed seed gives the same text again; with Sampling off they are always the same. A prompt that gives a number of its own ("bus on route 40", "plate 12-34 МКА") gets no samples: every sentence that carries one is left out, so your number is kept. Years, decades, ages and model names ("1970s", "70-е", "7-year-old", "GAZ-21") do not count as numbers of your own. Put a sample in a sentence of its own, so that nothing else is lost with it.

Writing your own instruction for a 4B to 9B model, as measured on these encoders:

- **Four short parts** work best: who writes ("You turn a short image request into one text-to-image prompt, written the way a precise, experienced user types it."), what to write and how long, what to use and what never to do, and how to answer ("Answer with the prompt only").
- **Say what the text never does** in one sentence ("it never tells a story, never compares one thing to another, and never mentions sounds, smells, feelings, mood or atmosphere"). In this frame that worked; the same list as a loose "leave out…" did not.
- **Give no examples of content.** A small model copies them: "for example anime, watercolour" turned photo prompts into watercolours, and "a bus gets a route number and destination" put a passing bus into more than half of the street scenes that had none. Name the kind of text or detail you want, not a thing that carries it.
- **One number per sentence.** "At most six pieces of text, each of four words or fewer" gets the two limits mixed up.
- **Do not ask it to begin with your prompt**; tick **Start with my prompt** instead.
- **Put a rule for some pictures in a block.** A rule about school uniforms, said to every request, put school uniforms on adults in a kitchen; inside `# if: school*, pioneer*` it never did.

## How it behaves

- **Batches.** All prompts of a job are written together, in passes of up to "Prompts per pass" (default 10). A pass takes about as long as a single prompt, so a batch of 8 costs the time of one. If your batch is larger than the pass size, raise the pass size rather than wait for a second pass.
- **Batch count.** Forge encodes the prompts of one batch at a time, so with a text of its own for every image it would need the text encoder again for each image, and on a card that cannot hold the image model, the encoder and the VAE together that means reloading models every time. With *Encode all prompts at once* (on by default) all prompts of the job are encoded right after the first one, through Forge's own encoding and into Forge's own cache; the encoder is then loaded once per job. It stands down, and says so in the console, when the prompts carry weights, when the job has an input or reference image, and with hires fix; then Forge encodes one image at a time as before.
- **Dynamic Prompts and wildcards** are resolved first; the encoder only sees the final text of each image.
- **LoRA and other `<name:value>` tags** are taken out before the encoder sees the prompt and put back at the end.
- **Weights** such as `(red car:1.4)`, `((fog))`, `[crowd]` and `(dress:-1)` are taken out before the encoder sees the prompt and marked again in the expanded text: a phrase the text kept is wrapped again where it first occurs, a phrase whose words moved apart gets each word wrapped, and a phrase the text lost is added at the end. A phrase with a weight of zero or less (NegPiP's "less of this") is never shown to the encoder, which would only write more about it, and goes to the end as typed. When your prompt uses a weight with a number, brackets the encoder writes itself are escaped (`\(aside\)`) so that they are not read as weights. Forge Neo itself treats brackets as plain characters for the models listed above; weights act through an extension such as [NegPiP](https://github.com/aoleg/neo-krea2-negpip). With Forge's Emphasis setting on "None" the extension leaves them alone as well.
- **Sounds and smells** are removed for certain when the expansion prompt says the text never mentions them (all presets that describe a picture do): the sentence goes, or only the clause if the rest of the sentence shows something. Quoted lettering and your own words are never removed.
- **Absence statements and inferences** are removed the same way when the expansion prompt forbids them ("never says that something is absent", "never vague statements, interpretations"; Soviet era does): a sentence such as "No people are visible in the frame." or "The image shows only visible elements without interpretation." goes, and so do clauses such as ", with no other cars in the frame", ", indicating sunlight from the right" and "typical of the era". A small encoder pads a sparse scene with them even when told not to; in a test of 1,200 Soviet era texts on the MOSS-Image encoder they were in 327 and 320 texts before this step and in 11 and 20 after it. The first sentence, quoted lettering and your own words are never removed.
- **The negative prompt** is never touched.
- **Hires fix** uses the expanded prompt, unless you typed a separate hires prompt.
- **Infotext.** The prompt saved with the image is the expanded one, so pasting it back reproduces the image with the extension off. Four keys are added: `Prompt expansion` (the preset), `Expansion writer` (the model that wrote, with its file when it is a writer of its own), `Expansion seed` and `Expansion source` (what you typed). With Variety above 0, `Expansion variety` holds its value; with the Min p cut-off, `Expansion sampling` holds Min p and the temperature.
- **Nothing can break a generation.** If the encoder refuses, returns nothing, or the run is interrupted, the image is generated from the prompt as typed.

The answer is cleaned before use: introductions and Markdown are removed, a text cut off by the token limit is trimmed to its last full sentence, and a sentence that drifts into another writing system is dropped. A small model sometimes locks onto one word and repeats it; that is detected, and the text before it is kept.

Three more guards keep a weak answer from costing you the picture:

- **Your prompt comes first.** With **Start with my prompt** the encoder's answer is begun with your prompt, so it cannot be lost. Should it be missing all the same (with thinking on, the answer starts with the reasoning), it is put in front when the answer has lost any of its content words or its quoted lettering. An answer that ends right after your prompt is not accepted: the encoder must add something.
- **Length.** An answer longer than 1.5 times the length asked for is cut back to it, at a sentence end, or at a clause when the text is one long sentence.
- **Self-talk.** If the encoder breaks off and starts commenting on its own writing ("Wait, let me try again"), the text is cut there.

A few things in a written paragraph would be misread by the web UI's own prompt syntax, so they are changed: an upper-case `AND` becomes `&` inside quoted lettering and `and` elsewhere; square brackets become round ones.

### Variety

The writer gets a seed of its own for every picture, but a seed changes the wording far more than the choices: one prompt written eight times can give eight green trams on route 14. **Variety** steers each further picture of the same prompt in a job away from what the earlier ones wrote. Each word start and each number they used is made less likely, and more so the more of them used it. The first picture keeps the writer's usual choices. Your own words, quoted lettering, the numbers you typed and small words such as "the" or "with" are never steered, and neither is the middle of a word, so spelling is safe. Variety works with Sampling on or off; with Sampling off, a job of eight gets eight different texts, and the same eight again next time.

**Cut-off** (under Advanced) decides which words the writer samples from. *Top p* is the default and the way these models are tuned: the 20 likeliest words at temperature 0.6, cut at Top p. *Min p* samples at temperature 1 from every word at least Min p (default 0.05) times as likely as the likeliest. Min p alone spreads the texts about as much as Variety 0.25; both together spread them most.

**Measured** on six prompts, each written eight times in one job, at two seeds, on Qwen3-VL 8B (Ideogram 4's encoder), Qwen3-4B and Qwen3.5 9B. The share of content words two texts of the same prompt have in common (Photographic on Qwen3-VL 8B) went from 32 % to 21 % at 0.5 and 16 % at 1; the number of different main colours among the eight went from about 2.6 to 4. Every text was still written, the prompts' own words were kept, "a red car" stayed red, and quoted lettering came out letter for letter. A job takes 5 to 15 % longer with Top p, 10 to 20 % with Min p. On a small writer Variety has a cost: at 1, Qwen3-4B ran two words together ("thesnowy", "olivegreen") in 8 of 100 texts, against 3 at 0 and 5 at 0.5. Qwen3.5 9B did so in 2 of 100, Qwen3-VL 8B no more often than without Variety.

## Speed and memory

Measured on an RTX 5090, encoder only, ten prompts in one pass, about 150 words each:

| Encoder | File | Time for 10 prompts | With both speed-ups off | Extra VRAM while writing |
|---|---|---|---|---|
| Qwen3-4B | fp16 | 4.2 s | 5.8 s | about 2.5 GB |
| Qwen3-VL 4B | scaled fp8 | 3.1 s | 8.6 s | about 3 GB |
| Qwen3-VL 4B (P-Image-OSS, stock) | int8 ConvRot | 2.8 s | 8.3 s | about 3 GB |
| Qwen3-VL 8B | int8 ConvRot | 2.9 s | 8.9 s | about 2.5 GB |
| Qwen3-8B | fp8 mixed, with its own head | 4.2 s | 7.7 s | about 3.6 GB |
| Qwen3.5 9B | int8 ConvRot | 3.4 s | 10.0 s | about 3.8 GB |
| Molmo2-8B (a writer of its own) | int8 ConvRot | 3.7 to 4.3 s | 11.5 s | about 2.2 GB, and 9.4 GB for the model itself |

The extra memory (the output table and the cache of the pass) is released when the job's prompts are written, before the image model starts. A single prompt takes nearly as long as ten. A writer of its own is not part of the checkpoint, so its whole model counts as extra; the first job with it also reads the file and moves it to the GPU (7 to 11 s more here).

A text is written one token at a time, and every token is a trip through the whole encoder: one to two thousand small GPU operations. Started one by one from Python they keep the GPU waiting; it was busy a third of the time, at about 125 W. Two things remove that:

- **A recorded step.** When the encoder has read your prompt, one such trip is recorded as a CUDA graph and replayed for every further token. The GPU is then busy all the time. The numbers are the same as without it; on Qwen3.5 the last bit of rounding can differ, which changes a word now and then, as another seed would.
- **The int8 kernel.** Forge runs an int8 text encoder by converting each weight to bf16 on every call, which is right for the conditioning and slow for writing. While a text is written, int8 ConvRot encoders go through the int8 kernel that Forge uses in its int8 image models, which reads the weights as they are stored. The activations are quantised as well, so the wording of an expansion comes out slightly different: measured with the same text fed to both, the next word was the same in 95 to 98 places of 100, and elsewhere it was the other path's second choice. The conditioning of your image is not affected, because Forge encodes the finished prompts its own way.

**On a smaller GPU.** When the text encoder does not fit on the GPU whole, Forge keeps some of its layers in RAM and brings them over for every token, and the recorded step cannot be used. The extension then leaves the encoder's word table in RAM (1.2 GB for Qwen3-VL 8B in bf16, 0.6 GB in int8), looks up the rows each token needs there, and, for a request without pictures, leaves the vision tower (0.6 GB) out too, so that the layers fit. Both go back when the prompts are written. Simulated on the RTX 5090 with Forge's `--reserve-vram`, Magic Prompt with Qwen3-VL 8B int8 ConvRot and Ideogram 4.6 dev loaded (no smaller card was available to test):

| GPU memory free | One caption | Four captions |
|---|---|---|
| about 8 GB, before 1.2.0 | 162 s (7 tokens a second) | 409 s |
| about 8 GB, 1.2.0 | 22 to 28 s (50 tokens a second) | 32 s |
| about 12 GB, either version (the encoder fits) | 15 to 21 s (62 to 65 tokens a second) | 25 to 26 s |

It stands down when a LoRA of the prompt patches the word table or the vision tower, and for an encoder whose output table is its word table. The console says when it is used, once.

Both speed-ups stand down by themselves, with one line in the console, where they cannot be used: the recorded step needs a CUDA GPU with the whole layer stack on it. With Forge's `--cuda-stream` the side streams are switched off while a text is written (nothing is being moved then) and on again after. The job's console line gives the speed in tokens a second, and says "written token by token" with the reason when the recorded step could not be used. Both can be switched off under **Settings > Prompt Expansion**. An *Expansion seed* gives the same text again only with the same two settings.

## What to expect from each encoder

With the shipped presets all six write plain, usable text. In the last calibration (nine presets, twenty prompts each) the number of texts with a sound or smell was 0 or 1 of 180 on every encoder, and texts with a mood word were 0 to 9.

- **Qwen3.5 9B (MOSS-Image)** follows the instruction most closely and writes the best text. It is the slowest. Its reasoning mode is switched off: it reasons at great length and did not finish within 1,500 tokens in testing. With *Legible world* it finds something to write on in nearly every scene, also in a still life.
- **Qwen3-VL 8B (Qwen-Image 2.1)** is close behind: on length, always ends cleanly.
- **Qwen3-VL 4B (Krea 2)** writes well and stays on the rules. It likes to continue your prompt as one long chain of clauses rather than in separate sentences.
- **Qwen3-8B (FLUX.2 Klein 9B)**, with its own output head, is as dependable as Qwen3-VL 8B. Thinking works on it. Through a borrowed head (see above) about one text in ten does not come to an end by itself and is cut back to the length.
- **Qwen3-4B (Z-Image, Klein 4B)** keeps your subjects and lettering and now stays plain, but it is the least obedient: with *Legible world* it writes only about a third of its lettering in capitals and adds text to scenes that have nothing to write on, and now and then it runs into a loop (the text before the loop is kept).
- **Pruna's P-Image-OSS encoder** (formerly P-H3-Image) is the weakest writer. It is a Qwen3-VL 4B retrained for the image model: in a few texts of a hundred it breaks off and starts talking to itself (the text is cut there, and when too little is left the prompt is used as typed). With *Legible world* its lettering is mostly invented words ("SARVAN", "BANJAL"), a route number is rare and a destination rarer, and it gets a fact wrong now and then: in the author's test two of ten trams were given rubber tyres by the text, and MiniMax-H3-Image drew them so. The stock encoder built as described above writes like Krea 2's: real names in the language of the place, and every text usable.

- **Molmo2-8B (a writer of its own)** was not part of that calibration; it was read on about twenty texts with *Faithful detail* and *Legible world*, without an image model behind it. It writes like the caption model it is: short, plain statements of what a thing is, its colour, its material and where it is, then the camera and the light; the texts were 90 to 210 words for 150 asked. With *Legible world* it gave a bus a route number and a destination in capitals. Two habits: a prompt typed without a capital is continued without capitals, sentence after sentence, and now and then a detail is wrong (a tram was given rubber wheels).

No refusals were seen with ordinary prompts. A stock model may still decline some; then the prompt is used as typed.

## Limits

- With Variety above 0, a picture's text depends on the pictures before it in its job: a picture remade alone, with its own expansion seed, gets another text. The infotext holds the text that was used, so pasting it back with the extension off reproduces the picture.
- The expansion is not reproducible across batch sizes. The same job with the same expansion seed gives the same text; the same prompt in a batch of 4 and a batch of 8 may not. The infotext holds the text that was used.
- Prompt editing (`[a:b:0.5]`, `[a|b]`) and `BREAK` in your own prompt are given to the encoder as plain text and will usually not survive the rewrite. A negative phrase keeps the encoder from being told about a thing; it cannot stop the encoder from writing about it unasked.
- Reference images are shown only to Magic Prompt, for an edit on Ideogram 4.6 dev. The presets and the other writers write from the text alone, in img2img and edit workflows too.
- Magic Prompt's edit call shows the writer every reference picture, also those that the Ideogram extension leaves out for the image model when the references exceed its token budget. With inpainting's "Only masked" the writer sees the whole picture, not the masked crop.
- Qwen-Image (Qwen2.5-VL), ERNIE-Image (Ministral 3), Lumina 2 and Anima are not supported.

## Credits

Magic Prompt is Ideogram's work. From [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev): the magic-prompt LoRA weights, under the Ideogram 4.6 Non-Commercial licence. From Ideogram 4.6's [inference code](https://github.com/ideogram-oss/ideogram4.6): the two-call pipeline that writes a brief and then the caption from it, the sampling settings, and the rules of the caption format that `jsoncaption.py` follows. The LoRA's system prompts are Ideogram's as well; their text is included as [ComfyUI](https://github.com/Comfy-Org/ComfyUI) publishes it (GPL-3.0, see [NOTICE](NOTICE)). This extension is an unofficial community project, not affiliated with, sponsored by or endorsed by Ideogram.

Leaving the word table and the vision tower in RAM on a smaller GPU is an idea of eduardoabreu81's [Ideogram for Forge Neo](https://github.com/eduardoabreu81/ideogram-forge-neo).

The idea of using the image model's own text encoder for prompt expansion comes from [ComfyUI-SingleEncoderEnhancer](https://github.com/Magirad/ComfyUI-SingleEncoderEnhancer); the sentence trimming is adapted from it. The sampling filters follow ComfyUI's text generation. Both are GPL-3.0, and so is this extension. See [LICENSE](LICENSE).

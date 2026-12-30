## Introduction to Printing AI Images

On screen, the image is perfect. The light falls just right, the colours glow and the texture of the paper you prompted almost feels real. Then the poster comes back from the printer: soft at the edges, the blue gone grey, a thin white line along one side and the title nearly cut off. Same image, two very different objects. The difference is not the AI. It is the twenty minutes of preparation between the screen and the press.

Exhibition posters teach this the expensive way. A screen shows light; paper reflects it. A screen forgives a small file; a print at A2 shows every missing pixel. This cheat sheet is a routine to follow every time, written so you can keep it open next to your work.

You will learn how to work out the pixels a print really needs, how to fix artefacts before you upscale, which upscaler to use and what no upscaler can fix, how to move from RGB to CMYK and soft-proof on screen, how to add bleed, a safe zone and crop marks, which files printers want, how to run a cheap test print, and what to write in the credit line when the poster hangs in a gallery. A one-page checklist closes the guide.

### Who This Cheat Sheet Is For

This guide is for illustrators, designers, photographers, students and small studios who generate images with tools such as Midjourney, Stable Diffusion, ComfyUI or an image feature inside a design app, and who need those images printed as posters, flyers, prints or exhibition panels. No code is required; there are two small optional snippets for people who like the command line.

### What You Need

- **Your generated image**, saved at the largest size the tool offers (PNG if possible, not a screenshot).
- **An image editor with colour management**: Photoshop, Affinity Photo, GIMP or Krita all work.
- **The printer's specification sheet**: paper size, bleed, colour profile and preferred file format. Ask for it before you start; every printer has one.
- **A desk printer or a cheap local print shop** for test prints.

The running example: an A2 poster for a small (made-up) print fair, "Encre & Lumière", built from a square AI image of ink drops in morning light.

## The Print-Ready Workflow at a Glance

| Step | What you do | Why it matters |
|---|---|---|
| 1. Pixels | Size times DPI gives the pixels you need | Too few pixels prints soft |
| 2. Repair | Fix hands, text and repeats at the original size | Upscaling enlarges mistakes too |
| 3. Upscale | Enlarge to the target size with one good upscaler | Gives the printer enough pixels |
| 4. Colour | Soft-proof, then convert or hand over RGB as asked | Screens show colours paper cannot |
| 5. Bleed | Extend the image past the trim, keep text in the safe zone | No white edges, nothing cut off |
| 6. File | Export PDF/X or TIFF to the printer's spec | The press reads it as you meant |
| 7. Test | Print a strip or a scaled proof and look at it | Cheap mistakes instead of costly ones |
| 8. Credit | Write the credit line and check the licence | Honesty with your audience |

Petit à petit: take the steps in this order. Each one protects the next.

## Step 1: Work Out the Pixels You Need

Printers talk about DPI (dots per inch, often used loosely for pixels per inch). The rule is simple:

**pixels needed = print size in inches x DPI**, or **print size in mm / 25.4 x DPI**.

- **300 DPI** is the classic target for prints seen up close: flyers, postcards, art prints, books.
- **150 DPI** is usually enough for posters seen from a metre or more. Many large-format printers accept 150 DPI for A2 and A1.
- Billboards and banners seen from far away go lower still. Your printer will tell you.

### Pixel Sizes for Common Formats

| Format (mm) | At 150 DPI (px) | At 300 DPI (px) |
|---|---|---|
| A4 (210 x 297) | 1240 x 1754 | 2480 x 3508 |
| A3 (297 x 420) | 1754 x 2480 | 3508 x 4961 |
| A2 (420 x 594) | 2480 x 3508 | 4961 x 7016 |
| A1 (594 x 841) | 3508 x 4967 | 7016 x 9933 |
| 50 x 70 cm (500 x 700) | 2953 x 4134 | 5906 x 8268 |

These are trim sizes. Bleed adds a little: with 3 mm on every side, an A2 at 150 DPI becomes 2516 x 3543 px.

### What Your Generator Gives You

Compare this with what comes out of the tool. A square Midjourney image comes out at 1024 x 1024 pixels, and its Upscale (Subtle) or Upscale (Creative) button doubles that to 2048 x 2048. Many local Stable Diffusion workflows generate at around one megapixel too. At 300 DPI, 2048 pixels print only about 17 cm wide; at 150 DPI, about 35 cm. So for anything bigger than A4 you will almost always need a dedicated upscaling step.

Check the real size of a file before you trust it:

```python
from PIL import Image  # pip install pillow
im = Image.open("ink-drops.png")
print(im.size)              # (width, height) in pixels
mm = 420                    # target width in mm (A2)
print(round(mm / 25.4 * 150), "px needed at 150 DPI")
```

### Watch the Shape, Not Only the Size

A square image does not fill an A-series page (ratio about 1 : 1.41). Decide now: crop, extend the canvas with outpainting or generative expand, or design a layout where the square sits on a coloured field. Generate in the right aspect ratio from the start when you can (for example `--ar 2:3` in Midjourney, which is close to A-series once you add a little canvas). Extending later is possible, but each extension is a new place for artefacts.

## Step 2: Fix Artefacts Before You Upscale

An upscaler is a magnifying glass. A six-fingered hand at 1024 pixels becomes a very sharp six-fingered hand at 8000 pixels. Repair first, at the original size, where fixes are quick and the AI tools work best.

Look at the image at 100 % and at 200 %, section by section, and hunt for these:

- **Hands and feet**: extra or fused fingers, joints bending the wrong way.
- **Text and lettering**: fake letters, misspelled words, signatures that look like real artists' signatures. Remove all generated text and set real type in your layout software instead. Type from the image will never be crisp enough for print.
- **Repeated textures**: the same pebble, leaf or brush mark copied in a grid. At poster size the eye finds the pattern immediately.
- **Melting edges**: objects that blend into each other, earrings that become hair, chair legs that vanish.
- **Faces in the background**: small distorted faces in crowds look disturbing in print.
- **Halos and seams**: soft glows around subjects and visible joins from earlier inpainting or outpainting.

How to fix them:

1. **Inpaint** the area with your generator (Vary Region in Midjourney, inpainting in Stable Diffusion or ComfyUI, generative fill in your editor) with a short, specific prompt: "a relaxed open hand, five fingers".
2. **Clone and heal** small repeats and seams by hand. This is old craft, and it still works best for tiny things.
3. **Paint over** with a brush when nothing else gives the right shape. Your hand on the image is also part of your authorship.

Save this repaired file as your master: `ink-drops_master_1024.png`. Never overwrite it.

## Step 3: Upscale Honestly

### Your Two Families of Upscalers

| Option | Examples | Strengths | Watch out for |
|---|---|---|---|
| Built-in tool upscalers | Midjourney Upscale (Subtle or Creative), upscale features in Adobe Firefly and Photoshop | One click, matched to the generator's look | Limited size (Midjourney stops at 2x), may add or change detail, check what your plan allows |
| Local open upscalers | Upscayl (free desktop app on Windows, macOS and Linux, built on Real-ESRGAN), Real-ESRGAN itself, upscale models in ComfyUI | Large factors (4x and more), runs offline, free, you can compare models | Needs a capable graphics card for speed, some models over-sharpen or paint "plastic" skin |
| Classic resampling | Bicubic or Lanczos in your editor (Image > Image Size in Photoshop, Image > Scale Image in GIMP) | Predictable, never invents detail | Soft at large factors |

For the A2 example poster at 150 DPI you need 2516 x 3543 px with bleed. One workflow that works: Midjourney Upscale (Subtle) to 2048 px, then a 2x pass in Upscayl (4096 x 4096 px), then crop to the poster's shape (or extend the canvas, as in Step 1) and resample down to the exact size.

If you like the command line, Real-ESRGAN's portable build runs like this:

```bash
realesrgan-ncnn-vulkan -i ink-drops_master_2048.png -o ink-drops_4x.png -n realesrgan-x4plus
```

In ComfyUI, the same idea is a **Load Upscale Model** node feeding an **Upscale Image (using Model)** node.

### Tips That Save Prints

- **Test two or three models on a crop** of the most important area (a face, a texture) before upscaling the whole image.
- **Prefer two moderate passes to one huge one**, and resample to the exact target size at the end.
- **Zoom to 100 % after upscaling**: look for crawling textures, waxy skin, invented patterns in hair and fabric.
- **Keep the "creative" upscale for textures, not faces or products** that must stay exactly as approved.
- **Sharpen last and lightly**, after colour conversion, and judge it on a test print, not on screen.

### What Upscaling Cannot Fix

- **Wrong composition or crop.** More pixels do not move a subject away from the edge.
- **Artefacts you left in.** See Step 2.
- **Motion blur or a soft focus you chose on purpose.** It will stay soft, only larger.
- **Heavy JPEG compression blocks.** Some models smooth them, but they also smear fine detail. Always start from a PNG.
- **Generated text.** Replace it with real type.

## Step 4: Colour: RGB, CMYK and Soft-Proofing

Your screen mixes light in RGB. An offset press mixes cyan, magenta, yellow and black inks (CMYK) on paper, and paper cannot reach the brightest screen colours. Electric blues, neon greens, deep purples and glowing oranges are the usual victims. AI images love exactly those colours.

### First, Ask Which Colour the Printer Wants

- **Offset and most digital presses**: usually CMYK, converted with a specific profile. In Europe common profiles are PSO Coated v3 (FOGRA51) for coated paper and PSO Uncoated v3 (FOGRA52) for uncoated; older specs still ask for Coated FOGRA39. In the US, GRACoL 2013 is common.
- **Fine-art inkjet (giclée) printers**: often prefer RGB files (sRGB or Adobe RGB) and convert themselves, because their inks reach colours CMYK presses cannot.
- **Online print services**: read their upload page; many accept RGB PDFs and convert automatically, which is convenient but leaves the result to chance.

### Soft-Proof Before You Convert

Soft-proofing shows on screen roughly how the print will look.

1. Calibrate your monitor if you can, and turn its brightness down: most screens are far brighter than paper under room light.
2. In Photoshop, choose **View > Proof Setup > Custom** and pick the printer's profile; toggle **View > Proof Colors** (Ctrl+Y or Cmd+Y) to compare. **View > Gamut Warning** marks colours the profile cannot print. In GIMP, choose the printer's profile as the soft-proofing profile, then switch on **View > Color Management > Proof Colors**.
3. Adjust while proofing: lower the saturation of out-of-gamut areas a little, lift shadows that block up, check skin tones.
4. When the printer wants CMYK, convert a copy with **Edit > Convert to Profile**, using the exact profile from their spec. Keep your RGB master.

### Blacks and Small Details

- Large dark areas look richer in a "rich black" mix of CMYK than in black ink alone, but too much total ink can smudge or dry badly. Use the printer's recommended mix and total ink limit.
- Body text and thin lines should be pure black (K only) so they stay sharp.
- Very fine pale lines and tiny dots can disappear on uncoated paper. Thicken them a little.

## Step 5: Bleed, Trim, Safe Zone and Crop Marks

A guillotine never cuts perfectly. These three lines protect you.

| Line | What it is | Typical value |
|---|---|---|
| Bleed | The image extends beyond the final edge, then gets cut off | 3 mm per side in Europe, 1/8 inch (about 3.2 mm) in the US; some large-format printers ask for 5 mm or more |
| Trim | The final size of the poster | A2 = 420 x 594 mm |
| Safe zone | A margin inside the trim where nothing important goes | At least 3 to 5 mm; 10 mm or more is safer on posters |

How to set them up:

1. Create the document at the **trim size** in your layout tool (InDesign, Affinity Publisher, Illustrator, Scribus, or Canva's print options) and set the bleed in the document settings.
2. Place the upscaled image so it **fills the bleed area**, not only the trim. If your image is short by a few millimetres, extend the canvas with generative expand or clone the edges. Never stretch.
3. Keep **all text, logos and faces inside the safe zone**.
4. On export, switch on **crop marks** and **use document bleed settings**. Crop marks sit outside the bleed and show the cutter where to trim.

A white hairline along one edge of a print almost always means the image stopped at the trim line instead of the bleed line.

## Step 6: File Formats Printers Want

| Format | When to use it | Settings that matter |
|---|---|---|
| PDF/X-4 | The modern default for most printers | Keeps live transparency and layers, accepts RGB or CMYK with an output intent (the profile); fonts embedded |
| PDF/X-1a | Older workflows and some newspapers | CMYK and spot colours only, transparency flattened |
| TIFF | Single images, fine-art prints, photo labs | Flattened, LZW or ZIP compression, 8 or 16 bits, the profile embedded |
| JPEG | Only if the printer asks | Highest quality; never edit and resave it repeatedly |
| PNG | Your masters, not the printer | Great for editing, rarely accepted for press |

Before you send, open the PDF and check: the page size includes bleed, crop marks are outside it, fonts are embedded, the image is at the effective DPI you calculated and the colour profile is the one on the spec. Name the file clearly: `encre-lumiere_A2_bleed3mm_PSOcoatedv3.pdf`.

## Step 7: The Test-Print Routine

A test print costs a few euros. A reprint of fifty posters costs a weekend.

1. **Detail strip at 100 % scale.** Crop a strip through the most important area (face, texture, title) at the real print size and print it on A4. This shows sharpness and upscaling artefacts honestly.
2. **Scaled full proof.** Print the whole poster scaled to A4 or A3 to judge composition, the safe zone and the title.
3. **Look under the right light**: daylight or neutral room light, at the real viewing distance. For an A2 poster, step back one or two metres.
4. **Compare with the soft proof.** If the print is much darker, lower your screen brightness and lift the shadows.
5. **Mark changes on the paper** with a pen, fix them in the master, export a new version with a new number (`_v2`).
6. **For an important run, ask the printer for a hard proof** on the final paper. Many offer one for a small fee.

Your desk printer is not the press, so treat it as a sharpness and layout check, and the printer's proof as the colour check.

## Credit and Licence Notes for Exhibition Use

Galleries, festivals and clients increasingly ask how an image was made. Answer before they ask.

- **Check the tool's terms** for commercial use. Some tools tie commercial rights to your plan or to the size of your company, and some restrict uses such as merchandise or logos. Read them before you sell prints.
- **Do not prompt with living artists' names** for work you will sell or show, and do not upload other people's images as references without permission.
- **Keep a process record**: the prompts, the seeds or job links, your sketches, the inpainting and painting you did, the upscaler and the edits. It shows your human contribution, which matters because in several countries, including the United States, material generated entirely by AI is not protected by copyright, while your own creative additions can be.
- **Write a short, honest credit line** for the wall label or the poster's small print, for example: "Image created by [your name] with Midjourney, repaired, extended and finished by hand." Or: "Concept, composition and retouching by the artist; base image generated with Stable Diffusion."
- **Label it in the catalogue too** when the exhibition is about craft or photography; audiences feel misled when they find out later.

For a full disclosure ladder and copy-paste credit lines, see [Credit Where It's Due](/guides/credit-where-its-due-a-cheat-sheet-for-disclosing-licensing-and-crediting-ai-in).

This is studio know-how, not legal advice. For a large commission or a dispute, ask a lawyer where you work.

## Common Mistakes and Troubleshooting

| Problem in the print | Likely cause | Fix |
|---|---|---|
| Soft, blurry image | Too few pixels for the size | Recalculate in Step 1, upscale from the PNG master |
| Waxy skin, crawling textures | Over-aggressive upscale model | Try another model or a gentler setting, upscale in two passes |
| Blue or green looks dull | Out-of-gamut RGB colours converted by the printer | Soft-proof, reduce saturation where the gamut warning shows |
| Everything too dark | Screen far brighter than paper | Lower monitor brightness, lift shadows, test print |
| White line on one edge | No bleed | Extend the image to the bleed line, export with bleed |
| Title cut too close | Text outside the safe zone | Move all text at least 5 to 10 mm inside the trim |
| Jagged or blurry letters | Text was part of the generated image | Remove it, set real type in the layout |
| Blocky patches in the sky | Started from a compressed JPEG | Regenerate or re-download the PNG, upscale again |
| Printer rejects the file | Wrong PDF standard or profile | Export to the PDF/X version and profile on their spec |

## The One-Page Print-Ready Checklist

Print this, pin it above your desk, tick as you go.

**Before you start**
- [ ] Printer's spec sheet in hand: size, bleed, profile, file format, DPI.
- [ ] Image generated in (or extended to) the right aspect ratio.
- [ ] Original saved as PNG at the largest size the tool offers.

**Image**
- [ ] Inspected at 100 % and 200 %: hands, text, repeats, edges, background faces.
- [ ] Artefacts repaired at the original size; master saved.
- [ ] Pixels needed calculated (size x DPI, plus bleed).
- [ ] Upscaled with a tested model; checked at 100 % for new artefacts.

**Colour**
- [ ] Soft-proofed with the printer's profile; gamut warnings handled.
- [ ] Converted to CMYK, or RGB kept, exactly as the printer asked.
- [ ] Text and thin lines in pure black; rich black only for large areas.

**Layout and file**
- [ ] Document at trim size with bleed; image fills the bleed.
- [ ] Text, logos and faces inside the safe zone.
- [ ] Generated text replaced with real type.
- [ ] Exported as PDF/X-4 (or the spec's format) with crop marks and embedded fonts.
- [ ] File name says size, bleed and profile.

**Proof and credit**
- [ ] Detail strip at 100 % and scaled full proof printed and checked.
- [ ] Hard proof ordered for important runs.
- [ ] Tool terms checked for commercial and exhibition use.
- [ ] Process record saved; credit line written.

## Key Takeaways

- Print size times DPI tells you the pixels you need; most generated images need upscaling for anything above A4.
- Repair hands, text and repeated textures before upscaling, because the upscaler enlarges every mistake.
- Upscalers add pixels, not composition, focus or real lettering; test models on a crop first.
- Soft-proof with the printer's profile and ask whether they want CMYK or RGB.
- Bleed, trim and safe zone prevent white edges and cut-off titles.
- PDF/X-4 is the safe default file; a cheap test print is the best insurance you can buy.
- An honest credit line and a process record protect your work and your reputation.

## Next Steps

Take one image you love and prepare it for A3, following the checklist from top to bottom. Print the detail strip and the scaled proof, and write down what surprised you; that note becomes your own studio checklist. Then ask your local printer for their spec sheet and a hard proof for your next real run. You will be surprised how much they enjoy a client who asks the right questions.

Petit à petit, l'oiseau fait son nid: little by little, the bird builds its nest. One careful print at a time, your screen work becomes work people can hang on a wall.

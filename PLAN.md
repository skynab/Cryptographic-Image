# Plan

A tool that encrypts a message, hides it inside an image so the changes pass for
ordinary compression noise, and later recovers and decrypts it.

## Key design decisions

### 1. Hide the message in the JPEG's compression data, not in raw pixels

A JPEG stores each 8×8 block of the image as a set of rounded-off frequency
values (quantized DCT coefficients). We change a few of those values by ±1,
working on the file's stored data directly instead of decoding and re-saving
the image. Every change is therefore literally a change to the compression
noise, and with a small message nothing is visible at all.

A lossless PNG mode (pixel values changed by ±1) comes first as a simpler
stepping stone and stays as a fallback.

### 2. No reference to the original image; a passphrase instead

If anyone ever has both the original and the modified image, subtracting one
from the other shows exactly where the message is. So:

- Decoding needs only the modified image and a passphrase both people know.
- The passphrase also decides **which** spots in the image carry data, through a
  keyed shuffle. Without it there is no way to know where to look, and the
  changes are spread thinly over the whole image instead of bunched together.
- Usage advice: use a fresh photo of your own that isn't online (a reverse image
  search could find the original), and delete the original after embedding.

### 3. Nothing stored in plain view

Encrypted data already looks like random noise, so there are no telltale
markers, headers or metadata tags. A wrong passphrase and "no message here" give
the same error, so the tool never confirms a message exists.

## What gets embedded

Implemented in `src/stego/crypto.py` (format version 1). 54 bytes of overhead on
top of the message:

```
salt     16 bytes    random, new for every message
header   22 bytes    encrypted: version(1) flags(1) length(4) + tag(16)
payload  n+16 bytes  encrypted: message (zlib-compressed when smaller) + tag(16)
```

- **Keys from passphrase:** Argon2id (64 MiB, 3 passes, 4 lanes; about 55 ms
  here), slow on purpose so guessing passphrases is expensive. Passphrases are
  Unicode-normalized so the same text always gives the same key.
- **Encryption:** ChaCha20-Poly1305, which detects tampering and wrong keys. One
  Argon2id run over (passphrase, salt) gives separate single-use header and
  payload keys, so a fixed nonce is safe and no nonce is stored.
- **Which spots to use:** a separate position key, derived from the passphrase
  with a fixed salt, drives the shuffle. That lets the decoder find the salt
  before it knows the encryption key.
- **Errors:** wrong passphrase, no message and random data all give the same
  error. Only someone with the right passphrase can see "incomplete" or
  "damaged".
- **Compatibility:** a fixed test vector checks that format v1 messages keep
  decoding.

## Build steps

- [x] **1. Project setup.** Virtual environment, dependencies (`cryptography`,
  `argon2-cffi`, `Pillow`, `numpy`, `jpeglib`), package layout, pytest, this
  plan. Confirmed `jpeglib` reads and writes JPEG coefficients losslessly on
  Python 3.14 / Windows.
- [x] **2. Encryption and data format.** `pack(message, passphrase) -> bytes` and
  `unpack`, fully testable without any images. Also `derive_position_key` for
  step 3.
- [x] **3. Picking the spots.** Repeatable shuffle of usable spots from the
  passphrase, plus helpers to convert between bits and bytes. Done in
  `src/stego/positions.py` as `KeyedShuffle`: a 10-round Feistel network keyed by
  ChaCha20, fitted to the exact number of spots by cycle walking. It computes only
  the spots a message needs (the first 2,000 of a 12 MP PNG's 36 million in about
  1 ms). Its output is pinned by a fixed test, since it is part of the format.
- [x] **4. PNG version (first working tool).** Pixel changes of ±1 at random
  ("LSB matching"), which is harder to catch than overwriting the lowest bit.
  First complete `embed` / `extract` / `capacity` commands. Done:
  - `src/stego/carriers/png.py`: 8-bit RGB, RGBA, grayscale and grayscale+alpha.
    Alpha values and fully transparent pixels are never touched. Palette, 1-bit,
    16-bit and color-key-transparency PNGs are refused with an explanation. ICC
    profile, EXIF, DPI and text chunks are carried over.
  - `src/stego/core.py`: `hide` / `reveal` / `safe_capacity`, shared by every
    carrier. Extraction reads only the spots the message occupies (just 38 bytes'
    worth when the passphrase is wrong).
  - Safe limit for now: at most 2% of color values (about 15 KB in a full-HD
    image). Revisit in step 7.
  - The commands ask for the passphrase at a hidden prompt (twice when
    embedding), and check everything else first. They refuse to overwrite files
    without `--force`, and refuse to save a PNG result in a lossy format.
  - Full-HD test: a 47-byte message changed 408 of 6.2 million values by 1;
    PSNR 90 dB.
- [x] **5. JPEG version.** Read and write the stored coefficients with `jpeglib`,
  keeping the original quantization tables and never re-saving the image. Only
  change coefficients that are already nonzero (F5 / nsF5 style). This is the
  main "looks like compression artifacts" mode. Done in
  `src/stego/carriers/jpeg.py`:
  - Spots are the non-zero AC coefficients of every channel. DC values and
    zeros are never touched. A value that needs changing steps one closer to
    zero (as stronger compression would), except ±1, which goes to ±2 so it
    never becomes zero and drops out of the receiver's spot list.
  - Coefficients are written back exactly; quantization tables, chroma
    subsampling and odd image sizes all survive. The original's metadata
    segments (JFIF, EXIF, ICC profile, comments) are spliced back in their
    original order, because the encoder otherwise adds a second JFIF header (or
    one a camera file never had). Optimized Huffman tables stay optimized and
    standard ones stay standard.
  - Progressive JPEGs come out as baseline (`jpeglib` can't write progressive
    from coefficients). The tool says so before asking for the passphrase. CMYK
    JPEGs are refused.
  - Safe limit for now: at most 2% of non-zero AC values (about 8.7 KB in a
    12 MP photo). Revisit in step 7.
  - 12 MP test: a 47-byte message changed 420 of 3.5 million values. The count
    of ±1 values moved by 229 out of 2.66 million. Largest pixel change 5/255,
    PSNR 75 dB, file 56 bytes smaller, identical segment layout.
- [x] **6. Fewer, smarter changes.** Matrix embedding (several bits per change,
  so far fewer values are touched) and content-adaptive selection (prefer busy,
  textured areas over smooth ones like sky or skin). Done:
  - `src/stego/matrix.py`: binary Hamming codes hide p bits in each group of
    2^p − 1 spots with at most one change.
  - `src/stego/core.py`: the 38-byte salt and header get up to 1/8 of the spots
    (their code depends only on the image), and the payload gets the rest (its
    code depends on its size, which the header gives). Each uses the largest code
    that fits, so a message is always spread over the whole image.
  - Busy areas only, by rules embedding can't change, so the receiver finds the
    same spots. JPEG uses the busiest blocks (by count of non-zero AC values)
    that together hold half of all usable values. PNG uses one checkerboard
    color only, rated by the spread of its four neighbors (all the other color,
    never changed), and keeps the busier half.
  - The safe limit is still 2% of all usable values, so capacity is unchanged.
  - Same test images as steps 4 and 5: a 47-byte message now needs 58 changes
    instead of 420 (JPEG) or 408 (PNG). A message at the size limit needs about
    3.1–3.5× fewer changes than plain embedding.
  - The hiding layout changed, so images made with steps 4–5 can't be read.
    None were shared.
- [x] **7. Hardening and testing.** PSNR / SSIM quality scores, before/after
  coefficient histograms, standard detection tests, metadata hygiene (keep the
  original camera info, add nothing that points to the tool), safe size limits,
  clear error messages. Done (except real photos, below):
  - **Format pinned:** `tests/data/sample_v1.png` and `.jpg` hold a known
    message made with the real settings; `tests/test_compatibility.py` checks
    they still decode.
  - **PNG files** are now the original's chunks, byte for byte and in order,
    with only the image data replaced and cut into pieces of the original's
    size. Before, Pillow dropped gamma, color space, background and timestamp
    chunks. Interlaced PNGs get a warning (Pillow can't write them); animated and
    cut-off PNGs are refused.
  - **JPEG files:** restart markers can't be written by `jpeglib`, so files
    that have them get a warning; cut-off JPEGs are refused. A test checks that
    no new segments or chunks appear and no tool or library names are added.
  - **Saving is atomic:** a temporary file next to the target (named after the
    target, not the tool), moved into place only once complete. A failed save
    leaves an existing file untouched and nothing behind.
  - **Commands:** leaving out `-m` and `-f` asks for the message at a prompt (or
    reads piped input), which keeps it out of the shell's history file. Ctrl+C
    exits cleanly, short passphrases (under 12 characters) get a note, and
    over-large images are refused with a clear message.
  - **Evaluation:** `tools/evaluate.py` reports changes, PSNR, SSIM and three
    classic detectors (sample pairs analysis, calibrated HCF centre of mass,
    Fridrich calibration), next to the original and cruder controls.
    `tests/test_evaluate.py` checks the detectors still catch crude hiding.
    Results on natural-looking synthetic photos, at the 2% limit:

    | Image | Detector | This tool | Plain (steps 4/5) | Heavy control |
    |---|---|---|---|---|
    | 12 MP JPEG q90 | calibration shift | +0.46 pts | +1.45 | +7.27 (5% changed) |
    | 1600×1200 JPEG q75 | calibration shift | +0.73 | +1.63 | +7.53 (5% changed) |
    | Full-HD PNG | SPA shift | −0.01 | +0.14 | +1.89 (LSB overwrite) |
    | Full-HD PNG | HCF shift | +0.05% | +0.69% | +0.62% (LSB overwrite) |

    PSNR at the limit is 64–73 dB, SSIM 0.9997 or higher. Untouched images
    differ from each other on the calibration score by far more (−12.5 vs +42.9)
    than this tool shifts it.
  - **Safe limit kept at 2%.** Classic detectors barely move at that level, but
    modern machine-learning detectors are stronger and real photos are untested.
    2% already holds about 7.6 KB in a 12 MP photo.
  - **Still open:** testing on real camera photos (none in the repository yet).
    Left as they are on purpose: file timestamps (a new file normally has a new
    date), and the PNG compression stream itself, which differs from the
    original encoder's.
- [ ] **8. Optional extras.** Simple GUI; public-key mode (encrypt to the
  recipient's key, so no shared passphrase); error correction so messages can
  survive mild re-compression; syndrome-trellis codes (the method used by
  current research tools) in place of Hamming codes, which can weigh each
  spot's cost individually instead of just "busy or not".

## Commands

```
stego capacity photo.jpg
stego embed photo.jpg -o out.jpg                 (asks for the message, then the passphrase twice)
stego extract out.jpg                            (asks for the passphrase, prints the message)
```

## Limits to know up front

- **Re-compressing the image destroys the message.** Most social media and
  messaging apps re-save uploaded images. Send the image as a file: an email
  attachment, a cloud link, or "send as document". Surviving re-compression is
  possible (step 8) but cuts capacity by a lot.
- **Fooling the eye is easy; fooling dedicated detection software is harder.**
  Modern detectors can flag images carrying a lot of hidden data, so the tool
  caps messages well below the image's maximum. A short text message in a normal
  phone photo uses a tiny fraction of the space, which is where it's hardest to
  detect.
- **The passphrase is what keeps it secure,** not keeping the method secret.

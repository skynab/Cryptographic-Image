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
- [ ] **5. JPEG version.** Read and write the stored coefficients with `jpeglib`,
  keeping the original quantization tables and never re-saving the image. Only
  change coefficients that are already nonzero (F5 / nsF5 style). This is the
  main "looks like compression artifacts" mode.
- [ ] **6. Fewer, smarter changes.** Matrix embedding (several bits per change,
  so far fewer values are touched) and content-adaptive selection (prefer busy,
  textured areas over smooth ones like sky or skin).
- [ ] **7. Hardening and testing.** PSNR / SSIM quality scores, before/after
  coefficient histograms, standard detection tests, metadata hygiene (keep the
  original camera info, add nothing that points to the tool), safe size limits,
  clear error messages. Also: re-saved PNGs use Pillow's compression settings,
  not the original encoder's, so file size and internal structure can change.
  Look at matching the original more closely.
- [ ] **8. Optional extras.** Simple GUI; public-key mode (encrypt to the
  recipient's key, so no shared passphrase); error correction so messages can
  survive mild re-compression.

## Planned commands

```
stego capacity photo.jpg
stego embed photo.jpg -o out.jpg -m "message"   (asks for the passphrase)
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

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

```
[salt 16B][nonce 12B][encrypted header: payload length + tag][encrypted payload: zlib(message) + tag]
```

- **Key from passphrase:** Argon2id, slow on purpose so guessing passphrases is
  expensive.
- **Encryption:** ChaCha20-Poly1305 or AES-256-GCM. Both detect tampering and
  wrong keys.
- **Which spots to use:** a second key, also derived from the passphrase, drives
  the shuffle. That lets the decoder find the salt before it knows the
  encryption key.

## Build steps

- [x] **1. Project setup.** Virtual environment, dependencies (`cryptography`,
  `argon2-cffi`, `Pillow`, `numpy`, `jpeglib`), package layout, pytest, this
  plan. Confirmed `jpeglib` reads and writes JPEG coefficients losslessly on
  Python 3.14 / Windows.
- [ ] **2. Encryption and data format.** `pack(message, passphrase) -> bytes` and
  `unpack`, fully testable without any images.
- [ ] **3. Picking the spots.** Repeatable shuffle of usable spots from the
  passphrase, plus helpers to convert between bits and bytes.
- [ ] **4. PNG version (first working tool).** Pixel changes of ±1 at random
  ("LSB matching"), which is harder to catch than overwriting the lowest bit.
  First complete `embed` / `extract` / `capacity` commands.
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
  clear error messages.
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

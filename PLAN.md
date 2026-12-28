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
- The passphrase also decides how the image's values are grouped to carry each
  bit, through a keyed shuffle. Without it there is no way to know how to read
  them, and every bit draws on values from all over the image, so the changes
  are spread thinly instead of bunched together.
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
- **How spots are grouped:** a separate position key, derived from the
  passphrase with a fixed salt, drives the shuffle. That lets the decoder find
  the salt before it knows the encryption key.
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
  - **Real photos** (tested after step 8c, see below). Left as they are on purpose: file timestamps (a new file normally has a new
    date), and the PNG compression stream itself, which differs from the
    original encoder's.
- [x] **8a. Smarter change costs.** Syndrome-trellis codes (the method used by
  current research tools) in place of Hamming codes, weighing each spot's cost
  individually instead of just "busy or not". Done:
  - `src/stego/costs.py`: what a change of one would cost at each spot. HILL for
    PNG (a high-pass filter: noisy texture is cheap, smooth areas expensive) and
    UERD for JPEG (a coefficient's quantization step divided by the energy of its
    block and the blocks around it). Only the sender computes costs, so they can
    be improved later without making existing images unreadable.
  - `src/stego/stc.py`: syndrome-trellis codes (each block influences 7 hidden
    bits, 32 column values, independent segments of up to 256 bits). Of all the
    ways to hide the bits, the Viterbi algorithm finds the one whose changes cost
    least in total. A test checks this by trying every possibility on small cases.
  - Every value is now a spot: every visible color value of a PNG, and every AC
    value of a JPEG, zeros included (cost-based JPEG methods such as UERD change
    zeros too, in busy blocks). Changes are ±1 in a random direction. The step-6
    rules (checkerboard, busiest blocks) are gone; the costs do their job more
    finely.
  - Hiding layout 2 (`src/stego/core.py`): each spot gets a keyed position. The
    first eighth of the range holds the salt and header, the rest the payload,
    cut into one block of positions per hidden bit. The sender only examines the
    cheapest spots it needs, plus those whose lowest bit is 1.
  - **Old images are still read:** when layout 2 finds nothing, layout 1 is tried
    (`src/stego/legacy.py`). The step-7 samples still decode, and new samples
    (`tests/data/sample_v2.*`) pin layout 2. `tools/evaluate.py` can still write
    layout 1, for comparison.
  - Capacity is unchanged (2% of usable values). Short messages need more changes
    than before (108 instead of 58 for 47 bytes in a 12 MP photo), messages near
    the limit about as many. But the changes sit in the busiest texture and, in
    JPEGs, mostly at low frequencies, where a change of one is smallest.
  - Results at the limit: average shift from the original's score over 3–11 runs,
    with the run-to-run spread in brackets:

    | Image | Detector | Layout 2 (now) | Layout 1 (step 7) | Plain (steps 4/5) |
    |---|---|---|---|---|
    | 12 MP JPEG q90 | calibration (pts) | +0.05 (±0.15) | +0.41 (±0.10) | +1.24 (±0.21) |
    | 1600×1200 JPEG q75 | calibration (pts) | −0.03 (±0.16) | +0.39 (±0.13) | +1.41 (±0.32) |
    | Full-HD PNG | HCF (%) | +0.01 (±0.06) | +0.04 (±0.08) | +0.62 (±0.13) |

    In JPEGs the calibration shift drops from clearly measurable to within
    run-to-run noise. In PNGs both layouts were already within noise, and SPA
    stays within 0.03 points of the original's score for both. PSNR at the limit
    improves a little for JPEGs (67 instead of 66 dB, 65 instead of 64 dB).
  - The bigger gain should be against modern machine-learning detectors, which
    these cost functions were designed against and which this project can't run.
    The safe limit stays at 2%.
  - Speed: embedding a short message in a 12 MP JPEG or full-HD PNG takes about
    2–3 s (7–8 s at the limit), up from about 0.5 s. Extracting takes under 1 s.
- [x] **8b. Simple GUI.** A window for hiding and reading messages without a
  terminal: `stego-gui`, or `python -m stego.gui`. Done in `src/stego/gui.py`,
  with Tkinter (part of Python, so no new dependencies):
  - Two pages. "Hide a message": choose the image (its safe limit and any notes
    appear at once), type the message (a counter shows its compressed size against
    the limit), the passphrase twice, then choose where to save. "Read a message":
    choose the image, give the passphrase; the message appears in a read-only box,
    and "Save the message as a file" handles messages that aren't text.
  - The same checks and texts as the command line (`src/stego/notes.py`, shared
    by both): every problem is reported before the save dialog opens, the result
    must keep its format, short passphrases get a note, and the sharing advice is
    shown after hiding.
  - Hiding and reading run in the background, so the window stays responsive. It
    won't close until the work is done, so no file is left half written.
  - Passphrases are cleared after each use, and a new read clears the previous
    message from the screen. Nothing is written except the files chosen; Windows'
    file dialogs do remember recent folders, as for every program.
  - `tests/test_gui.py` drives the real window (fields, buttons; only the file
    dialogs are replaced) and is skipped where no display is available.
- [x] **8c. Public-key mode.** Hide a message for someone's public key, so no
  passphrase has to be agreed first. Done:
  - **Keys** (`src/stego/keys.py`): `stego keygen -o my.key` makes an X25519 key
    pair. The private key file is three lines of text; the key in it is encrypted
    with ChaCha20-Poly1305 under Argon2id of its own passphrase, with the public
    key authenticated alongside so it can be shown without the passphrase but not
    swapped. The file doesn't name this tool. Public keys are shared as `pub1` and
    58 letters and digits, with a checksum that catches typos and cut-off copies.
  - **Format** (`src/stego/crypto.py`): the same as passphrase mode, except the
    first field is the sender's one-time public key (32 bytes, new per message)
    instead of the salt, and the header and payload keys come from HKDF-SHA256
    over the X25519 shared secret, bound to both public keys. 70 bytes of overhead
    instead of 54, so capacity is 16 bytes less.
  - **The one-time key looks random** (`src/stego/curve.py`). A plain X25519
    public key doesn't: it always lies in the curve's prime-order subgroup, which
    anyone can test, and its bits follow the curve's structure. So the key is
    "dirty" (a random point of small order is added, which the key exchange removes
    again) and stored as its Elligator 2 representative, which is evenly
    distributed. The `cryptography` library offers neither, so this is written out
    with plain integers (a Montgomery ladder) and tested against the library's own
    X25519: same public keys, same shared secrets.
  - **Hiding:** layout 2 as for passphrases. The position key comes from the
    recipient's public key, since the receiver must find the one-time key before
    anything else. Anyone holding the public key can therefore find the same 54
    bytes in any image, but in an image with a message they are as random as in
    one without, so they give nothing away.
  - **Commands:** `stego embed ... --to pub1...` (or a file containing the key)
    asks for no passphrase; `stego extract ... --key my.key` asks for the key
    file's passphrase; `stego pubkey my.key` shows the public key again. The
    window has a choice of lock on both pages, and a third page for making a key
    pair and showing or copying a public key.
  - Pinned by `tests/data/sample.key` (a test key; its passphrase is in the tests)
    and `sample_key_v2.png` / `.jpg`.
- [x] **8d. Sturdy mode: surviving re-saving.** An opt-in mode for images that will
  pass through an app that re-saves them (`--sturdy`, or "Sturdy mode" in the
  window; reading needs no option). Done in `src/stego/sturdy.py`:
  - **What survives:** re-saving as a JPEG at quality 70 or more (60 mostly works
    too), with or without halved color resolution, conversion to another format,
    and being turned or mirrored (the reader tries all eight ways). **What
    doesn't:** resizing, cropping, filters, screenshots. Many apps shrink large
    photos, so the advice after hiding is to test the app first.
  - **How:** only the brightness, which JPEG always keeps at full resolution in
    the same 8x8 grid. The 9 coarsest DCT values of each block after its average
    are spots; a spot carries a bit by sitting in the middle of a band, odd or
    even. Bands are twice the standard JPEG step at quality 70, so re-saving at
    70 or better moves a value by at most a quarter of its band. Values already
    near the middle of a band stay, so smooth areas (where values are 0) don't
    change at all.
  - **Spots are measured on the picture as decoded** (colors rounded and kept
    within 0..255), since that is what an app re-saving the image starts from.
    Real photos showed why: 98% of the damage in a test re-save came from the 6%
    of spots in blocks with clipped colors (pure white, black or saturated), whose
    stored brightness isn't what an app sees. Measured on the decoded picture, and
    with what decoding leaves over applied again twice, the worst codeword in a
    20 MP photo's quality-70 re-save went from 28 wrong bytes (of 42 fixable) to 3.
  - **Error correction** (`src/stego/ecc.py`, Reed-Solomon over GF(256), written
    out with numpy since no library was added): the salt and header get as many
    check bytes as data bytes, the payload half as many, in interleaved codewords
    of up to 255 bytes. The bits go in with the same syndrome-trellis code as
    normal mode, two spots per bit, so the larger changes land in busy areas.
  - **Only as many spots as the message needs** are used, in a keyed order, at
    most 1/8 of them: 200 bytes change about 5,000 values out of millions. That
    gives about 8 KB in a 12 MP photo (normal mode: tens of KB). Images that are
    too small, JPEGs already compressed to about quality 80 or lower (their own
    steps are too coarse to place values precisely), and PNGs with see-through
    areas are refused with a reason. The window and `stego capacity` show both
    limits.
  - **Self-check:** before saving, the result is re-saved in memory at quality 70
    and 85 and read back; it is refused if any codeword needs more than half of
    its power to fix bytes.
  - **Real photos** (the ten from below): the four refused had been re-compressed
    by websites (steps 40-80% of a band). On the other six, with 200 bytes and at
    the limit (up to 14.5 KB in 20 MP), every message read back as it was, after
    re-saving at quality 95, 85, 75, 70 and 60, and after being turned upright as
    its orientation tag said and re-saved: 84 of 84 checks. Hiding 200 bytes takes
    0.5-4 s, at the limit up to 13 s (20 MP); reading takes 0.1-4 s.
  - **Cost:** PSNR 56-68 dB for 200 bytes (largest pixel change 4-5), about 50 dB
    at the limit (8-11). The classic calibration detector doesn't move for 200
    bytes and shifts by -0.11 to -0.20 at the limit (it is built for changes of
    one). A detector built for sturdy mode, which knows its band sizes, can count
    values sitting in band middles (`tools/evaluate.py`, "band alignment"):
    compared with the original, 200 bytes stand out at 3-4 standard deviations
    in 12-20 MP photos and 8-11 in 1-6 MP ones, and at the limit at 40-170. So
    sturdy mode is for getting a message through an app, not for hiding it from
    someone who suspects this tool and studies the image.
  - Pinned by `tests/data/sample_sturdy_v1.jpg`, the same image turned and
    re-saved at quality 75 (`sample_sturdy_v1_resaved.jpg`), and
    `sample_key_sturdy_v1.jpg` (for `sample.key`).
- [x] **8e. Shrinking to fit an app.** Many apps shrink large photos, which erases
  a sturdy message. `--fit 1600` (with `--sturdy`; in the window, "Shrink it
  first, to at most ... pixels") shrinks the image first so its longer side is
  at most that, so an app that keeps photos up to that size has no reason to
  resize it. Done in `open_carrier` (`src/stego/carriers/__init__.py`):
  - The photo is turned upright as its orientation tag says (as apps do), resized
    with a Lanczos filter, and saved again in memory: a JPEG at quality 95, a PNG
    losslessly. No copy is written to disk.
  - The new picture keeps the color profile but no other metadata: not the
    camera, date or location, nor preview images. An image that is no larger
    than the size given is left exactly as it is, metadata included.
  - `stego capacity photo.jpg --fit 1600` shows the limits as shrunk; the window
    shows them as soon as the box is ticked, and says what the result's size will
    be. 1600 × 1200 holds about 1.3 KB in sturdy mode.
  - Real photos, shrunk to 1600 pixels with 200 bytes hidden: all ten work, even
    the four sturdy mode refused at full size (re-saving at quality 95 gives them
    fine steps again). Each survived an app shrinking to 1600 and re-saving at 85
    or 70, and one keeping up to 2048 and re-saving at 75. An app shrinking to
    1280 erased it, as expected: the size has to be the app's or smaller.
    Shrinking takes up to 1 s, hiding about 1 s.
- [x] **8f. Standalone Windows programs.** For people without Python:
  `packaging\stego.spec` builds `dist\stego-gui.exe` (36 MB) and `dist\stego.exe`
  (33 MB) with PyInstaller, a build-only extra (`pip install -e ".[build]"`).
  - Each is one self-contained file. jpeglib picks its libjpeg build by listing a
    folder at run time, which PyInstaller can't see, so the spec bundles the one
    build it uses (6b; `tests/test_packaging.py` checks that's still the default).
    The command line leaves out Tk.
  - Tested from a scratch folder: `stego.exe` showed capacities, shrank a photo
    and hid messages for a public key, normally and in sturdy mode, which the
    project's own code then read (the sturdy one after a re-save at quality 75).
    The passphrase path asks at the console, so a throwaway program built the same
    way ran it instead: a sturdy round trip with the real Argon2 settings, the test
    key file, and Tk. `stego-gui.exe` opened its window and closed cleanly.
  - Starting takes about 3 s (the program unpacks itself each time); the first
    start on a computer took 14 s, while Windows checked the new files. The
    programs aren't signed, so SmartScreen warns about downloaded copies.
- [x] **8g. Progress on long hides.** Hiding near the limit takes 8-12 s in a
  12 MP photo. The command line now shows "Hiding the message… 45%" on one line
  that keeps being rewritten (only on a terminal, so piped or saved output stays
  clean), and the window's busy bar fills up with the percentage beside it.
  - `src/stego/progress.py`: a report is a function taking the share done; long
    steps get a report for their own part. Hiding reports after encrypting, after
    the costs, after scattering the spots and after each batch of 32 trellis
    segments; sturdy mode after measuring the picture, each trellis batch, each
    correction pass and each test re-save.
  - The shares come from timing both modes at the limit of a 12 MP photo; the bar
    then stays within about 3% (normal mode) and 8% (sturdy mode) of the time
    actually gone by.
- [x] **8h. An icon, and a name and version for the programs.** A photo with a
  padlock on its corner, drawn in code (`tools/make_icon.py`) so it can be changed
  and drawn again: `packaging/stego.ico` (16 to 256 pixels) for the .exe files,
  and `src/stego/icon.png` for the window's title bar and taskbar, in place of
  Tk's feather. The .exe files' properties now say "Cryptographic Image" (and
  "(command line)"), version 0.1.0, taken from `pyproject.toml` when building.
- [x] **8i. The window's look, after Windows 11's design specs.** Done in
  `src/stego/theme.py`, with no new dependencies (Pillow draws the shapes):
  - Values from Microsoft's design guidance for Windows apps: Segoe UI Variable
    (Segoe UI on Windows 10), body text 14 px and notes 12 px; 8 px between
    controls, 12 px between a control and its label and between cards, 16 px inside
    cards; corners of 4 px on controls and 8 px on cards. Colors are WinUI's
    light-theme tokens (`Common_themeresources_any.xaml`), blended onto the surface
    under them, and the accent color is the one chosen in Windows' settings.
  - Each page's fields sit on cards over a plain base. The tabs are plain text, the
    chosen one underlined in the accent color. Text boxes get a darker lower edge,
    which turns to the accent color while typing. Each page has one button in the
    accent color, for what the page is for.
  - The status line became a tinted bar with an icon, as Windows' info bars are:
    gray with an accent-colored "i" while working, green when done, red for a
    problem, and hidden when there's nothing to say. Notes under fields take no
    room while empty, and text wraps to the space it has.
  - Tk can't round corners, so each shape is a small picture that ttk stretches. The
    stretched middle is 64 px wide: ttk repeats it to fill, and a 2 px middle made the
    first draw take 20 s. Everything scales with the screen (checked at 150%).
- [x] **Fix: output sent to a file.** `stego extract out.jpg > message.txt` failed
  with an error for a message with arrows, emoji or most non-Latin scripts, and any
  command did for a file name with them: Windows writes redirected output in its
  old code page. The command line now writes UTF-8 to files and pipes (as Python
  itself will by default from 3.15); terminals are unchanged.
- [x] **Real camera photos.** Ten JPEGs from five camera makes (Apple, Canon,
  Kodak, Fujifilm, Google Pixel; 1.4 to 20 MP), read only, never changed. Most
  had been resized or re-saved by websites, so they are real photographs but not
  all straight from a camera. They showed four problems the synthetic images
  couldn't, all fixed in `src/stego/carriers/`:
  - **Camera preview images were dropped.** A Canon photo stored a 526 KB preview
    after the main image, with an index (MPF) pointing to it. Pillow calls such
    files MPO, so they were refused; now they open as JPEGs, everything after the
    main image is kept, and the index is updated for the main image's new size.
  - **Phone portraits couldn't be read.** Pixel portraits carry depth data in 52
    metadata segments, and jpeglib fails beyond 50. It now reads a temporary copy
    without the metadata, which is copied over separately anyway.
  - **The header layout differed from the camera's.** Many cameras put all their
    tables in one segment; the encoder writes one per table. The header is now
    rebuilt in the original's order and grouping.
  - **Channel numbers differed** (since step 5): the encoder numbers the colour
    channels 0, 1, 2 where almost every JPEG uses 1, 2, 3. The original's numbers
    are now kept.
  - Result: all ten open and round-trip, with a passphrase and with a key. On
    seven, the whole header is byte for byte the original's; the Canon file
    differs only in the two index values that must change; the other two are a
    progressive file and one with restart markers, which already get a warning.
  - Detectors at the size limit (calibration shift, one run on each of 7 photos):
    this tool −0.03 on average (±0.19, at most +0.17), layout 1 +0.11 (±0.11),
    plain embedding +0.81 (±0.26). PSNR 58–67 dB.
  - Speed: a short message takes 0.4–6 s to hide depending on size, and a message
    at the limit of an 18 MP photo (53 KB) about 30 s. Reading takes under 3 s.

**Steps 9a–9f: checking images for hidden data.** Well-known detection tests, run
from the command line and the window, on any image and on every result before it
is saved. They are a self-test (this tool's results should look untouched to every
test it ships, while cruder methods get caught) and a way to check images from
elsewhere. Ground rules:

- **One image at a time.** A check needs only the image being checked. Comparing an
  original with its result stays in `tools/evaluate.py`, since a command for that
  would encourage keeping both. The one exception is the check while hiding (9d),
  which uses the original only in memory, before it is gone.
- **Scores against a measured normal range, not proof.** Each test gives a number,
  the kind of hiding it is built to catch, and where the number falls among
  untouched images. "Nothing found" never means "nothing hidden": most of these
  tests are built to miss careful hiding like this tool's.
- **No passphrases, no confirmation.** A check never tries to read a message and
  gives the same kind of answer for every image, so the tool still never confirms
  that one of its messages is there.
- **No new dependencies** in anything shipped.

- [x] **9a. Detection tests in the package, for one image.** SPA, HCF and Fridrich
  calibration moved from `tools/evaluate.py` into `src/stego/detect.py`, which
  `tools/evaluate.py` now uses. They work on an opened carrier, so a result can be
  checked in memory before it is saved (a test checks the scores match the saved
  file's). Done:
  - **Verdicts:** `detect.check(carrier)` runs the tests for the image's format. Each
    gives a score, what it looks for and a verdict: normal (within the range of
    untouched photos), unusual (outside it), strong (far above it), or "can't
    judge", with the reason, for images of a kind that throws it off.
  - **Measured on** the ten real photos: as taken, re-saved at quality 95, 85, 75
    and 60, shrunk to 1600 pixels and saved at 85 and 75, and as PNGs (as decoded,
    at 1600 and at 800 pixels): 70 JPEGs and 30 PNGs. None of them is flagged; 17
    JPEGs, all re-saved at full size, aren't judged.
  - **Calibration** now decodes the brightness values itself instead of going
    through a temporary file: twice as fast, and within a point of the old scores.
    Untouched photos scored −3.3 to +3.3, so the normal range is ±4 and "strong"
    starts at +8. Changing 2% of the values (step 5's rule) stays normal, 5% is
    unusual, 10% (+8.2 to +11.7) and more is strong.
  - **Re-saved JPEGs aren't judged.** A JPEG re-saved at full size after earlier
    compression scored anywhere from −99 to +80 with nothing hidden. Re-saving
    leaves a mark: some sizes of the coarsest values become much rarer than larger
    ones (`recompression_dip`), and dips of 0.25 or more mean "can't judge". The
    photos as taken and the shrunk copies had none (0.00 in all 30), the re-saved
    ones whose scores went wild 0.29 to 1.00, and crude hiding with up to 20% of the
    values changed at most 0.12 (40% reached 0.27 on one photo, which then isn't
    judged).
  - **SPA** now leaves out values 0, 1, 254 and 255 (overwriting a lowest bit never
    moves a value into or out of that set), which took one photo from +25.8 to +2.8.
    Untouched photos scored −0.6 to +9.6: 25 of 30 below +2.8, and five resized
    copies of three photos +5.2 to +9.6 (leaving out more values near black and
    white didn't help). So the normal range goes up to +10, "strong" starts at +20,
    and only heavy overwriting is caught: 2% stays normal, 10% is mostly unusual,
    20% mostly strong. A low score is no sign of overwriting, so the range has no
    lower end. Images whose colors have gaps (stretched contrast) aren't judged: the
    gaps threw SPA off by up to −21 points. Plain ±1 changes are never flagged, up to
    20% of values, as the test intends.
  - **HCF gives no verdict.** Untouched photos scored 0.75 to 2.1, and ±1 changes
    moved it up on some photos and down on others. It stays for comparing with the
    original in `tools/evaluate.py`, where only the size of its change means
    anything.
  - **This tool against the tests** (one run on each photo): normal mode at the
    limit is never flagged, and moves the scores by at most about 0.15 points (SPA,
    PNGs at 1600 pixels) and 0.35 points (calibration). Sturdy mode with 200 bytes
    is never flagged either, nor at its limit in PNGs. At its limit in JPEGs,
    calibration can't judge: sturdy mode's bands leave gaps like re-saving's.
    Compared with the original, sturdy mode at its limit pulls calibration down by
    4.5 to 20 points (for step 9e).
  - **Self-test** (`tests/test_detect.py`): crude controls are flagged (30% of
    lowest bits overwritten, 20% of JPEG values changed); untouched test pictures
    are normal; re-saved, stretched and small images aren't judged; and this tool's
    result at the limit, in PNG and JPEG, stays normal and moves each score by less
    than about 5 times its run-to-run spread. For SPA that bound is tighter than what
    overwriting the same number of bits does (+1.5 to +2.4 points), so a change that
    starts overwriting bits fails it. For calibration and HCF, at test size, it only
    catches gross changes. Sturdy mode isn't in it, since step 8d already says it is
    noticeable.
  - **Test pictures:** `camera_like` (`tests/images.py`) is `natural_like` drawn at
    twice the size and shrunk. Plain `natural_like` JPEGs scored +11 to +68 on
    calibration at quality 85 and above with nothing hidden: pictures made by a
    computer can be flagged though untouched, since the ranges are for photos.
  - The SPA, HCF and calibration numbers in the earlier tables came from the old
    versions; SPA's and calibration's would differ a little now.
- [x] **9b. More classic tests,** the ones other checking tools run, so that
  "nothing found" covers the usual ground. Done in `src/stego/detect.py`, with new
  controls in `tools/evaluate.py` (`jsteg`, at random values or from the top, and
  `png_from_top`); its report now shows every score. Measured on the same 100
  photo variants as 9a: none of them is flagged by any of the five tests.
  - **Chi-square attack** (Westfeld & Pfitzmann, 1999), on PNG values and on JPEG
    AC values other than 0 and 1 (which JSteg leaves alone). The score (0 to 1) is
    how alike the pairs of values (2k, 2k+1) are, at its highest over the top 1%,
    2%, 5%, 10%, 20% and 50% of the image and the whole of it. Untouched PNGs scored
    0 to 0.09 and untouched JPEGs 0.000 in all 70, re-saved ones too, so the normal
    range goes up to 0.2 (PNG) and 0.01 (JPEG), and "strong" starts at 0.9 and 0.5.
    Caught as strong: every value overwritten (10 of 10 in PNGs, 20 of 20 in JPEGs);
    in PNGs, the top 2% overwritten 9 of 10 and the top 5% or 20% all; in JPEGs, the
    top 2% 19 of 20 and the top 5% or 20% all. Lowest bits overwritten at random
    values are missed unless nearly all are (JSteg at half the values scored at most
    0.02), as the test is built; ±1 changes are never flagged.
  - **A part only counts if the test can tell there.** Neighboring values of a
    smoothly spread picture are about as common as each other anyway, so the top 1%
    to 5% of resized photos scored up to 1.0 with nothing hidden. Overwriting evens
    out the pairs (2k, 2k+1) but not the shifted pairs (2k+1, 2k+2), so a part counts
    only where the shifted pairs are clearly unalike. With no such part (1 of the 30
    PNGs, and most synthetic test pictures), the test can't judge the image.
  - **RS analysis** (Fridrich, Goljan & Du, 2001), PNG: a second estimate of the
    share of lowest bits overwritten, beside SPA. Groups with a value 0, 1, 254 or
    255 are left out, as for SPA: with them, untouched photos scored up to +32.
    Untouched photos scored −2.8 to +8.4, highest in the same resized copies as SPA,
    so the ranges are SPA's (up to +10, "strong" from +20). Overwriting 5% of values
    gave +5.4 to +9.0 (normal), 20% gave +20.8 to +24.2 (strong, all 10). With nearly
    every value overwritten it is unreliable (−79 to +342), which the chi-square
    attack catches.
  - **ALE** (Zhang, Cox & Doërr, 2007) gives no verdict. ±1 changes smooth a
    histogram's peaks, but resized photos are already as smooth as counting noise
    allows (1.13 to 5.05, where noise alone gives about 1.1), and even compared with
    the original it is weak on these photos: ±1 changes at 20% of values moved it
    from −15% to +8%. It stays, like HCF, for comparing with the original in
    `tools/evaluate.py`.
  - **This tool against them:** never flagged, on any of the ten photos, in normal
    mode at the limit (PNGs at 1600 pixels, JPEGs as taken) or in sturdy mode (200
    bytes, and the limit). Compared with the original, normal mode at the limit
    moved RS by −0.16 to +0.38 points and the chi-square attack not at all.
  - **Self-test** (`tests/test_detect.py`): RS and the chi-square attack get the
    same checks as the 9a tests: crude controls caught (lowest bits overwritten from
    the top, everywhere in a JPEG, from the top of a JPEG); untouched pictures normal,
    or not judged where they are too smooth; and this tool's result at the limit
    moves RS by less than 1 point (run-to-run spread 0.12; overwriting the same number
    of bits moves it by 1.5 to 2.2). In a 640 × 480 JPEG, hiding from the top at the
    tool's own limit isn't caught: it fills too few rows for the smallest part.
  - **Speed:** `detect.check` takes under 3 s for a JPEG and 5.7 s for a 20 MP PNG,
    after the tests were made to share one decoded picture and 16-bit values (9.2 s
    before; the scores are unchanged). 9c needs a progress bar for large PNGs.
- [x] **9c. `stego check` and a "Check an image" page.** Done:
  - **Command:** `stego check photo.jpg [more ...]` prints, for each image, one
    line per test (its name, what it looks for, the score, the range of untouched
    photos and the verdict) and a summary, then what the results do and don't mean.
    An image it can't read is reported and the others are still checked; the exit
    code is then 1. Large images show "Checking photo.png… 40%" on a terminal. No
    passphrase is asked for.
  - **Window:** a fourth page, *Check an image*: choose the image, press *Check the
    image*; it works in the background with the progress bar. Each test shows its
    name, what it looks for, and the score, range and verdict, in amber when unusual
    and red when far outside the range. The summary goes in the status bar, as news
    when nothing stands out (not as "all clear") and as a warning when something
    does. Choosing another image clears the old results.
  - **Texts** are shared through `src/stego/notes.py`: the verdicts, the summary
    ("All 3 tests found strong signs…", "The tests that could judge this image found
    nothing…"), and `CHECK_NOTE`, on what a result does and doesn't mean, shown on
    the page and after the command's output.
  - `detect.check` reports how far along it is after each test, weighted by how
    long each takes on a 20 MP photo (RS analysis is the slowest).
  - The run-gui skill's driver now also checks the hidden result (both tests find
    nothing) and a picture with every lowest bit overwritten (all three tests find
    strong signs). Its cover is a `camera_like` JPEG at quality 85: plain
    `natural_like` ones at high quality score far outside the calibration range.
  - Not done: the lowest bits drawn as a picture ("visual attack"). It is known to
    show crude hiding mainly in pictures with large flat areas; in camera photos the
    lowest bits look like noise anyway (not tried here). It can be added later.
- [x] **9d. Every result checked before it is saved.** Hiding already holds the
  original in memory, so the `stego check` tests run on it and on the result before
  anything is written, and what changed is reported. Nothing extra is written.
  Done in `detect.checked`, used by `stego embed` and the window's hide page:
  - **What is reported:** "Checked before saving: the detection tests saw no
    notable change (the largest: Calibration, −0.1 points)", or, for each test whose
    verdict changed or whose score moved notably, from what to what ("Calibration
    can no longer judge the result: it looks re-saved after earlier compression"),
    with "A shorter message changes the image less." Notable is 2 points for SPA and
    RS, 3 for calibration (rougher in small pictures: this tool moved it by up to 1.6
    points in a 640 × 480 one) and 0.1 for the chi-square attacks. The command line
    prints it after the summary; the window adds it to the summary, and the status
    bar turns amber instead of green when something is notable.
  - **Reported, not refused.** On the ten photos (JPEGs as taken, and PNGs at 1600
    pixels) normal mode was never notable, with 200 bytes or at the limit: scores
    moved by at most 0.22 points. Sturdy mode in PNGs wasn't either (at most 1.65
    points). Sturdy mode in JPEGs was, at its limit on all 6 photos it could be used
    on (its bands leave the gaps of re-saving, so calibration can no longer judge
    the result) and with 200 bytes on 1 of 6 (calibration −3.1 points). That is what
    step 8d says of sturdy mode, so refusing would only stop sturdy mode; a refusal
    can be added later if normal mode ever shows notable changes.
  - **Cost:** the original is tested on a copy while hiding runs (in a second
    thread), so only the check of the result adds time: a median of 0.7 s for the
    JPEGs as taken (about 1 s at 12 MP, 1.5 s at 20 MP) and 0.4 s for the PNGs at
    1600 pixels; about 3 s for a 12 MP PNG, whose hiding takes 9 to 16 s. To get
    there, SPA and RS were rewritten to do the same sums with fewer copies (1.7 and
    2.4 times as fast, the same scores to the last digit). On by default;
    `stego embed --no-check` skips it. The progress bar gives hiding 90%, the check
    the rest.
  - The run-gui driver now also checks that hiding reports the check.
  - **Window height:** the report makes the hide page's status a little longer. In
    sturdy mode with both of its notes showing, the page wants about 940 pixels with
    a short file path (920 before), which fits a 1080-pixel screen with the window
    near the top. The page was already taller than smaller screens.
- [x] **9e. Tests that know how this tool works.** The person checking may know the
  method, only not the passphrase. Done in `src/stego/detect.py`, shown by `stego
  check`, the window's *Check an image* page and the check before saving:
  - **Band alignment, without the original** (PNG and JPEG). Sturdy mode leaves 9
    coarse brightness values of each block within 1/16 of a band of a band's middle,
    and moves a value only as far as that zone's edge (a first try, which counted
    values at the exact middles, gave sturdy results strongly negative scores). So the
    test counts the values in the zone (widened by half the file's own step in a
    JPEG, where it counts stored values, and by half a level in a PNG, for rounding)
    against those just outside it, up to a quarter of a band, and reports the excess
    in standard deviations. The planned reference, the picture shifted by 4 pixels,
    isn't needed: the values just outside the zone are a fairer one, also in JPEGs.
  - **Where it can't judge:** a JPEG whose own steps are coarser than sturdy mode
    allows (a third of a band: all re-saves at quality 75 and 60, and 4 photos as
    taken, which websites had compressed again); a JPEG re-saved after earlier
    compression, told by dips in the next coarsest values, which sturdy mode never
    changes (10 more); and a PNG decoded from a JPEG, whose values sit on that JPEG's
    steps (told the same way; 10 of the 20 untouched PNGs). Without these, untouched
    photos scored up to +148.
  - **Measured** on the same photo variants as 9a, plus this tool's results.
    Untouched photos it could judge: −40 to +1.5 (36 JPEGs) and −5.8 to +1.7 (10
    PNGs), so the normal range goes up to +3 and "strong" starts at +6. Normal mode
    never moved it. Sturdy mode: in photos shrunk and saved again (as `--fit` makes
    them), 200 bytes scored +7.1 to +19 (all 10 strong) and the limit +58 to +99; in
    PNGs at 1600 pixels, +9.5 to +21 and +62 to +109 (8 judged); in JPEGs as taken,
    the limit +59 to +248 (all 6), but 200 bytes only −33 to +12 (1 strong, 1
    unusual), as these photos' own values score low to begin with.
  - It is also part of the check before saving (9d), which now reports sturdy mode
    in every image it can judge ("Band alignment moved from −15.3 to +27.7, now far
    outside the range of untouched photos"). It takes 0.03 s for a 12 MP JPEG and
    0.75 s for a 12 MP PNG.
  - **Notes on the file** (`detect.file_notes`), facts rather than verdicts, listed
    after the tests: for a JPEG, whether its tables are libjpeg's standard ones and
    at which quality, the camera and the software its metadata names, and data after
    the picture (another image listed in an MPF index, as cameras' previews are, or
    bytes that aren't, where some hiding tools put theirs); for a PNG, the software
    its metadata names and whether its picture data is compressed exactly as Pillow
    compresses it, as this tool's PNG results are. Pillow's compression is told by
    compressing about 1.5 MB of the top of the picture again and comparing the first
    quarter of the stream: every Pillow-made PNG here was recognised (21), and none
    saved with other settings. Up to 0.6 s for a 12 MP PNG.
  - **Not done as planned:** "a camera's name with standard encoder tables" as a
    sign of re-saving. 7 of the 10 photos use libjpeg's standard tables, among them
    a Pixel 3's straight from the phone and two Fujifilm cameras', so the note only
    states the tables. A header layout unlike any camera's would need a collection of
    cameras' layouts, and a progressive photo saved as baseline can't be told from
    the file alone.
  - **Window height:** a sturdy result's report is now a sentence longer; with a
    short file path the page wants about 960 pixels in sturdy mode.
- [x] **9f. A modern detector, as a developer tool.** Step 8a's cost functions were
  designed against machine-learning detectors, which this project couldn't run.
  This step runs one. Done in `tools/steganalysis.py` (the detector) and
  `tools/modern_detector.py` (the experiment), tested in `tests/test_steganalysis.py`:
  - **Features:** SPAM (Pevný, Bas & Fridrich, 2010; 686 numbers) for PNGs, DCTR
    (Holub & Fridrich, 2015; 8000) for JPEGs. **Classifier:** the ensemble of Fisher
    linear discriminants used in research (Kodovský, Fridrich & Holub, 2012): 51
    learners on random subsets of the features and bootstrap samples, the subset
    size chosen by out-of-bag error, and at most the number of training pairs. All
    in numpy; DCTR takes 0.7 s per 512 × 512 image.
  - **Photos:** 1,000 of BOSSbase 1.01's 10,000 (the research set: grayscale, 512 ×
    512, never compressed; downloaded from Binghamton University's lab, 1.7 GB),
    each as a PNG and as JPEGs at quality 75 (the research standard) and 95 (closer
    to a camera's). Each photo with each method and size; 2 hours to build on 3
    processes, 20 minutes to train and test.
  - **Measured** as the detection error P_E (the average of false alarms and misses
    at the best threshold; 0.5 is guessing), trained on 500 photos and tested on the
    other 500, over 5 random halvings (spread ±0.001 to ±0.010). Sizes are hidden
    bits per usable value (per pixel, per non-zero AC value); this tool's larger
    sizes were made by raising its limit for the experiment.

    | Method and size | JPEG q75 | JPEG q95 | PNG |
    |---|---|---|---|
    | This tool, 0.5% | 0.485 | 0.494 | 0.493 |
    | This tool, 1% | 0.483 | 0.490 | 0.490 |
    | **This tool, 2% (the safe limit)** | **0.481** | **0.490** | **0.489** |
    | This tool, 5% | 0.465 | 0.485 | 0.475 |
    | This tool, 10% | 0.418 | 0.468 | 0.453 |
    | This tool, 20% | 0.304 | 0.402 | 0.393 |
    | Layout 1 (step 7), 2% | 0.360 | 0.426 | 0.473 |
    | Plain (steps 4/5), 2% | 0.188 | 0.203 | 0.342 |
    | Lowest bits overwritten, 2% | | | 0.346 |
    | Plain, 10% (shows the detector works) | 0.003 | 0.004 | 0.184 |

    At quality 75 many BOSSbase photos are so smooth that even the smallest message
    (54 bytes of overhead) is more than these shares: the messages averaged 1.6%,
    1.7% and 2.3% instead of 0.5%, 1% and 2%. This tool refuses such photos, so the
    real figures are, if anything, closer to 0.5.
  - **The 2% safe limit holds** against this detector: at it, the detector does
    barely better than guessing in every format, while cruder methods of the same
    size are caught (P_E 0.19 to 0.35), and this tool's step 7 layout noticeably
    more often than now (0.36 against 0.48 at quality 75). Step 8a's cost functions
    are what makes the difference. The limit stays at 2%: the detector is far from
    the strongest there is (below), and 5% already starts to show at quality 75.
  - **What this doesn't show:** stronger detectors would do better. More training
    photos (research uses 5,000 or more) sharpen this one; SRM (34,671 features)
    beats SPAM for pixels, GFR beats DCTR for JPEGs; deep-learning detectors (SRNet
    and the like) beat both, but need PyTorch and a GPU and are out of scope. Color
    photos also give a detector more to work with than BOSSbase's grayscale ones.
  - **Stays in `tools/`:** a detector trained on one set of photos raises false
    alarms on other cameras' photos, so `stego check` would mislead.
  - The BOSSbase images and the photos made from them were deleted afterwards.
- [x] **Fix: the window ran past the bottom of the screen.** After hiding in sturdy
  mode the report made the window 1,052 pixels tall, past the taskbar of a
  1080-pixel screen, and the page was already taller than smaller screens. Each page
  now sits on a canvas that scrolls: the window still grows to show everything, but
  only as far as the bottom of the screen (above the taskbar, on the screen it is
  on), and then the page scrolls, with a thin scroll bar in the right margin.
  - A new report scrolls into view; the wheel scrolls the page (a message box under
    the pointer scrolls itself first), and Tab brings the field it moves to into view.
  - The window is never shrunk because it was moved; it shrinks again when the content
    does. The smallest size the window can be made also leaves room on short screens.
  - Checked in the real window: at the top of a 1080-pixel screen, placed low on it,
    resized by hand and at 150% scaling. Two tests in `tests/test_gui.py`.

**Steps 10a–10d: a sturdy message that survives shrinking.** Most apps shrink large
photos, and today's sturdy mode measures its values in the photo's own 8x8 grid, so
any resize erases it. `--fit` (8e) only helps if the sender guesses the app's size.
The new kind of sturdy message survives an app shrinking the photo to any size down
to a size the sender picks, with re-saving on top. Ground rules:

- **The sender picks the smallest size it must survive:** 1280, 960 or 640 pixels on
  the longer side. A smaller size survives more apps but holds less. A photo smaller
  than the size picked is refused for it (10b): an app keeps it as it is, so a
  smaller size does the job.
- **Reading needs no option.** The reader tries normal mode, then sturdy layout 1,
  then each size, so it takes a little longer when there is nothing to find. Every
  image made so far reads as before.
- **Not cropping, filters or screenshots.** A crop moves the picture against the
  grid the values are measured on, and finding it again means searching shifts and
  scales. That is a different technique (synchronization patterns), so it's not in
  this plan. Square crops, as some apps make for previews, still erase the message.
- **No new dependencies.**

What a first measurement showed, on the ten photos (scratch scripts, not kept; to
be redone properly in 10a):

- **Measuring today's sturdy values on a shrunk copy isn't enough.** The reader
  shrinks what it receives to the size picked (Lanczos), and measures the same 9
  coarse values there. If the app shrinks with Lanczos or bicubic, the values move by
  at most a quarter of a band (99% of them), and they would survive. But box and
  bilinear shrinking, which many apps and browsers use, fold the photo's fine detail
  into the coarse values: they move by 0.5 to 1.3 bands, and by 5 with
  nearest-neighbour shrinking. Only a small part of that is the filters' different
  gains (0.87 to 1.0); most is fine detail folded down, which the reader can't undo.
- **Spreading each bit over many values works** (spread-transform dither
  modulation, from robust watermarking). Each bit is carried by the sum of 8
  scattered coarse values, each counted plus or minus by a key, placed on a keyed
  lattice. Fine detail folded down is different in each value, so it partly cancels
  in the sum. In 640 pixels this carried about 3,000 bits, before error correction.
  After shrinking with Lanczos, bicubic, bilinear or box to 1 to 2.5 times 640 and
  re-saving at quality 70, at most 2% of the bits came back wrong (most often none).
  Nearest-neighbour shrinking to exactly 640 got 7 to 47% wrong, but few apps use it
  for photos. One photo got 10% wrong because the app's size rounded to a width one
  pixel off from the sender's, so the reader has to try the neighbouring sizes too.
- **What it costs:** the changes are smooth, spread over about 50 × 50 pixels in a
  12 MP photo, with a PSNR of about 43 dB and the largest change 10 to 12 levels.
  That is much more change than today's sturdy mode (56–68 dB for 200 bytes), all at
  once over the whole photo. Costs that keep changes out of flat areas such as sky
  are still to do. (10a measured these properly, and chose differently: see there.)

- [x] **10a. Choose the method and its numbers (a developer tool).** Done in
  `tools/survive_shrinking.py` (its parts tested in `tests/test_survive_shrinking.py`):
  it hides random bits with given settings, runs the result through 28 app pipelines
  and reports, for each, the share of wrong bits and how much of the error
  correction's power the worst codeword needed, with PSNR, the largest change, the
  change in the photo's flattest quarter, times and pictures. Its defaults are the
  settings chosen. Nothing shipped changed.
  - **Pipelines:** re-saving at quality 70 without shrinking; Pillow's Lanczos,
    bicubic, bilinear, box and nearest to 1, 1.37, 1.6 and 2.5 times the size picked,
    each re-saved at 70 with halved color resolution; bilinear at 1.37 times with
    quality 60, 85, and 90 with full color resolution; JPEG decoding at a reduced size
    (Pillow's `draft`) then bicubic; forwarded (bicubic to 1.6 times at 80, then
    bilinear to the size at 70); turned, then box-shrunk. The result is first saved as
    this tool saves (a JPEG with the photo's own tables).
  - **The values: the pixels of a copy a quarter of the size picked** (160 pixels for
    640), not the coarse DCT values of 8x8 blocks at the size picked. Both survived
    about as well for the same change. But the blocks' edges, enlarged, showed in sky
    at full capacity as a faint grid of 50-pixel squares, and decoding at a reduced
    size, which rounds an odd size up by half a pixel, shifted a 2,779-pixel-wide
    photo against the blocks enough to lose the message at 1280 even at the largest
    step tried. The small copy's changes enlarge to soft bumps with no edges, and half
    a pixel is an eighth of one of its pixels.
  - **8 values per bit**, each scattered by the key. More values per bit lowered wrong
    bits a little (with block values, the worst pipeline: 0.5 to 2.5% for one value, 0 to
    1.4% for 16). The
    total change depends only on how many bits are hidden, so a short message uses
    only the bits it needs.
  - **The change goes where the picture is busy.** The reader sees only each bit's
    sum, so the change can be shared among its values in any way: by busyness at the
    size picked (power 1, at most 4 times the photo's median), and less over clipped
    colors. Shared evenly, 100 bytes in 640 left dark blotches in the haze above a
    horizon in a 12 MP photo. Shared by busyness, none could be seen, the change in
    the flattest quarter halved (2.0 to 1.0 levels there, less on other photos), and
    PSNR fell by 1 dB. Power 2
    lowered flat-area change a little more but made the largest change up to 27.
  - **The step: 16 brightness levels, and larger where a photo needs it.** At 640
    and full capacity on four photos, step 12 lost one photo's message and 14 left
    one at 0.6 of the codeword's power, while 16 kept every pipeline at 0.2 or less
    (the check before saving allows 0.5). On all ten photos at step 16, 9 of 10 pass
    the check at 640, 7 at 960 and 5 at 1280: box shrinking and decoding at a reduced
    size fold fine texture (granite, gravel, film grain) into the small copy, more so
    at the larger sizes. Larger steps rescued every one: 24 for the one at 640, 20 to
    24 at 960, 20 to 28 at 1280. So 10b should try steps 16, 20, 24, 28 and 32 and use
    the smallest that passes the check before saving; the reader tries each.
  - **The safe limit: 1/8 of the values at step 16, and less at larger steps**, so the
    total change stays the same: bits times step squared at most that of step 16 at
    1/8. A 4:3 photo then holds:

    | Size picked | Step 16 | 20 | 24 | 28 | 32 |
    |---|---|---|---|---|---|
    | 640 | 133 B | 61 B | 22 B | 0 | 0 |
    | 960 | 382 B | 221 B | 133 B | 80 B | 45 B |
    | 1280 | 733 B | 445 B | 288 B | 193 B | 133 B |

    (3:2 photos hold about 15% less.) Without that rule, a photo that needs step 24
    at 1280 showed the change at full capacity: faint mottling on skin in a scanned
    1,472-pixel film portrait, where the copy's pixels are only 4.6 photo pixels
    apart. With 200 bytes it couldn't be seen.
  - **What it costs:** at step 16 and full capacity, PSNR 40–42 dB, the largest
    change 11 to 22 levels, and 0.7 to 2 levels in the flattest quarter. That is more
    change than sturdy layout 1 (56–68 dB for 200 bytes), but spread smoothly where
    the picture is busy. Checked by eye at 100% on five photos (one with sea, sky and a
    hillside, two gravestones, a phone photo, a film portrait): no change could be seen
    at step 16, nor at 28 on the gravestones.
  - **What it doesn't survive:** nearest-neighbour shrinking (most photos lose the
    message at the size picked, some up to 1.6 times it), as expected; few apps use it
    for photos.
  - **Neighbouring sizes:** an app's rounding can make a received photo's shape give a
    copy a pixel off from the sender's (a 1600 × 1195 photo makes 160 × 120, an app's
    642 × 479 makes 160 × 119), so reading tries the sizes a pixel either way.
  - **Times:** hiding takes 0.6 to 10 s (1.4 to 20 MP) at one step, mostly shrinking
    and enlarging at full size four times (three correction passes; what is left is
    at most 0.03 of half a step). Reading one size takes 0.05 to 0.8 s, shrinking the
    received picture included.
  - **The error correction stays as layout 1's** (the salt and header with as many
    check bytes as data bytes, the payload with half as many): with the step chosen
    per photo, every pipeline but nearest-neighbour needed at most half its power.
- [x] **10b. Sturdy layout 2, in the package.** Done in `src/stego/shrinking.py`,
  with 10a's settings; `core.hide`, `hide_for`, `safe_capacity`, `check_fits` and
  `sturdy_problem` take `survives=640`, `960` or `1280` (and imply sturdy mode), and
  `HideResult` says the size and the step used. Reading tries normal mode, sturdy
  layout 1, then layout 2, with no option. Tested in `tests/test_shrinking.py` (67
  tests: every shrinking filter, forwarding, turning, a pixel's rounding, decoding at
  a reduced size, public keys, the limit, the steps, refusals, grayscale).
  - **Hiding** works out the change on the pixels first (three correction passes),
    adds it to the carrier, measures once more through the reader's shrinking and
    corrects what is left. New carrier methods: `add_luma` (a JPEG gets the change's
    DCT values, rounded to its own steps at random so nothing is lost on average and
    fine detail isn't touched; a PNG adds it to red, green and blue alike), and
    `checkpoint`, `restore` and `changed_since`, so a step that fails is taken back.
    The color channels of a JPEG are never touched.
  - **The step** is the smallest of 16, 20, 24, 28 and 32 whose result passes the check
    before saving. A message too big for the step a photo needs is refused with that
    step's limit, found by trying the step with as much of the message as fits it
    (otherwise the refusal would quote the next step's limit, and a message of that
    size might fail again). A photo no step works for is refused unchanged.
  - **The check before saving** runs six pipelines (re-saving at 70; box to the size
    and to 1.37 times it; bilinear; decoding at a reduced size; forwarded) and needs
    every codeword within half its power to fix bytes.
  - **Found on real photos: decoding at a reduced size stretches the picture.**
    libjpeg gives a whole number of pixels, so a 2,138-pixel-wide photo decoded at a
    quarter is 535 pixels wide with 534.5 pixels of content. Shrunk on, the picture is
    stretched by part of a pixel; that photo failed at every step. Reading now also
    tries the content ending a third and two thirds of a pixel short of the sender's
    right and bottom edges (whichever edges they became after turning), and the
    photo passes at step 16. These tries come after every plain one, so a message is
    still found quickly, and the reader goes on past a read that finds the message
    damaged, since another try may read it whole.
  - **A photo smaller than the size picked is refused** for it (the ground rule said
    it would be measured at its own size, but an app keeps such a photo as it is, so
    a smaller size does the job without the finer, more visible change).
  - **Real photos** (the ten, 200 bytes and at the step-16 limit, at each size; 60
    cases): 53 hidden, at step 16 except six 200-byte ones at 20 to 28 (fine texture
    at 960 and 1280). The 7 refused were messages at the limit on photos needing a
    larger step, each quoting a limit of 186 to 387 bytes. Every result at the limit
    read back after every pipeline of 10a's tool except nearest-neighbour shrinking.
    Brightness PSNR: 39.6–46 dB for 200 bytes, 39.2–42 dB at the limit.
  - **Times:** hiding takes 0.7 to 10 s at step 16 (1.4 to 20 MP) and up to 15 s when
    a larger step is needed. Reading a message is quick once found (0.1 s for a
    shrunk photo); finding nothing takes 1.0 to 1.7 s more than before for layout 2.
  - **What changes in a JPEG:** 1 to 4% of the brightness DCT values (of the 23 to 75%
    of blocks whose average moves, mostly by one step); layout 1 never touches the
    averages. The check before saving (9d) may notice; 10c looks at that.
  - Pinned by `tests/data/sample_sturdy_v2_640.jpg`, `_960.jpg`, `_1280.jpg`,
    `_960_shrunk.jpg` (turned, shrunk from 1200 to 1000 pixels and re-saved at 75)
    and `sample_key_sturdy_v2_640.jpg` (for `sample.key`), made with the real Argon2
    settings.
- [x] **10c. The command line and the window.** Done:
  - **Command line:** `stego embed photo.jpg -o out.jpg --survives-shrinking 1280` (or
    960, 640; implies `--sturdy`, works with `--to` and `--fit`). Plain `--sturdy`
    stays layout 1, for re-saving only. `stego capacity` lists each size with its
    limit, or why it can't be used, and says that photos with fine texture hold less.
  - **Window:** with sturdy mode ticked, "It survives: re-saving / shrinking to 1,280 /
    960 / 640 pixels". The image's note and the message's count follow the choice
    ("Surviving shrinking to 960 pixels, it can hide up to 382 bytes. Photos with fine
    texture need a stronger change, and then hold less."), and a photo smaller than
    the size says so before anything is asked. "Shrink it first" is shown only for
    re-saving: a message that survives shrinking leaves the shrinking to the app.
  - **The report after hiding** says what the message survives ("in sturdy mode, to
    survive shrinking to 960 pixels"), adds that the image's fine texture needed a
    stronger change when it did, and advises sending it to yourself first: apps may
    crop, or shrink more than others (`notes.after_hiding`). The sturdy-mode text now
    mentions the choice.
  - **The check before saving (9d)** on the ten photos with 200 bytes at each size (29
    hidden; one too big for its step): 2 notable, both calibration on the 1.4 MP film
    scan (4 and 5 points); elsewhere calibration moved by at most 3 points and band
    alignment by at most 2.4, and the other tests not at all. Reported, not refused,
    as for layout 1.
  - **No test for layout 2 in `stego check`:** band alignment (9e) measures layout 1's
    bands, which are the same in every image. Layout 2's lattice has a keyed offset
    and keyed signs for every unit, so without the passphrase there is nothing fixed
    to measure. What a detector could look for is the change itself (smooth, and in a
    JPEG in the blocks' averages); 9f's kind of detector would be the tool for that.
  - **README** and "Limits to know up front": shrinking is no longer the end of a
    sturdy message, cropping still is. The run-gui skill knows the new choice.
  - Tested in `tests/test_cli.py` (embed and read after an app-like shrink, capacity,
    an unknown size) and `tests/test_gui.py` (the choice, the notes, hiding and reading
    after a shrink, a photo too small). Checked in the real window with the run-gui
    driver (all steps pass) and a script that picks 960, hides, and reads back.
- [ ] **10d. Real photos, and real apps.** The simulated half is done; the real apps are
  for you to try, with the list below.
  - **Done: the ten photos through every pipeline** of 10a's tool, hidden with the finished
    package. Each result was saved, and each picture an app would deliver was written
    to a file and read back as `stego extract` reads it. At each size, a short message
    (200 bytes; 60 at 640, where 200 don't fit) and one at the limit: 60 cases, 1,618
    reads.
  - **What survived:** all 1,402 reads without nearest-neighbour shrinking gave the exact
    message: as saved, re-saved, shrunk with Lanczos, bicubic, bilinear or box, decoded
    at a reduced size, forwarded, turned. No read gave a wrong message.
    Nearest-neighbour shrinking lost 65 of 216: 33 of 60 at the size picked, 32 of 156
    at larger sizes. It stays a known limit (10a).
  - **The limit depends on the photo.** Seven messages (six at the limit, one of 200
    bytes) were refused because the photo needs a stronger change. Cut to the limit the
    refusal quoted (186 to 387 bytes), all seven were hidden and survived. All were on
    four photos, at 960 and 1280; at 640 every photo passed at step 16.
  - **Brightness PSNR:** 40.6-46.2 dB for the short messages, 39.2-42.0 dB at the limit.
  - **Times:** hiding took 1.3 to 36 s, with three running at once on a computer in use.
    Alone, the 20 MP photo took 12 to 19 s to hide in, 2 to 7 s to read at full size, and
    5 to 11 s when there was nothing to find.
  - **To do: real apps.** `app-test/CHECKLIST.md` lists what to try, with four pictures
    and a script that reads what comes back. The folder is ignored by git. Its photos
    were picked for having no people and no GPS location: five of the ten have one, and
    hiding keeps the camera's details.
- [x] **Fix: no warning about a photo's location.** Hiding keeps a photo's details, GPS
  location included, and nothing said so. Now `open_carrier` adds a warning when the
  EXIF or XMP details hold coordinates (empty or zero ones don't count), which `embed`,
  `capacity` and the window's hide page show before anything is hidden. The details
  themselves are kept as before. With `--fit` there is no warning, since the shrunk
  picture doesn't keep them. Tested in `tests/test_location.py`.
- [x] **Fix: calibration on small pictures.** It flagged a 383 x 480 painting with nothing
  hidden: its range of ±4 points came from photos of 1.4 MP and more, and with fewer
  blocks to count the score strays further.
  - **Measured** on 957 untouched small copies and crops of the ten photos (320 to 1600
    pixels, qualities 75, 85 and 93): 99% scored within about 7.5 divided by the square root
    of the number of 8x8 blocks, at every size (6.4 to 8.2).
  - **So the range is that,** rounded up to a whole point, and never less than ±4: ±15 points
    at 384 x 480, ±11 at 640 x 480, ±5 at 1600 x 1200. "Strong" starts at twice the range, as
    before. Below 2,500 blocks (about 400 x 400 pixels; it was 1,000) the test can't judge.
  - **Checked on** 2,000 other JPEGs, not used to choose the rule. Of the judged ones below
    6,500 blocks (about 640 x 640 pixels), 5% are flagged now and 40% were before. Among larger
    ones the share stays higher (10% to 35%): many are edited, or made by a computer.
  - **What it costs:** in 384 x 480 crops, changing 10% of the values is mostly missed now, 20%
    is flagged in 44 of 50 and 30% in all; at 800 x 800, 10% is flagged in 36 of 50. This tool
    at its limit was flagged in 3 of 197 crops, about as often as the untouched ones
    (3 of 200).
- [x] **11. Builds on GitHub, for Windows, Linux and Mac.** `.github/workflows/build.yml` runs
  the tests, builds the programs, tries them and keeps them as downloads, for Windows,
  Linux, and Macs with Apple's chips.
  - `packaging/stego.spec` now builds on all three: a file for each program, except the
    window on a Mac, which is an app (`Cryptographic Image.app`).
  - `packaging/try_programs.py` runs the built programs: the command line hides messages in
    a JPEG and a PNG, and one that survives shrinking, which the project's code reads back;
    and the window must open (on a Mac, only that it starts and keeps running is checked).
    `packaging/pack.py` packs them with the license.
  - **All three pass on GitHub,** and their programs are kept.
  - **Taken out again:** the build for Intel Macs, since GitHub had no machine for it in 3 of 4
    tries, which failed the whole run; and a draft release made from a version tag, which
    wasn't needed.
  - **Macs: the window hung before it opened,** in the tests on both kinds. On the Intel
    one it was caught rewrapping notes: text wraps at the page's width, but the page's width
    also followed the wrapped text, so the two could go back and forth for ever. It
    couldn't be made to happen on Windows with the real text, at a Mac's scale or with other
    fonts, only with text made to wrap that way. Now a page's width starts at what the
    window's smallest width leaves room for and only grows, so it has to settle; a test that
    looped before passes. With that, the Mac with Apple's chip passed every test and
    step. An Intel Mac hasn't run it since.
  - **Macs: an error while starting,** found in that run's log: the window can show before it
    is set up, and then worked out its height too early. It did no harm (the height is worked
    out again at the end), and now it waits (`App._room`).

## Commands

```
stego-gui                                        (a window for all of the below)
stego capacity photo.jpg
stego embed photo.jpg -o out.jpg                 (asks for the message, then the passphrase twice)
stego extract out.jpg                            (asks for the passphrase, prints the message)
stego keygen -o my.key                           (a key pair; prints the public key, pub1...)
stego embed photo.jpg -o out.jpg --to pub1...    (only the key's owner can read it)
stego extract out.jpg --key my.key               (asks for the key file's passphrase)
stego embed photo.jpg -o out.jpg --sturdy        (survives re-saving; reading needs no option)
stego embed photo.jpg -o out.jpg --sturdy --fit 1600   (shrinks it first, for apps that shrink photos)
stego embed photo.jpg -o out.jpg --survives-shrinking 1280   (survives shrinking to 1280, 960 or 640 too)
stego check photo.jpg                            (well-known tests for hidden data; no passphrase)
```

## Limits to know up front

- **Re-compressing the image destroys the message,** unless it was hidden in
  sturdy mode (step 8d). Most social media and messaging apps re-save uploaded
  images. Send the image as a file: an email attachment, a cloud link, or "send
  as document". Sturdy mode survives re-saving at JPEG quality 70 or more, holds
  far less, and is easier to detect. With `--survives-shrinking` (steps 10a–10c) it
  also survives shrinking to as small as 1280, 960 or 640 pixels, and holds less
  again. Cropping still erases it.
- **Fooling the eye is easy; fooling dedicated detection software is harder.**
  Modern detectors can flag images carrying a lot of hidden data, so the tool
  caps messages well below the image's maximum. A short text message in a normal
  phone photo uses a tiny fraction of the space, which is where it's hardest to
  detect.
- **The passphrase is what keeps it secure,** not keeping the method secret.

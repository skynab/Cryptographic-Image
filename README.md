# Cryptographic-Image
Small project for making a program that takes messages, encrypts them, embeds that information into an image, then alternately allows you to decrypt an image.

See [PLAN.md](PLAN.md) for the design and build steps.

## Usage

Works with JPEG and PNG images. A JPEG straight from a camera or phone is the best
choice: the message goes into its compression data, so any change looks like ordinary
JPEG noise. The result keeps the original's format (JPEG in, JPEG out).

```powershell
stego capacity photo.jpg                          # how much can be hidden safely
stego embed photo.jpg -o out.jpg                  # asks for the message, then a passphrase twice
stego extract out.jpg                             # asks for the passphrase, prints the message
stego extract out.jpg -o message.txt              # or save it to a file
```

Instead of agreeing on a passphrase, the person who should read the message can make
a key pair and send you their public key (it starts with `pub1`):

```powershell
stego keygen -o my.key                            # they make keys; prints their public key
stego embed photo.jpg -o out.jpg --to pub1...     # you hide a message only they can read
stego extract out.jpg --key my.key                # they read it with their key file
```

The key file is locked with its own passphrase. Keep it, and that passphrase, safe:
without both, messages hidden for the key can't be read by anyone.

Typing the message at the prompt keeps it out of your shell's history. You can also
use `-f message.txt` to read it from a file, or `-m "message"` for quick tests, but
PowerShell saves every command you type, including the message.

If you'd rather not use a terminal, `stego-gui` opens a small window that does the
same: one page hides a message (choose the image, type the message, lock it with a
passphrase or someone's public key, then choose where to save), one reads a message,
one makes keys, and one checks an image for hidden data (see below). It saves nothing
but the files you choose, though Windows' own file dialogs remember recently used folders, as they do
for every program.

Share the result exactly as it is (email attachment, cloud link). Apps that re-save
images, such as most social media and messaging apps, erase the message. Delete the
original image afterwards so the two can never be compared.

The result keeps the photo's details, such as the camera, the date and, in many phone
photos, the GPS location where it was taken. If there is a location, `embed`, `capacity`
and the window warn you; remove it from the photo before hiding if it matters.

If the image has to pass through an app that re-saves it, hide the message in sturdy
mode instead (`--sturdy`, or *Sturdy mode* in the window). It then survives being
re-saved as a JPEG at quality 70 or more, even in another format or turned upright,
but not being resized or cropped. Sturdy mode holds much less (about 8 KB in a
12-megapixel photo), changes the image more, and is easier for detection software to
notice. It needs a photo straight from a camera or phone, or a PNG: not a JPEG that was
already compressed strongly.

Most apps also shrink large photos. To survive that too, pick the smallest size an app
may shrink the photo to: `--survives-shrinking 1280`, `960` or `640` (in the window,
*It survives: shrinking to ...*). The message then survives the photo being shrunk to
any size down to that, by any of the usual methods, and re-saved, but not cropped. It
holds less again: about 730, 380 or 130 bytes in a 4:3 photo, and less in photos with
fine texture (granite, gravel, film grain), which need a stronger change; hiding says
so. The photo must be at least the size picked.

The older way still works: `--fit 1600` shrinks the photo first so its longer side is
at most 1600 pixels (use the app's size or less), so an app that keeps that size leaves
it alone. The result keeps its color profile but none of the camera's other details,
such as the date and place. Either way, send the image to yourself through the app
first and check that the message can still be read. Reading needs no option:

```powershell
stego embed photo.jpg -o out.jpg --sturdy                     # works with --to as well
stego embed photo.jpg -o out.jpg --survives-shrinking 1280     # implies --sturdy
stego embed photo.jpg -o out.jpg --sturdy --fit 1600
stego extract received.jpg                                    # the same as for any other image
```

To see what well-known detection tests make of an image, yours or one you were sent,
check it (or use the window's *Check an image* page). Each test looks for one kind of
hiding and its score is compared with those of untouched photos; no passphrase is
needed or asked for:

```powershell
stego check out.jpg                               # or several images at once
```

One test looks for this tool's own sturdy mode, which it usually notices, as sturdy mode
is meant to survive re-saving rather than to escape such tests. After the tests come a few
facts about how the file was made, of the kind forensic software reports.

A normal result doesn't prove that nothing is hidden: most of these tests are built to
catch cruder hiding than this tool's, and this tool's normal-mode results pass them. Pictures
that were edited or made by a computer can score outside the range with nothing hidden.
Small pictures give the calibration test less to count, so its range is wider for them, and
below about 400 x 400 pixels it doesn't judge: use a photo of 1600 pixels or more for a
sharper check.

Hiding runs the same tests on the original and on the result before saving it, in memory,
and says whether any score moved much or any verdict changed. It saves the result either
way. The check adds about a second to a 12-megapixel JPEG and a few seconds to a large
PNG; `--no-check` skips it.

## Standalone programs

For people who don't have Python, there are self-contained programs (Python and every
library included) for Windows, Linux and Mac: the window and the command line.

### Built by GitHub

Every push to `dev` or `main`, and every pull request, is tested and built on GitHub for all
of them (`.github/workflows/build.yml`), except pushes that only change `.md` files. The
built programs are tried before they are kept: the command line has to hide messages, and
the window has to start. To get them, open the repository's *Actions* tab, pick a run, and
download from *Artifacts* at the bottom (GitHub asks you to sign in, and deletes them after
90 days by default):

| Download | For |
|---|---|
| `...-windows-x64.zip` | Windows 10 and 11 |
| `...-linux-x64.tar.gz` | Linux on 64-bit Intel or AMD, with glibc 2.39 or newer (such as Ubuntu 24.04) |
| `...-mac-apple-silicon.tar.gz` | Macs with an M1 chip or newer |

There is no download for older, Intel Macs: GitHub seldom had a machine free to build it. On
such a Mac, build the programs as below.

**On a Mac,** the programs aren't signed by a developer known to Apple, so the first start is
blocked. After trying to open the app once, allow it in System Settings, Privacy & Security,
*Open Anyway*. Only do that for a copy you built yourself or got directly from someone you trust.

### Built on your own computer

This builds for the system it runs on. On Windows:

```powershell
.venv\Scripts\python -m pip install -e ".[build]"
.venv\Scripts\pyinstaller packaging\stego.spec
```

This makes `dist\stego-gui.exe` (the window, about 36 MB) and `dist\stego.exe` (the
command line, about 33 MB). Each is a single file that can be copied anywhere and run
as it is; nothing gets installed. Hand out `stego-gui.exe` to people who'd rather not use
a terminal.

- **Starting takes a few seconds,** since the program unpacks itself into a temporary
  folder each time (and removes it on closing). The first start on a computer can take
  10-15 s while Windows checks the new files.
- **Windows may warn about it,** because the programs aren't signed: SmartScreen says
  "Windows protected your PC" for files downloaded from the internet. "More info", then
  "Run anyway", starts it. Only do that for a copy you built yourself or got directly
  from someone you trust.
- Build again after changing the code: the programs contain the code as it was when
  they were built.

## Development setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

The `stego` command is then available as `.venv\Scripts\stego`, and the window as
`.venv\Scripts\stego-gui`.

To measure how much hiding changes an image, and how classic detectors react compared
with cruder methods:

```powershell
.venv\Scripts\python tools\evaluate.py photo.jpg
```

To test the tool against a modern detector (research features and a trained classifier),
on a folder of untouched grayscale photos such as the BOSSbase research set (a separate
download), then report how often the detector tells changed photos from untouched ones:

```powershell
.venv\Scripts\python -I tools\modern_detector.py build --images <folder> --out <work folder> --count 1000
.venv\Scripts\python -I tools\modern_detector.py report --out <work folder>
```

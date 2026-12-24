# Cryptographic-Image
Small project for making a program that takes messages, encrypts them, embeds that information into an image, then alternately allows you to decrypt an image.

See [PLAN.md](PLAN.md) for the design and build steps.

## Usage

Works with JPEG and PNG images. A JPEG straight from a camera or phone is the best
choice: the message goes into its compression data, so any change looks like ordinary
JPEG noise. The result keeps the original's format (JPEG in, JPEG out).

```powershell
stego capacity photo.jpg                          # how much can be hidden safely
stego embed photo.jpg -o out.jpg -m "message"     # or -f message.txt; asks for a passphrase twice
stego extract out.jpg                             # asks for the passphrase, prints the message
stego extract out.jpg -o message.txt              # or save it to a file
```

Share the result exactly as it is (email attachment, cloud link). Apps that re-save
images, such as most social media and messaging apps, erase the message. Delete the
original image afterwards so the two can never be compared.

## Development setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

The `stego` command is then available as `.venv\Scripts\stego`.

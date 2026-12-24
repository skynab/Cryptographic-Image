# Cryptographic-Image
Small project for making a program that takes messages, encrypts them, embeds that information into an image, then alternately allows you to decrypt an image.

See [PLAN.md](PLAN.md) for the design and build steps.

## Usage

PNG images only for now (JPEG is next).

```powershell
stego capacity photo.png                          # how much can be hidden safely
stego embed photo.png -o out.png -m "message"     # or -f message.txt; asks for a passphrase twice
stego extract out.png                             # asks for the passphrase, prints the message
stego extract out.png -o message.txt              # or save it to a file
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

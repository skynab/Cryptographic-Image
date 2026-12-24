# Cryptographic-Image
Small project for making a program that takes messages, encrypts them, embeds that information into an image, then alternately allows you to decrypt an image.

See [PLAN.md](PLAN.md) for the design and build steps.

## Development setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

The `stego` command is then available as `.venv\Scripts\stego`.

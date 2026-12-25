"""Draws the programs' icon: a photo with a padlock on its corner.

    .venv\\Scripts\\python tools\\make_icon.py

writes src/stego/icon.png (the window's icon, 256 x 256) and packaging/stego.ico (the .exe files'
icon, at every size Windows asks for). Both are kept in the repository, so building doesn't need
this script; run it again only to change the drawing.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SCALE = 4  # drawn at 1024 x 1024 and scaled down, which smooths the edges
SIZE = 256 * SCALE
ICON_SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]

SKY_TOP, SKY_BOTTOM = (74, 144, 194), (158, 212, 236)
SUN = (247, 201, 72)
FAR_HILL, NEAR_HILL = (91, 170, 91), (52, 128, 62)
FRAME = (250, 250, 248)
EDGE = (40, 52, 66)
LOCK_BODY, LOCK_SHACKLE, KEYHOLE = (47, 62, 78), (150, 163, 176), (247, 201, 72)


def px(value: float) -> int:
    """A length given for the 256-pixel icon, at the drawing's scale."""
    return round(value * SCALE)


def photo() -> Image.Image:
    """The photo: a white card with a landscape in it, on a transparent background."""
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    card = (px(12), px(28), px(212), px(196))
    draw.rounded_rectangle(card, radius=px(18), fill=FRAME, outline=EDGE, width=px(6))

    inside = (px(28), px(44), px(196), px(180))
    scene = Image.new("RGBA", (inside[2] - inside[0], inside[3] - inside[1]))
    scene_draw = ImageDraw.Draw(scene)
    width, height = scene.size
    for y in range(height):  # the sky, lighter towards the horizon
        t = y / max(1, height - 1)
        color = tuple(round(a + (b - a) * t) for a, b in zip(SKY_TOP, SKY_BOTTOM))
        scene_draw.line([(0, y), (width, y)], fill=color)
    scene_draw.ellipse((px(112), px(14), px(146), px(48)), fill=SUN)
    scene_draw.ellipse((px(-40), px(70), px(120), px(200)), fill=FAR_HILL)
    scene_draw.ellipse((px(50), px(84), px(230), px(230)), fill=NEAR_HILL)
    mask = Image.new("L", scene.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, height - 1), radius=px(8), fill=255)
    image.paste(scene, inside[:2], mask)
    return image


def lock(image: Image.Image) -> None:
    """The padlock, over the photo's lower right corner."""
    draw = ImageDraw.Draw(image)
    # The shackle: a thick arch, drawn as a ring with its lower half covered by the body.
    draw.rounded_rectangle((px(158), px(112), px(232), px(196)), radius=px(37), outline=EDGE, width=px(24))
    draw.rounded_rectangle((px(164), px(118), px(226), px(190)), radius=px(31), outline=LOCK_SHACKLE, width=px(12))
    body = (px(138), px(160), px(252), px(250))
    draw.rounded_rectangle(body, radius=px(16), fill=LOCK_BODY, outline=EDGE, width=px(6))
    draw.ellipse((px(184), px(184), px(206), px(206)), fill=KEYHOLE)
    draw.polygon([(px(189), px(200)), (px(201), px(200)), (px(204), px(228)), (px(186), px(228))], fill=KEYHOLE)


def main() -> None:
    image = photo()
    lock(image)
    large = image.resize((256, 256), Image.Resampling.LANCZOS)
    large.save(ROOT / "src" / "stego" / "icon.png", optimize=True)
    sizes = [image.resize((size, size), Image.Resampling.LANCZOS) for size in ICON_SIZES]
    sizes[-1].save(
        ROOT / "packaging" / "stego.ico", sizes=[(s, s) for s in ICON_SIZES], append_images=sizes[:-1]
    )


if __name__ == "__main__":
    main()

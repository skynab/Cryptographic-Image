"""The window's colors, worked out from WinUI's tokens (no window needed)."""

from stego import theme


def test_tokens_are_blended_onto_the_surface_under_them():
    base = theme.blend(theme.BASE, (0, 0, 0))
    assert base == (0xF3, 0xF3, 0xF3)  # opaque: the same over anything
    card = theme.blend(theme.CARD_FILL, base)
    assert card == (0xFB, 0xFB, 0xFB)  # white at 70% over the base
    assert theme.blend(theme.TEXT_PRIMARY, card) == (0x1B, 0x1B, 0x1B)  # black at 89%
    assert theme.hexcolor(theme.blend(theme.CARD_STROKE, base)) == "#e5e5e5"


def test_faded_colors_lie_between_the_two():
    accent = (0x00, 0x5F, 0xB8)
    assert theme.faded(accent, 1, (255, 255, 255)) == accent
    assert theme.faded(accent, 0, (255, 255, 255)) == (255, 255, 255)
    assert theme.faded(accent, 0.9, (243, 243, 243)) == (24, 110, 190)


def test_the_accent_color_is_a_color():
    color = theme.accent_color()
    assert len(color) == 3 and all(isinstance(c, int) and 0 <= c <= 255 for c in color)


def test_the_accent_color_falls_back_off_windows(monkeypatch):
    monkeypatch.setattr(theme.sys, "platform", "linux")
    assert theme.accent_color() == theme.DEFAULT_ACCENT

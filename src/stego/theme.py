"""How the window looks: Windows 11's design, light theme, drawn with Tk.

The values follow Microsoft's design guidance for Windows apps (learn.microsoft.com/windows/apps/
design):

- Typography: Segoe UI Variable, or Segoe UI where it is missing (Windows 10). Body text 14 px,
  captions (the notes under fields) 12 px; regular weight, sentence case.
- Spacing: 8 px between controls and between a control and its header, 12 px between a control
  and its label and between cards, 16 px from a surface's edge to its contents.
- Geometry: corners of 4 px on controls (buttons, text boxes, check boxes, bars) and 8 px on
  cards; strokes 1 px.
- Layering: a solid base layer (Mica's fallback color, as Windows 10 and Tk can't show Mica),
  with the content on cards.
- Color: WinUI's light-theme tokens (microsoft-ui-xaml, controls/dev/CommonStyles/
  Common_themeresources_any.xaml), and the accent color chosen in Windows' settings.

Tk can't round corners or blend see-through colors, so each shape is drawn here as a small
picture (with Pillow, already a dependency), its colors blended onto the surface it sits on, and
ttk stretches the middle of the picture while keeping its corners. Sizes are in Windows'
effective pixels (1/96 inch) and scaled to the screen.
"""

from __future__ import annotations

import base64
import io
import sys
import tkinter as tk
from collections.abc import Callable
from tkinter import font as tkfont
from tkinter import ttk

from PIL import Image, ImageDraw

Rgb = tuple[int, int, int]

# --- Design values ---

# WinUI's light-theme color tokens, as WinUI writes them: 0xAARRGGBB (alpha first).
TEXT_PRIMARY = 0xE4000000
TEXT_SECONDARY = 0x9E000000
TEXT_DISABLED = 0x5C000000
TEXT_ON_ACCENT = 0xFFFFFFFF
ACCENT_DISABLED = 0x37000000
CONTROL_FILL = 0xB3FFFFFF  # at rest
CONTROL_FILL_SECONDARY = 0x80F9F9F9  # under the pointer
CONTROL_FILL_TERTIARY = 0x4DF9F9F9  # pressed, or disabled
CONTROL_FILL_INPUT_ACTIVE = 0xFFFFFFFF  # a text box being typed in
CONTROL_STROKE = 0x0F000000
CONTROL_STROKE_SECONDARY = 0x29000000  # the lower edge of a button
CONTROL_STRONG_STROKE = 0x72000000  # the lower edge of a text box, check boxes, the progress track
CONTROL_STRONG_FILL = 0x72000000  # the scroll bar's thumb
CARD_FILL = 0xB3FFFFFF
CARD_STROKE = 0x0F000000
BASE = 0xFFF3F3F3  # SolidBackgroundFillColorBase, Mica's solid fallback
SUBTLE_FILL_SECONDARY = 0x09000000  # a tab under the pointer; an empty check box under it
SUBTLE_FILL_TERTIARY = 0x06000000  # an empty check box
CRITICAL = 0xFFC42B1C
CAUTION = 0xFF9D5D00
SUCCESS = 0xFF0F7B0F
CRITICAL_BACKGROUND = 0xFFFDE7E9
CAUTION_BACKGROUND = 0xFFFFF4CE
SUCCESS_BACKGROUND = 0xFFDFF6DD
ATTENTION_BACKGROUND = 0x80F6F6F6
FOCUS_STROKE = 0xE4000000
DEFAULT_ACCENT: Rgb = (0x00, 0x5F, 0xB8)  # Windows 11's default, where Windows gives none

# The type ramp (px) and spacing (epx).
CAPTION, BODY = 12, 14
GAP = 8  # between controls
LABEL_GAP = 12  # between a control and its label
CARD_GAP = 12  # between cards
EDGE = 16  # from a surface's edge to what's on it
SCROLL_WIDTH = 12  # a scroll bar, with room on both sides of its 4 epx thumb
CONTROL_RADIUS, CARD_RADIUS = 4, 8

# Status bar kinds, as WinUI's InfoBar has them: (background, icon color).
STATUS_KINDS = ("Info", "Success", "Caution", "Critical")

_OVERSAMPLE = 4  # shapes are drawn this much larger, then shrunk, for smooth curves
_CONTROL_BORDER = CONTROL_RADIUS + 2  # the part of a control's picture that isn't stretched
# ttk fills a stretched picture by repeating its middle, so a wide middle keeps that quick.
_MIDDLE = 64


def blend(color: int, under: Rgb) -> Rgb:
    """A token's color as it looks over ``under``."""
    alpha = (color >> 24) / 255
    top = ((color >> 16) & 255, (color >> 8) & 255, color & 255)
    return tuple(round(t * alpha + u * (1 - alpha)) for t, u in zip(top, under))


def faded(color: Rgb, opacity: float, under: Rgb) -> Rgb:
    return tuple(round(c * opacity + u * (1 - opacity)) for c, u in zip(color, under))


def hexcolor(rgb: Rgb) -> str:
    return "#%02x%02x%02x" % rgb


def accent_color() -> Rgb:
    """The accent color for fills in the light theme (WinUI's AccentFillColorDefault): the
    "dark 1" shade of the accent color chosen in Windows' settings."""
    if sys.platform == "win32":
        try:
            import winreg

            path = r"Software\Microsoft\Windows\CurrentVersion\Explorer\Accent"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
                palette, _ = winreg.QueryValueEx(key, "AccentPalette")
            # Eight shades, lightest first, each 4 bytes (red, green, blue, unused); the accent
            # itself is the fourth, "dark 1" the fifth.
            if isinstance(palette, bytes) and len(palette) >= 20:
                return tuple(palette[16:19])
        except OSError:
            pass
    return DEFAULT_ACCENT


# --- Drawing ---

Shape = Callable[[ImageDraw.ImageDraw, float], None]


def _box(x0, y0, x1, y1, radius, fill: Rgb, *, stroke: Rgb | None = None, stroke_width=1.0,
         lower: Rgb | None = None, lower_width=1.0) -> Shape:
    """A rounded rectangle from (x0, y0) to (x1, y1), in epx. ``lower`` colors the lower edge
    differently, as Windows does for the "elevation" of buttons and text boxes."""

    def draw(canvas: ImageDraw.ImageDraw, k: float) -> None:
        a, b, c, d = round(x0 * k), round(y0 * k), round(x1 * k) - 1, round(y1 * k) - 1
        r = round(radius * k)
        if stroke is None:
            canvas.rounded_rectangle((a, b, c, d), r, fill=fill)
            return
        s = round(stroke_width * k)
        under = round(lower_width * k) if lower is not None else s
        canvas.rounded_rectangle((a, b, c, d), r, fill=lower if lower is not None else stroke)
        if lower is not None:
            canvas.rounded_rectangle((a, b, c, d - under), r, fill=stroke)
        canvas.rounded_rectangle((a + s, b + s, c - s, d - under), max(0, r - s), fill=fill)

    return draw


def _ellipse(x0, y0, x1, y1, fill: Rgb, *, stroke: Rgb | None = None, stroke_width=1.0) -> Shape:
    def draw(canvas: ImageDraw.ImageDraw, k: float) -> None:
        a, b, c, d = round(x0 * k), round(y0 * k), round(x1 * k) - 1, round(y1 * k) - 1
        if stroke is not None:
            canvas.ellipse((a, b, c, d), fill=stroke)
            s = round(stroke_width * k)
            a, b, c, d = a + s, b + s, c - s, d - s
        canvas.ellipse((a, b, c, d), fill=fill)

    return draw


def _line(points, color: Rgb, width: float) -> Shape:
    def draw(canvas: ImageDraw.ImageDraw, k: float) -> None:
        canvas.line([(round(x * k), round(y * k)) for x, y in points], fill=color, width=round(width * k),
                    joint="curve")
        for x, y in (points[0], points[-1]):  # round ends
            r = width * k / 2
            canvas.ellipse((x * k - r, y * k - r, x * k + r, y * k + r), fill=color)

    return draw


class Theme:
    """The window's styles, fonts and colors. Make it with ``apply``, once per window."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.scale = root.winfo_fpixels("1i") / 96
        self._images: list[tk.PhotoImage] = []  # kept, or Tk would drop the pictures

        self._base = blend(BASE, (0, 0, 0))
        self._card = blend(CARD_FILL, self._base)
        self._field = blend(CONTROL_FILL, self._card)
        self._accent = accent_color()
        self.base, self.card, self.field = map(hexcolor, (self._base, self._card, self._field))
        self.accent = hexcolor(self._accent)
        self.text = hexcolor(blend(TEXT_PRIMARY, self._card))
        self.secondary_text = hexcolor(blend(TEXT_SECONDARY, self._card))
        self.disabled_text = hexcolor(blend(TEXT_DISABLED, self._card))
        self.critical = hexcolor(blend(CRITICAL, self._card))
        self.caution = hexcolor(blend(CAUTION, self._card))

        self._make_fonts()
        self.style = ttk.Style(root)
        self.style.theme_create("stego", parent="clam")
        self.style.theme_use("stego")
        self._style_base()
        self._style_buttons()
        self._style_fields()
        self._style_choices()
        self._style_tabs()
        self._style_bars()
        self._style_status()

    def px(self, size: float) -> int:
        """``size`` epx in the screen's pixels."""
        return round(size * self.scale)

    # --- Pieces ---

    def _make_fonts(self) -> None:
        families = set(tkfont.families(self.root))

        def first(*names: str) -> str | None:
            return next((name for name in names if name in families), None)

        default = tkfont.nametofont("TkDefaultFont", root=self.root).actual("family")
        text = first("Segoe UI Variable Text", "Segoe UI") or default
        small = first("Segoe UI Variable Small", "Segoe UI") or text
        self.body = tkfont.Font(root=self.root, name="StegoBody", family=text, size=-self.px(BODY))
        self.caption = tkfont.Font(root=self.root, name="StegoCaption", family=small, size=-self.px(CAPTION))
        for name in ("TkDefaultFont", "TkTextFont"):  # for anything not styled here
            tkfont.nametofont(name, root=self.root).configure(family=text, size=-self.px(BODY))

    def _picture(self, width: float, height: float, surface: Rgb, *shapes: Shape) -> tk.PhotoImage:
        """A picture ``width`` × ``height`` epx: ``shapes`` drawn on ``surface``."""
        w, h = max(1, self.px(width)), max(1, self.px(height))
        canvas = Image.new("RGB", (w * _OVERSAMPLE, h * _OVERSAMPLE), surface)
        draw = ImageDraw.Draw(canvas)
        for shape in shapes:
            shape(draw, w * _OVERSAMPLE / width)
        buffer = io.BytesIO()
        canvas.resize((w, h), Image.Resampling.BOX).save(buffer, format="PNG")
        picture = tk.PhotoImage(master=self.root, data=base64.b64encode(buffer.getvalue()))
        self._images.append(picture)
        return picture

    def _element(self, name: str, rest: tk.PhotoImage, states: list[tuple[str, tk.PhotoImage]], *,
                 border, padding=0, sticky="nsew", width: float | None = 0, height: float | None = 0) -> None:
        """An element drawn with pictures: the first of ``states`` that applies, else ``rest``. It
        is at least ``width`` × ``height`` epx (by default only as big as what it holds; None for
        the picture's own size)."""
        border = tuple(self.px(b) for b in border) if isinstance(border, tuple) else self.px(border)
        padding = tuple(self.px(p) for p in padding) if isinstance(padding, tuple) else self.px(padding)
        size = {key: -1 if value is None else self.px(value) for key, value in (("width", width), ("height", height))}
        self.style.element_create(name, "image", rest, *states, border=border, padding=padding, sticky=sticky,
                                  **size)

    def _control(self, fill: Rgb, surface: Rgb, *, stroke: int | Rgb = CONTROL_STROKE,
                 lower: int | Rgb | None = None, lower_width=1.0, focus=False) -> tk.PhotoImage:
        """A stretchable control background: corners of 4 epx, a 1 epx stroke (2 epx in the focus
        color when it has the keyboard)."""
        size = 2 * _CONTROL_BORDER + _MIDDLE  # the corners, and a middle to stretch
        color = lambda c: c if isinstance(c, tuple) else blend(c, surface)  # noqa: E731
        if focus:
            shape = _box(0, 0, size, size, CONTROL_RADIUS, fill, stroke=color(FOCUS_STROKE), stroke_width=2)
        else:
            shape = _box(0, 0, size, size, CONTROL_RADIUS, fill, stroke=color(stroke),
                         lower=None if lower is None else color(lower), lower_width=lower_width)
        return self._picture(size, size, surface, shape)

    # --- Styles ---

    def _style_base(self) -> None:
        style = self.style
        style.configure(".", background=self.base, foreground=hexcolor(blend(TEXT_PRIMARY, self._base)),
                        font=self.body, selectbackground=self.accent, selectforeground="#ffffff",
                        insertcolor=self.text, borderwidth=0, focuscolor=self.base)
        style.configure("TFrame", background=self.base)
        style.configure("OnCard.TFrame", background=self.card)
        style.configure("TLabel", background=self.base)
        style.configure("Card.TLabel", background=self.card, foreground=self.text)
        style.configure("Description.TLabel", background=self.card, foreground=self.secondary_text)
        style.configure("Note.TLabel", background=self.card, foreground=self.secondary_text, font=self.caption)

        size = 2 * (CARD_RADIUS + 1) + _MIDDLE
        card = self._picture(size, size, self._base, _box(0, 0, size, size, CARD_RADIUS, self._card,
                                                          stroke=blend(CARD_STROKE, self._base)))
        self._element("Card.border", card, [], border=CARD_RADIUS + 1)
        style.layout("Card.TFrame", [("Card.border", {"sticky": "nsew"})])
        style.configure("Card.TFrame", background=self.card)

    def _style_buttons(self) -> None:
        style, card, base, accent = self.style, self._card, self._base, self._accent
        border, padding = _CONTROL_BORDER, (self.px(11), self.px(5), self.px(11), self.px(6))

        fill = {state: blend(token, card) for state, token in
                [("rest", CONTROL_FILL), ("hover", CONTROL_FILL_SECONDARY), ("pressed", CONTROL_FILL_TERTIARY)]}
        self._element("Standard.Button.border", self._control(fill["rest"], card, lower=CONTROL_STROKE_SECONDARY), [
            ("disabled", self._control(fill["pressed"], card)),
            ("pressed", self._control(fill["pressed"], card)),
            ("focus active", self._control(fill["hover"], card, focus=True)),
            ("focus", self._control(fill["rest"], card, focus=True)),
            ("active", self._control(fill["hover"], card, lower=CONTROL_STROKE_SECONDARY)),
        ], border=border, padding=1)

        # The accent button: one per page, for what the page is for. Its states fade the accent.
        hover, pressed = faded(accent, 0.9, base), faded(accent, 0.8, base)
        lower = blend(CONTROL_STROKE_SECONDARY, accent)
        self._element("Accent.Button.border", self._control(accent, base, stroke=accent, lower=lower), [
            ("disabled", self._control(blend(ACCENT_DISABLED, base), base, stroke=blend(ACCENT_DISABLED, base))),
            ("pressed", self._control(pressed, base, stroke=pressed)),
            ("focus active", self._control(hover, base, focus=True)),
            ("focus", self._control(accent, base, focus=True)),
            ("active", self._control(hover, base, stroke=hover, lower=blend(CONTROL_STROKE_SECONDARY, hover))),
        ], border=border, padding=1)

        for name, element in (("TButton", "Standard.Button.border"), ("Accent.TButton", "Accent.Button.border")):
            style.layout(name, [(element, {"sticky": "nsew", "children": [
                ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
        style.configure("TButton", padding=padding, anchor="center", background=self.card, foreground=self.text)
        style.map("TButton", foreground=[("disabled", self.disabled_text), ("pressed", self.secondary_text)],
                  background=[])
        style.configure("Accent.TButton", background=self.base, foreground=hexcolor(blend(TEXT_ON_ACCENT, accent)))
        style.map("Accent.TButton", foreground=[("disabled", "#ffffff"), ("pressed", hexcolor(faded((255,) * 3, 0.8, pressed)))],
                  background=[])

    def _style_fields(self) -> None:
        """Text boxes: one line (ttk entries) and several (a frame around a Tk text box)."""
        style, card = self.style, self._card
        hover = blend(CONTROL_FILL_SECONDARY, card)
        typing = blend(CONTROL_FILL_INPUT_ACTIVE, card)
        rest = self._control(self._field, card, lower=CONTROL_STRONG_STROKE)
        states = [
            ("disabled", self._control(blend(CONTROL_FILL_TERTIARY, card), card)),
            ("focus", self._control(typing, card, lower=self._accent, lower_width=2)),
            ("hover", self._control(hover, card, lower=CONTROL_STRONG_STROKE)),
        ]
        for name in ("Entry.field", "TextBox.field"):
            self._element(name, rest, states, border=_CONTROL_BORDER, padding=1)
        style.layout("TEntry", [("Entry.field", {"sticky": "nsew", "children": [
            ("Entry.padding", {"sticky": "nsew", "children": [("Entry.textarea", {"sticky": "nsew"})]})]})])
        style.configure("TEntry", padding=(self.px(10), self.px(5), self.px(6), self.px(6)), foreground=self.text,
                        fieldbackground=self.field, insertwidth=max(1, self.px(1)))
        style.map("TEntry", foreground=[("disabled", self.disabled_text)], selectbackground=[],
                  selectforeground=[], fieldbackground=[], bordercolor=[], lightcolor=[])
        style.layout("TextBox.TFrame", [("TextBox.field", {"sticky": "nsew"})])
        style.configure("TextBox.TFrame", background=self.field)

        # Thin scroll bars, inside the text box and beside a page: a rounded thumb, no arrows.
        width, length = SCROLL_WIDTH, 8 + _MIDDLE
        for prefix, surface in (("", self._field), ("Page.", self._base)):
            trough = self._picture(width, 2 + _MIDDLE, surface)
            self._element(f"{prefix}Scroll.trough", trough, [], border=1, sticky="ns", width=width)
            bar = lambda c, s=surface: self._picture(width, length, s, _box(4, 1, 8, length - 1, 2, c))  # noqa: E731
            self._element(f"{prefix}Scroll.thumb", bar(blend(CONTROL_STRONG_FILL, surface)),
                          [("pressed", bar(blend(TEXT_PRIMARY, surface))),
                           ("active", bar(blend(TEXT_SECONDARY, surface)))],
                          border=(0, 4, 0, 4), sticky="nsew", width=width)
            thumb = (f"{prefix}Scroll.thumb", {"expand": "1", "sticky": "nsew"})
            style.layout(f"{prefix}Vertical.TScrollbar",
                         [(f"{prefix}Scroll.trough", {"sticky": "ns", "children": [thumb]})])

    def _style_choices(self) -> None:
        """Check boxes and option (radio) buttons: a 20 epx box or circle, 8 epx before the text."""
        style, card, accent = self.style, self._card, self._accent
        strong, white = blend(CONTROL_STRONG_STROKE, card), blend(TEXT_ON_ACCENT, accent)
        empty, empty_hover = blend(SUBTLE_FILL_TERTIARY, card), blend(SUBTLE_FILL_SECONDARY, card)
        empty_pressed, disabled = blend(CONTROL_STROKE, card), blend(TEXT_DISABLED, card)
        size, width = 20, 20 + GAP
        tick = [(5.5, 10.5), (8.5, 13.5), (14.5, 7)]
        focus = blend(FOCUS_STROKE, card)

        def box(fill, stroke, *, ticked):
            shapes = [_box(0, 0, size, size, CONTROL_RADIUS, fill, stroke=stroke, stroke_width=2 if stroke == focus else 1)]
            if ticked:
                shapes.append(_line(tick, white, 1.6))
            return self._picture(width, size, card, *shapes)

        def circle(fill, stroke, *, chosen, dot=8):
            shapes = [_ellipse(0, 0, size, size, fill, stroke=stroke, stroke_width=2 if stroke == focus else 1)]
            if chosen:
                shapes.append(_ellipse((size - dot) / 2, (size - dot) / 2, (size + dot) / 2, (size + dot) / 2, white))
            return self._picture(width, size, card, *shapes)

        for kind, draw, mark in (("Checkbutton", box, "ticked"), ("Radiobutton", circle, "chosen")):
            on = {mark: True}
            off = {mark: False}
            self._element(f"{kind}.indicator", draw(empty, strong, **off), [
                ("disabled selected", draw(blend(ACCENT_DISABLED, card), blend(ACCENT_DISABLED, card), **on)),
                ("disabled", draw(empty, disabled, **off)),
                ("focus selected", draw(accent, focus, **on)),
                ("focus", draw(empty, focus, **off)),
                ("pressed selected", draw(faded(accent, 0.8, card), faded(accent, 0.8, card), **on)),
                ("active selected", draw(faded(accent, 0.9, card), faded(accent, 0.9, card), **on)),
                ("selected", draw(accent, accent, **on)),
                ("pressed", draw(empty_pressed, strong, **off)),
                ("active", draw(empty_hover, strong, **off)),
            ], border=0, sticky="w", width=None, height=None)
            name = f"T{kind}"
            style.layout(name, [(f"{kind}.padding", {"sticky": "nsew", "children": [
                (f"{kind}.indicator", {"side": "left", "sticky": ""}),
                (f"{kind}.label", {"side": "left", "sticky": "nsew"})]})])
            style.configure(name, background=self.card, foreground=self.text, padding=(0, self.px(2)))
            style.map(name, foreground=[("disabled", self.disabled_text)], background=[], indicatorcolor=[])

    def _style_tabs(self) -> None:
        """The page tabs, as Windows 11's selector bar: plain text, the chosen one marked by an
        accent line under it."""
        style, base, accent = self.style, self._base, self._accent
        width, height = 24 + _MIDDLE, 10 + _MIDDLE // 2
        hover = blend(SUBTLE_FILL_SECONDARY, base)
        line = _box(8, height - 3, width - 8, height, 1.5, accent)

        def tab(fill=None, *, chosen=False, focus=False):
            shapes = []
            if fill is not None or focus:
                stroke = blend(FOCUS_STROKE, base) if focus else None
                shapes.append(_box(0, 0, width, height, CONTROL_RADIUS, fill or base, stroke=stroke, stroke_width=2))
            if chosen:
                shapes.append(line)
            return self._picture(width, height, base, *shapes)

        self._element("Tab.background", tab(), [
            ("focus selected", tab(chosen=True, focus=True)),
            ("active selected", tab(hover, chosen=True)),
            ("selected", tab(chosen=True)),
            ("active", tab(hover)),
        ], border=(12, 4, 12, 6))
        self._element("Tabs.client", self._picture(2 + _MIDDLE, 2 + _MIDDLE, base), [], border=1)
        style.layout("TNotebook", [("Tabs.client", {"sticky": "nsew"})])
        style.configure("TNotebook", background=self.base, tabmargins=(0, 0, 0, self.px(4)))
        style.layout("TNotebook.Tab", [("Tab.background", {"sticky": "nsew", "children": [
            ("Notebook.padding", {"side": "top", "sticky": "nsew", "children": [
                ("Notebook.label", {"side": "top", "sticky": ""})]})]})])
        style.configure("TNotebook.Tab", padding=(self.px(12), self.px(6), self.px(12), self.px(10)),
                        background=self.base, foreground=hexcolor(blend(TEXT_SECONDARY, base)))
        style.map("TNotebook.Tab", foreground=[("selected", hexcolor(blend(TEXT_PRIMARY, base))),
                                               ("active", hexcolor(blend(TEXT_PRIMARY, base)))],
                  padding=[], expand=[], background=[], lightcolor=[], bordercolor=[])

    def _style_bars(self) -> None:
        """The progress bar: a 1 epx track, filled by a rounded 3 epx accent bar."""
        style, base = self.style, self._base
        length = 4 + _MIDDLE
        track = self._picture(length, 3, base, _box(0, 1, length, 2, 0, blend(CONTROL_STRONG_STROKE, base)))
        self._element("Progress.trough", track, [], border=(2, 1, 2, 1), height=3)
        self._element("Progress.pbar", self._picture(length, 3, base, _box(0, 0, length, 3, 1.5, self._accent)), [],
                      border=(2, 1, 2, 1), height=3)
        style.layout("Horizontal.TProgressbar", [("Progress.trough", {"sticky": "nsew", "children": [
            ("Progress.pbar", {"side": "left", "sticky": "ns"})]})])

    def _style_status(self) -> None:
        """The status bar under each page, as Windows' InfoBar: a tinted box with an icon."""
        style, base = self.style, self._base
        colors = {
            "Info": (blend(ATTENTION_BACKGROUND, base), self._accent),
            "Success": (blend(SUCCESS_BACKGROUND, base), blend(SUCCESS, base)),
            "Caution": (blend(CAUTION_BACKGROUND, base), blend(CAUTION, base)),
            "Critical": (blend(CRITICAL_BACKGROUND, base), blend(CRITICAL, base)),
        }
        glyphs = {
            "Info": lambda c: [_ellipse(7.1, 3.6, 8.9, 5.4, c), _line([(8, 7.5), (8, 11.5)], c, 1.6)],
            "Success": lambda c: [_line([(4.8, 8.2), (7, 10.4), (11.2, 5.8)], c, 1.5)],
            "Caution": lambda c: [_line([(8, 4.3), (8, 8.7)], c, 1.6), _ellipse(7.1, 10.6, 8.9, 12.4, c)],
            "Critical": lambda c: [_line([(5.6, 5.6), (10.4, 10.4)], c, 1.5), _line([(10.4, 5.6), (5.6, 10.4)], c, 1.5)],
        }
        self.icons: dict[str, tk.PhotoImage] = {}
        size = 2 * (CONTROL_RADIUS + 1) + _MIDDLE
        for kind in STATUS_KINDS:
            background, icon = colors[kind]
            box = self._picture(size, size, base, _box(0, 0, size, size, CONTROL_RADIUS, background,
                                                       stroke=blend(CARD_STROKE, base)))
            self._element(f"{kind}.InfoBar.border", box, [], border=CONTROL_RADIUS + 1)
            style.layout(f"{kind}.InfoBar.TFrame", [(f"{kind}.InfoBar.border", {"sticky": "nsew"})])
            style.configure(f"{kind}.InfoBar.TFrame", background=hexcolor(background))
            style.configure(f"{kind}.InfoBar.TLabel", background=hexcolor(background),
                            foreground=hexcolor(blend(TEXT_PRIMARY, background)))
            white = blend(TEXT_ON_ACCENT, icon)
            self.icons[kind] = self._picture(16, 16, background, _ellipse(0, 0, 16, 16, icon), *glyphs[kind](white))


def apply(root: tk.Tk) -> Theme:
    """Gives ``root`` the window's look (once; later calls return the same theme)."""
    theme = getattr(root, "_stego_theme", None)
    if theme is None:
        theme = Theme(root)
        root._stego_theme = theme
    return theme

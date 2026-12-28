"""A small window for hiding and reading messages, for use without a terminal.

Start it with ``stego-gui`` (installed with the package) or ``python -m stego.gui``. It does what
the ``stego`` command does, with the same checks, settings and files. Four pages: hide a message
(with a passphrase or for someone's public key), read one, make or show keys, and check an image
with well-known tests for hidden data.

Nothing is written anywhere except the files you choose: no settings, no list of recent files, no
log. Passphrases are cleared from the window after each use. Slow work runs in the background, so
the window stays responsive; it can't be closed until that has finished, so no file is left half
done.
"""

from __future__ import annotations

import base64
import sys
import threading
import tkinter as tk
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from tkinter import filedialog, ttk

from stego import core, detect, keys, notes, shrinking, theme
from stego.carriers import open_carrier
from stego.crypto import DEFAULT_KDF, KEY_OVERHEAD, OVERHEAD, KdfParams, packed_size
from stego.progress import part
from stego.errors import StegoError

_WIDTH = 640  # epx, the smallest width of the window
_WRAP = 380  # epx at which notes and status messages wrap, until they know how much room they have
_ERROR = "#%06x" % (theme.CRITICAL & 0xFFFFFF)
_WARNING = "#%06x" % (theme.CAUTION & 0xFFFFFF)
_IMAGES = [("Images", "*.jpg *.jpeg *.png"), ("All files", "*.*")]
_KEY_FILES = [("Key files", "*.key"), ("All files", "*.*")]
# Keys that only move around or copy, which a read-only text box still lets through.
_READ_ONLY_KEYS = {"Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next", "Tab"}


def _icon(root: tk.Tk) -> tk.PhotoImage | None:
    """The window's icon (in its title bar and the taskbar), drawn by tools/make_icon.py."""
    try:
        picture = (resources.files("stego") / "icon.png").read_bytes()
        icon = tk.PhotoImage(master=root, data=base64.b64encode(picture))
        root.iconphoto(True, icon)
        return icon
    except (OSError, tk.TclError):  # without it, the window still works
        return None


def _work_area(root: tk.Tk) -> tuple[int, int]:
    """The top and bottom of the part of the screen that windows may use (above the taskbar), on
    the screen that holds ``root``."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class MonitorInfo(ctypes.Structure):
                _fields_ = [("size", wintypes.DWORD), ("monitor", wintypes.RECT), ("work", wintypes.RECT),
                            ("flags", wintypes.DWORD)]

            user32 = ctypes.windll.user32
            user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.MonitorFromWindow.restype = wintypes.HMONITOR
            user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MonitorInfo)]
            screen = user32.MonitorFromWindow(int(root.wm_frame(), 16), 2)  # MONITOR_DEFAULTTONEAREST
            info = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
            if screen and user32.GetMonitorInfoW(screen, ctypes.byref(info)):
                return info.work.top, info.work.bottom
        except (AttributeError, OSError, ValueError, tk.TclError):
            pass
    return 0, root.winfo_screenheight()


class App:
    def __init__(self, root: tk.Tk, *, params: KdfParams = DEFAULT_KDF):
        self.root = root
        self.params = params  # tests use cheaper Argon2 settings
        root.title("Cryptographic Image")
        self._icon = _icon(root)  # kept, or Tk would drop the picture
        self.theme = theme.apply(root)
        px = self.theme.px
        root.configure(background=self.theme.base)
        top, bottom = _work_area(root)
        root.minsize(px(_WIDTH), min(px(600), bottom - top - px(100)))  # leaving room for the title bar
        self.notebook = ttk.Notebook(root)
        # The pages' scroll bars sit in the window's margin at the right, which keeps its width.
        right = px(theme.EDGE) - px(theme.SCROLL_WIDTH)
        self.notebook.pack(fill="both", expand=True, padx=(px(theme.EDGE), right), pady=(px(theme.GAP), px(theme.EDGE)))
        self.hide_page = HidePage(self.notebook, self)
        self.read_page = ReadPage(self.notebook, self)
        self.keys_page = KeysPage(self.notebook, self)
        self.check_page = CheckPage(self.notebook, self)
        self.notebook.add(self.hide_page.frame, text="Hide a message")
        self.notebook.add(self.read_page.frame, text="Read a message")
        self.notebook.add(self.keys_page.frame, text="Keys")
        self.notebook.add(self.check_page.frame, text="Check an image")
        self._line_up_labels()
        root.protocol("WM_DELETE_WINDOW", self.close)

        # Fitting the window to the pages. Every widget has the window in its bind tags, so these
        # see each widget's events.
        self._pending_fit: str | None = None
        self._overhead: int | None = None  # measured below; until then, pages fit without a limit
        root.bind("<Configure>", self._layout_changed)
        root.bind("<MouseWheel>", self._wheel)
        root.bind("<Button-4>", self._wheel)  # the wheel, on X11
        root.bind("<Button-5>", self._wheel)
        root.bind("<<TraverseIn>>", self._traversed)  # moved to with the keyboard
        root.bind("<ButtonPress>", self._interacted)
        root.bind("<KeyPress>", self._interacted)
        root.update_idletasks()
        # The window's height besides a page: its margins and the tabs.
        self._overhead = root.winfo_reqheight() - max(page.frame.winfo_reqheight() for page in self.pages)
        self._fit()

    def _line_up_labels(self) -> None:
        """Gives the column of field labels the same width on every card and page, so the fields
        line up."""
        width = max(label.winfo_reqwidth() for page in self.pages for label in page.field_labels)
        for page in self.pages:
            for card in page.cards:
                card.columnconfigure(0, minsize=width)

    @property
    def pages(self) -> list[_Page]:
        return [self.hide_page, self.read_page, self.keys_page, self.check_page]

    @property
    def busy(self) -> bool:
        return any(page.busy for page in self.pages)

    def close(self) -> None:
        if self.busy:
            for page in self.pages:
                if page.busy:
                    page.set_status("Please wait until this has finished; then the window can close.")
            return
        self.root.destroy()

    # --- Fitting the window to the pages ---

    def _layout_changed(self, _event=None) -> None:
        if self._pending_fit is None:
            self._pending_fit = self.root.after_idle(self._fit)

    def _fit(self) -> None:
        self._pending_fit = None
        if not self.notebook.winfo_exists():  # the window was taken apart (in tests)
            return
        room = self._room()
        for page in self.pages:
            page.refit(room)

    def _room(self) -> int | None:
        """How tall a page can be before the window reaches the bottom of the screen (above the
        taskbar), from where the window is now; None while it isn't on the screen or is still
        being set up (on Macs it can show before that is done)."""
        root = self.root
        if self._overhead is None or not root.winfo_viewable():
            return None
        _, bottom = _work_area(root)
        border = max(0, root.winfo_rootx() - root.winfo_x())  # the window's frame: as at the sides, so below
        return bottom - border - root.winfo_rooty() - self._overhead

    def _page_under(self, widget) -> _Page | None:
        """The page ``widget`` is on; for the tabs and margins, the page on show."""
        name = str(widget)
        for page in self.pages:
            if name == str(page.frame) or name.startswith(f"{page.frame}."):
                return page
        if name in (str(self.root), str(self.notebook)):
            chosen = self.notebook.select()
            return next((page for page in self.pages if str(page.frame) == chosen), None)
        return None

    def _wheel(self, event: tk.Event) -> None:
        widget = event.widget
        if isinstance(widget, ttk.Scrollbar) or (isinstance(widget, tk.Text) and widget.yview() != (0.0, 1.0)):
            return  # they scroll themselves
        page = self._page_under(widget)
        if page is None:
            return
        page.see_status = False
        if event.num in (4, 5):
            notches = -1 if event.num == 4 else 1
        else:
            notches = -event.delta / (1 if sys.platform == "darwin" else 120)
        page.scroll_by(notches * self.theme.px(48))  # as far as Windows' own lists go per notch

    def _traversed(self, event: tk.Event) -> None:
        page = self._page_under(event.widget)
        if page is not None:
            page.see_status = False
            page.see(event.widget)

    def _interacted(self, event: tk.Event) -> None:
        if event.num not in (4, 5):  # not the wheel, on X11
            for page in self.pages:
                page.see_status = False


class _Note(ttk.Label):
    """A note under a field. It takes no room while it has nothing to say, or while the group of
    widgets it belongs to is hidden."""

    shown = True  # False while its group is hidden

    def configure(self, cnf=None, **options):
        result = super().configure(cnf, **options)
        self.refit()
        return result

    config = configure

    def refit(self) -> None:
        if self.shown and str(self.cget("text")):
            self.grid()
        else:
            self.grid_remove()


class _Page:
    def __init__(self, notebook: ttk.Notebook, app: App):
        self.app = app
        self.theme = app.theme
        # The page's tab holds its content on a canvas, which scrolls when the content is taller
        # than the window has room for. The scroll bar's column is kept either way, so the
        # content's width (and so its height) doesn't change when the bar comes and goes.
        self.frame = ttk.Frame(notebook)
        self.frame.columnconfigure(0, weight=1)
        self.frame.columnconfigure(1, minsize=self.px(theme.SCROLL_WIDTH))
        self.frame.rowconfigure(0, weight=1)
        # As wide as the window's smallest width leaves room for; ``refit`` only makes it wider.
        width = self.px(_WIDTH) - 2 * self.px(theme.EDGE)
        self.canvas = tk.Canvas(self.frame, width=width, height=1, background=self.theme.base, borderwidth=0,
                                highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scroll = ttk.Scrollbar(self.frame, orient="vertical", style="Page.Vertical.TScrollbar",
                                    command=self.canvas.yview)
        self.scroll.grid(row=0, column=1, sticky="ns")
        self.scroll.grid_remove()  # shown only while the content doesn't fit
        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.body = ttk.Frame(self.canvas, padding=(0, self.px(theme.CARD_GAP), 0, 0))
        self.body.columnconfigure(0, weight=1)
        self._window = self.canvas.create_window(0, 0, window=self.body, anchor="nw", width=width)
        self._fitted = (0, 0)  # the content's width and height on the canvas
        self.see_status = False  # True from a new status until the person scrolls, clicks or types
        self.area: ttk.Frame = self.body  # where widgets go: the page itself, or one of its cards
        self.busy = False
        self.cards: list[ttk.Frame] = []
        self.field_labels: list[ttk.Label] = []  # lined up across cards and pages
        self._buttons: list[ttk.Button] = []
        self._rows: dict[str, int] = {}
        self._wrapped: dict[str, list[tuple[ttk.Label, bool]]] = {}
        self._collecting: list[tk.Widget] | None = None

    def px(self, size: float) -> int:
        return self.theme.px(size)

    # --- Building ---

    def _next_row(self) -> int:
        row = self._rows.get(str(self.area), 0)
        self._rows[str(self.area)] = row + 1
        return row

    @contextmanager
    def _card(self, *, grow: bool = False):
        """Puts the widgets placed inside the ``with`` block on a card of their own; with
        ``grow``, the card takes the page's spare height."""
        row = self._next_row()
        card = ttk.Frame(self.body, style="Card.TFrame", padding=self.px(theme.EDGE))
        card.grid(row=row, column=0, sticky="nsew", pady=(0, self.px(theme.CARD_GAP)))
        card.columnconfigure(1, weight=1)
        if grow:
            self.body.rowconfigure(row, weight=1)
        card.bind("<Configure>", lambda event: self._rewrap(card, event.width))
        self.cards.append(card)
        self.area = card
        try:
            yield card
        finally:
            self.area = self.body

    def _place(self, widget: tk.Widget, **grid) -> tk.Widget:
        if "pady" not in grid and self.area is not self.body and grid["row"] > 0:
            grid["pady"] = (self.px(theme.GAP), 0)  # the space between controls
        widget.grid(**grid)
        if self._collecting is not None:
            self._collecting.append(widget)
        return widget

    @contextmanager
    def _group(self):
        """Collects the widgets placed inside the ``with`` block, so they can be shown or hidden."""
        self._collecting = []
        try:
            yield self._collecting
        finally:
            self._collecting = None

    def _wraps(self, label: ttk.Label, *, across: bool = False) -> ttk.Label:
        """Wraps ``label``'s text at the width of its card: all of it with ``across``, else the
        column of fields."""
        self._wrapped.setdefault(str(self.area), []).append((label, across))
        return label

    def _rewrap(self, card: ttk.Frame, width: int) -> None:
        inner = width - 2 * self.px(theme.EDGE)
        fields = inner - card.grid_bbox(0, 0)[2] - self.px(theme.LABEL_GAP)
        for label, across in self._wrapped.get(str(card), []):
            wrap = max(self.px(200), inner if across else fields)
            if str(label.cget("wraplength")) != str(wrap):
                label.configure(wraplength=wrap)

    def _label(self, text: str, row: int, **grid) -> ttk.Label:
        label = ttk.Label(self.area, text=text, style="Card.TLabel")
        self.field_labels.append(label)
        return self._place(label, row=row, column=0, **({"sticky": "w"} | grid))

    def _note(self, **options) -> _Note:
        note = _Note(self.area, style="Note.TLabel", wraplength=self.px(_WRAP), justify="left", **options)
        self._place(note, row=self._next_row(), column=1, columnspan=2, sticky="w",
                    padx=(self.px(theme.LABEL_GAP), 0), pady=(self.px(4), 0))
        self._wraps(note)
        note.refit()
        return note

    def _file_row(self, label: str, variable: tk.StringVar, choose) -> ttk.Entry:
        row = self._next_row()
        self._label(label, row)
        entry = ttk.Entry(self.area, textvariable=variable)
        self._place(entry, row=row, column=1, sticky="ew", padx=(self.px(theme.LABEL_GAP), self.px(theme.GAP)))
        self._place(self._button("Choose…", choose), row=row, column=2)
        return entry

    def _choice_row(
        self, label: str, variable: tk.StringVar, choices: list[tuple[str, str]], command
    ) -> None:
        row = self._next_row()
        self._label(label, row)
        holder = ttk.Frame(self.area, style="OnCard.TFrame")
        self._place(holder, row=row, column=1, columnspan=2, sticky="w", padx=(self.px(theme.LABEL_GAP), 0))
        for text, value in choices:
            button = ttk.Radiobutton(holder, text=text, value=value, variable=variable, command=command)
            button.pack(side="left", padx=(0, self.px(3 * theme.GAP)))

    def _passphrase_rows(self, labels: list[str]) -> list[tk.StringVar]:
        variables, entries = [], []
        self.passphrase_labels = []
        for label in labels:
            row = self._next_row()
            self.passphrase_labels.append(self._label(label, row))
            variable = tk.StringVar()
            entry = ttk.Entry(self.area, textvariable=variable, show="•")
            self._place(entry, row=row, column=1, columnspan=2, sticky="ew", padx=(self.px(theme.LABEL_GAP), 0))
            variables.append(variable)
            entries.append(entry)
        shown = tk.BooleanVar(value=False)

        def toggle() -> None:
            for entry in entries:
                entry.configure(show="" if shown.get() else "•")

        check = ttk.Checkbutton(self.area, text="Show passphrase", variable=shown, command=toggle)
        self._place(check, row=self._next_row(), column=1, sticky="w", padx=(self.px(theme.LABEL_GAP), 0))
        return variables

    def _short_passphrase_note(self, passphrase: tk.StringVar) -> ttk.Label:
        note = self._note(foreground=_WARNING)

        def changed(*_) -> None:
            short = 0 < len(passphrase.get()) < notes.SHORT_PASSPHRASE
            note.configure(text=notes.SHORT_PASSPHRASE_NOTE if short else "")

        passphrase.trace_add("write", changed)
        return note

    def _text_box(self, label: str, **options) -> tk.Text:
        """A multi-line text box, with a scroll bar while the text doesn't fit, taking up any spare
        height of its card."""
        looks, row = self.theme, self._next_row()
        self._label(label, row, sticky="nw", pady=((self.px(theme.GAP) if row else 0) + self.px(7), 0))
        holder = ttk.Frame(self.area, style="TextBox.TFrame", padding=self.px(4))
        self._place(holder, row=row, column=1, columnspan=2, sticky="nsew", padx=(self.px(theme.LABEL_GAP), 0))
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        box = tk.Text(
            holder, width=1, height=6, wrap="word", font=looks.body, relief="flat", borderwidth=0, highlightthickness=0,
            padx=self.px(6), pady=self.px(2), background=looks.field, foreground=looks.text,
            insertbackground=looks.text, selectbackground=looks.accent, selectforeground="#ffffff", **options,
        )
        box.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(holder, orient="vertical", command=box.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        holder.columnconfigure(1, minsize=scroll.winfo_reqwidth())  # so the text keeps its width either way

        def scrolled(first: str, last: str) -> None:
            scroll.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                scroll.grid_remove()
            else:
                scroll.grid()

        box.configure(yscrollcommand=scrolled)
        box.bind("<FocusIn>", lambda _: holder.state(["focus"]), add="+")
        box.bind("<FocusOut>", lambda _: holder.state(["!focus"]), add="+")
        self.area.rowconfigure(row, weight=1)
        return box

    def _button(self, text: str, command, *, accent: bool = False) -> ttk.Button:
        button = ttk.Button(self.area, text=text, command=command, style="Accent.TButton" if accent else "TButton")
        self._buttons.append(button)
        return button

    def _action_row(self, text: str, command, *, accent: bool = False) -> ttk.Button:
        """A button on a row of its own, at the right: on a card, or below the cards for what the
        page is for (``accent``, in the accent color)."""
        button = self._button(text, command, accent=accent)
        if self.area is self.body:
            self._place(button, row=self._next_row(), column=0, sticky="e", pady=(0, self.px(theme.CARD_GAP)))
        else:
            self._place(button, row=self._next_row(), column=1, columnspan=2, sticky="e")
        return button

    def _status_rows(self) -> None:
        """A progress bar, shown while working, and the status bar: a tinted box with an icon, as
        Windows' info bars are, shown while there is something to say."""
        px = self.px
        self.progress = ttk.Progressbar(self.body, mode="indeterminate")
        self.progress.grid(row=self._next_row(), column=0, sticky="ew", pady=(0, px(theme.CARD_GAP)))
        self.progress.grid_remove()  # shown only while working
        self.status_bar = ttk.Frame(self.body, style="Info.InfoBar.TFrame", padding=(px(theme.EDGE), px(12)))
        self.status_bar.grid(row=self._next_row(), column=0, sticky="ew")
        self.status_bar.columnconfigure(1, weight=1)
        self.status_icon = ttk.Label(self.status_bar, style="Info.InfoBar.TLabel", image=self.theme.icons["Info"])
        self.status_icon.grid(row=0, column=0, sticky="nw", padx=(0, px(theme.LABEL_GAP)), pady=(px(2), 0))
        self.status = ttk.Label(self.status_bar, style="Info.InfoBar.TLabel", wraplength=px(_WRAP), justify="left")
        self.status.grid(row=0, column=1, sticky="w")
        self.status_bar.bind("<Configure>", self._rewrap_status)
        self.status_bar.grid_remove()  # shown only with something to say

    def _rewrap_status(self, event: tk.Event) -> None:
        extra = 2 * self.px(theme.EDGE) + self.status_icon.winfo_reqwidth() + self.px(theme.LABEL_GAP)
        wrap = max(self.px(200), event.width - extra)
        if str(self.status.cget("wraplength")) != str(wrap):
            self.status.configure(wraplength=wrap)

    @staticmethod
    def _show_group(widgets: list[tk.Widget], visible: bool) -> None:
        for widget in widgets:
            if isinstance(widget, _Note):
                widget.shown = visible
                widget.refit()
            elif visible:
                widget.grid()
            else:
                widget.grid_remove()

    # --- Fitting the window ---

    def refit(self, room: int | None) -> None:
        """Sizes the page to its content. The page asks for the content's height, so the window
        grows to show it all, but not by itself past ``room`` (where the window would reach the
        bottom of the screen; None for no limit). What doesn't fit scrolls.

        The page's width only ever grows. Text wraps at that width, and how it wraps changes the
        width the content asks for: following that both ways can go back and forth for ever. On
        GitHub's Macs the window hung in that rewrapping, before it opened."""
        width = max(int(self.canvas.cget("width")), self.body.winfo_reqwidth())
        wanted = self.body.winfo_reqheight()
        asked = int(self.canvas.cget("height"))
        if wanted > asked and room is not None:
            wanted_now = max(asked, min(wanted, room))  # never shrunk because of where the window is
        else:
            wanted_now = wanted
        if (int(self.canvas.cget("width")), asked) != (width, wanted_now):
            self.canvas.configure(width=width, height=wanted_now)
        if self.canvas.winfo_ismapped():
            view_width, view_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        else:  # another tab, or a hidden window: as asked
            view_width, view_height = width, wanted_now
        fitted = (view_width, max(view_height, wanted))  # spare height goes to the content, as before
        if fitted != self._fitted:
            self._fitted = fitted
            self.canvas.itemconfigure(self._window, width=fitted[0], height=fitted[1])
            self.canvas.configure(scrollregion=(0, 0, *fitted))
        if fitted[1] > view_height:
            self.scroll.grid()
        else:
            self.scroll.grid_remove()
            self.canvas.yview_moveto(0)
        if self.see_status:
            self.see(self.status_bar)

    @property
    def scrolls(self) -> bool:
        """Whether the content is taller than the page has room for."""
        return self.scroll.winfo_ismapped()

    def scroll_by(self, pixels: float) -> None:
        if self.scrolls:
            self.canvas.yview_moveto((self.canvas.canvasy(0) + pixels) / self._fitted[1])

    def see(self, widget: tk.Widget) -> None:
        """Scrolls the page so that ``widget`` is in view: all of it if it fits, else its top."""
        if not (self.scrolls and widget.winfo_ismapped()):
            return
        top = widget.winfo_rooty() - self.body.winfo_rooty()
        bottom = top + widget.winfo_height()
        first, height = self.canvas.canvasy(0), self.canvas.winfo_height()
        if top < first or bottom - top > height:
            self.canvas.yview_moveto(top / self._fitted[1])
        elif bottom > first + height:
            self.canvas.yview_moveto((bottom - height) / self._fitted[1])

    # --- Running ---

    def set_status(
        self, text: str, *, error: bool = False, success: bool = False, caution: bool = False, see: bool = True
    ) -> None:
        """Shows ``text`` under the page: as a problem (``error``), as done (``success``), as a
        warning (``caution``), or as news. No text hides the status bar. With ``see``, the page
        scrolls to show it, if it has to."""
        kind = "Critical" if error else "Success" if success else "Caution" if caution else "Info"
        self.status_bar.configure(style=f"{kind}.InfoBar.TFrame")
        self.status_icon.configure(style=f"{kind}.InfoBar.TLabel", image=self.theme.icons[kind])
        self.status.configure(text=text, style=f"{kind}.InfoBar.TLabel")
        if text:
            self.status_bar.grid()
            self.see_status = self.see_status or see  # until the window has made room for it
        else:
            self.status_bar.grid_remove()
            self.see_status = False

    def _in_background(self, work, done, message: str, *, measured: bool = False) -> None:
        """Run ``work()`` on another thread, then ``done(result)`` back on the window's thread.

        With ``measured``, ``work(report)`` gets a function to report how far along it is (0 to 1),
        and the progress bar shows it; otherwise the bar just shows that something is happening.
        """
        self.busy = True
        was_disabled = [button.instate(["disabled"]) for button in self._buttons]
        for button in self._buttons:
            button.state(["disabled"])
        self.progress.grid()
        self.progress.start(12)
        self.set_status(message)
        outcome: dict = {}

        def report(share: float) -> None:  # on the work's thread: only leave the number for check()
            outcome["share"] = max(share, outcome.get("share", 0.0))

        def run() -> None:
            try:
                outcome["result"] = work(report) if measured else work()
            except Exception as error:  # reported in the window below
                outcome["error"] = error

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        shown: list[int] = []

        def check() -> None:
            if thread.is_alive():
                if "share" in outcome:
                    self._show_share(outcome["share"], message, shown)
                self.frame.after(50, check)
                return
            self.busy = False
            self.progress.stop()
            self.progress.configure(mode="indeterminate", value=0)
            self.progress.grid_remove()
            for button, disabled in zip(self._buttons, was_disabled):
                button.state(["disabled"] if disabled else ["!disabled"])
            if "error" in outcome:
                error = outcome["error"]
                if isinstance(error, (StegoError, OSError)):
                    self.set_status(notes.describe(error), error=True)
                else:
                    self.set_status(f"Something went wrong: {error!r}", error=True)
            else:
                done(outcome["result"])

        self.frame.after(50, check)

    def _show_share(self, share: float, message: str, shown: list[int]) -> None:
        percent = int(100 * share)
        if not shown:  # the first report: from "busy" to a bar that fills up
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=100)
        if not shown or percent != shown[0]:
            shown[:] = [percent]
            self.progress.configure(value=percent)
            self.set_status(f"{message} {percent}%", see=False)


@dataclass(frozen=True)
class _Cover:
    """What the hide page knows about the chosen image."""

    kind: str
    warnings: list[str]
    limits: dict[tuple[bool, str], int]  # by (for a public key, mode: "normal", "sturdy" or a size)
    problems: dict[str, str | None]  # why each sturdy mode can't be used, by mode
    fit: int | None  # what it was shrunk to fit, if anything
    shrinking: str | None  # how it will be shrunk, if it will be


class HidePage(_Page):
    def __init__(self, notebook: ttk.Notebook, app: App):
        super().__init__(notebook, app)
        self.cover = tk.StringVar()
        self.lock = tk.StringVar(value="passphrase")
        self.recipient = tk.StringVar()
        self.sturdy = tk.BooleanVar(value=False)
        self.survives = tk.StringVar(value="sturdy")  # "sturdy" (re-saving only) or a size
        self.shrink = tk.BooleanVar(value=False)
        self.fit = tk.StringVar(value="1600")
        self._cover: _Cover | None = None
        self._pending_size = None

        with self._card():
            entry = self._file_row("Image:", self.cover, self.choose_cover)
            entry.bind("<Return>", lambda _: self.refresh_cover())
            entry.bind("<FocusOut>", lambda _: self.refresh_cover())
            self.cover_info = self._note()

        with self._card(grow=True):
            self.message = self._text_box("Message:", undo=True)
            self.message.bind("<<Modified>>", self._message_changed)
            self.size = self._note()

        with self._card():
            self._choice_row(
                "Lock it with:",
                self.lock,
                [("a passphrase", "passphrase"), ("someone's public key", "key")],
                self._lock_changed,
            )
            with self._group() as self._passphrase_widgets:
                self.passphrase, self.repeat = self._passphrase_rows(["Passphrase:", "Repeat it:"])
                self.passphrase_note = self._short_passphrase_note(self.passphrase)
            with self._group() as self._key_widgets:
                row = self._next_row()
                self._label("Public key:", row)
                entry = ttk.Entry(self.area, textvariable=self.recipient)
                self._place(entry, row=row, column=1, sticky="ew", padx=(self.px(theme.LABEL_GAP), self.px(theme.GAP)))
                self._place(self._button("From a file…", self.recipient_from_file), row=row, column=2)
                self._note(text="Only the owner of the matching private key can read the message. "
                           "Paste their public key (it starts with pub1) or take it from a file they sent.")
            self.sturdy_check = ttk.Checkbutton(
                self.area,
                text="Sturdy mode: survive re-saving",
                variable=self.sturdy,
                command=self._sturdy_changed,
            )
            row = self._next_row()
            self._place(self.sturdy_check, row=row, column=1, columnspan=2, sticky="w",
                        padx=(self.px(theme.LABEL_GAP), 0), pady=(self.px(theme.EDGE), 0))
            with self._group() as self._sturdy_widgets:
                self._note(text=notes.STURDY)
                # Reads "re-saving / shrinking to 1,280 / 960 / 640 pixels".
                sizes = list(reversed(shrinking.SIZES))
                labels = [f"shrinking to {sizes[0]:,}", *(f"{size:,}" for size in sizes[1:])]
                labels[-1] += " pixels"
                choices = [("re-saving", "sturdy"), *zip(labels, map(str, sizes))]
                self._choice_row("It survives:", self.survives, choices, self._survives_changed)
            # Shrinking first is for a message that survives re-saving only: one that survives
            # shrinking is left to the app to shrink.
            with self._group() as self._shrink_widgets:
                holder = ttk.Frame(self.area, style="OnCard.TFrame")
                self._place(holder, row=self._next_row(), column=1, columnspan=2, sticky="w",
                            padx=(self.px(theme.LABEL_GAP), 0))
                self.shrink_check = ttk.Checkbutton(
                    holder, text="Shrink it first, to at most", variable=self.shrink, command=self.refresh_cover
                )
                self.shrink_check.pack(side="left")
                self.fit_entry = ttk.Entry(holder, textvariable=self.fit, width=6)
                self.fit_entry.pack(side="left", padx=(0, self.px(theme.GAP)))
                self.fit_entry.bind("<Return>", lambda _: self.refresh_cover())
                self.fit_entry.bind("<FocusOut>", lambda _: self.refresh_cover())
                ttk.Label(holder, text="pixels on the longer side", style="Card.TLabel").pack(side="left")
                self._note(text=notes.SHRINKING)
        self.hide_button = self._action_row("Hide and save as…", self.hide_message, accent=True)
        self._status_rows()
        self._lock_changed()

    @property
    def for_key(self) -> bool:
        return self.lock.get() == "key"

    def choose_cover(self) -> None:
        path = filedialog.askopenfilename(parent=self.frame, title="Choose an image", filetypes=_IMAGES)
        if path:
            self.cover.set(path)
            self.refresh_cover()

    def recipient_from_file(self) -> None:
        path = filedialog.askopenfilename(parent=self.frame, title="Choose a file with a public key")
        if not path:
            return
        try:
            self.recipient.set(keys.format_public(keys.read_public(path)))
        except (StegoError, OSError) as error:
            self.set_status(notes.describe(error), error=True)

    def refresh_cover(self) -> None:
        self._cover = None
        path = self.cover.get().strip()
        if path:
            try:
                fit = self._fit()
                carrier = open_carrier(path, fit=fit)
            except (StegoError, OSError) as error:
                self.cover_info.configure(text=notes.describe(error), foreground=_ERROR)
                self._update_size()
                return
            sizes = {str(size): size for size in shrinking.SIZES}
            limits = {}
            for for_key in (False, True):
                limits[for_key, "normal"] = core.safe_capacity(carrier, for_key=for_key)
                limits[for_key, "sturdy"] = core.safe_capacity(carrier, for_key=for_key, sturdy=True)
                for mode, size in sizes.items():
                    limits[for_key, mode] = core.safe_capacity(carrier, for_key=for_key, survives=size)
            problems = {"sturdy": core.sturdy_problem(carrier)}
            problems |= {mode: core.sturdy_problem(carrier, size) for mode, size in sizes.items()}
            self._cover = _Cover(
                carrier.kind,
                list(carrier.warnings),
                limits,
                problems,
                fit,
                notes.shrink_summary(carrier, ahead=True),
            )
        self._describe_cover()
        self._update_size()

    def _fit(self) -> int | None:
        """The size to shrink the image to, if it is to be shrunk. Raises StegoError if the size
        isn't a usable number."""
        if not (self._mode == "sturdy" and self.shrink.get()):
            return None
        return notes.parse_fit(self.fit.get())

    def _sturdy_changed(self) -> None:
        if self.shrink.get():  # shrinking is only done in sturdy mode
            self.refresh_cover()
        self._lock_changed()

    def _survives_changed(self) -> None:
        if self.shrink.get():  # shrinking first is only done for a message that survives re-saving
            self.refresh_cover()
        self._lock_changed()

    def _lock_changed(self) -> None:
        self._show_group(self._passphrase_widgets, not self.for_key)
        self._show_group(self._key_widgets, self.for_key)
        self._show_group(self._sturdy_widgets, self.sturdy.get())
        self._show_group(self._shrink_widgets, self._mode == "sturdy")
        self._describe_cover()
        self._update_size()

    @property
    def _mode(self) -> str:
        """"normal", "sturdy" (survives re-saving) or the size it survives shrinking to."""
        return self.survives.get() if self.sturdy.get() else "normal"

    @property
    def _survives(self) -> int | None:
        """The size the message is to survive shrinking to, if any."""
        return None if self._mode in ("normal", "sturdy") else int(self._mode)

    @property
    def _limit(self) -> int | None:
        if self._cover is None:
            return None
        return self._cover.limits[self.for_key, self._mode]

    def _describe_cover(self) -> None:
        if self._cover is None:
            if not self.cover.get().strip():
                self.cover_info.configure(text="")
            return
        cover, color = self._cover, ""
        if not self.sturdy.get():
            lines = [f"{cover.kind} image. It can safely hide up to {self._limit:,} bytes."]
        elif problem := cover.problems[self._mode]:
            what = "Sturdy mode" if self._survives is None else f"Surviving shrinking to {self._survives:,} pixels"
            lines, color = [f"{cover.kind} image. {what} can't be used: {problem}"], _ERROR
        else:
            lines = [f"{cover.kind} image. In sturdy mode it can hide up to {self._limit:,} bytes."]
            if self._survives is not None:
                lines[0] = (f"{cover.kind} image. Surviving shrinking to {self._survives:,} pixels, it can "
                            f"hide up to {self._limit:,} bytes. {notes.SHRINKING_LIMIT_NOTE}")
            if cover.shrinking:
                lines[0] += f" {cover.shrinking}"
            elif cover.fit is not None:
                lines[0] += f" It is no larger than {cover.fit:,} pixels already, so it keeps its size."
        lines += [f"Note: {warning}" for warning in cover.warnings]
        self.cover_info.configure(text="\n".join(lines), foreground=color)

    def _message_changed(self, _event=None) -> None:
        self.message.edit_modified(False)  # so the next change raises the event again
        if self._pending_size is not None:
            self.frame.after_cancel(self._pending_size)
        self._pending_size = self.frame.after(150, self._update_size)

    def _update_size(self) -> None:
        self._pending_size = None
        message = self._message_bytes()
        if not message:
            self.size.configure(text="")
            return
        # After compression, as the limit counts it.
        needed = packed_size(message, for_key=self.for_key) - (KEY_OVERHEAD if self.for_key else OVERHEAD)
        limit = self._limit
        if limit is None:
            self.size.configure(text=f"{needed:,} bytes after compression", foreground="")
        elif needed > limit:
            self.size.configure(text=f"{needed:,} of {limit:,} bytes: too long", foreground=_ERROR)
        else:
            self.size.configure(text=f"{needed:,} of {limit:,} bytes", foreground="")

    def _message_bytes(self) -> bytes:
        return self.message.get("1.0", "end-1c").encode("utf-8")

    def hide_message(self) -> None:
        message = self._message_bytes()
        passphrase, recipient, sturdy = self.passphrase.get(), None, self.sturdy.get()
        survives = self._survives
        try:
            cover = Path(self.cover.get().strip())
            if not cover.name:
                raise StegoError("Choose the image to hide the message in.")
            carrier = open_carrier(cover, fit=self._fit())
            if not message:
                raise StegoError("The message is empty.")
            if self.for_key:
                if not self.recipient.get().strip():
                    raise StegoError("Paste the public key of the person the message is for.")
                recipient = keys.parse_public(self.recipient.get())
            core.check_fits(carrier, message, for_key=self.for_key, sturdy=sturdy, survives=survives)
            if not self.for_key:
                notes.check_passphrase(passphrase, self.repeat.get())
        except (StegoError, OSError) as error:
            self.set_status(notes.describe(error), error=True)
            return

        suffix = cover.suffix if cover.suffix.lower() in carrier.extensions else carrier.extensions[0]
        chosen = filedialog.asksaveasfilename(
            parent=self.frame,
            title="Save the image with the hidden message",
            initialdir=str(cover.parent),
            initialfile=f"{cover.stem} (2){suffix}",
            defaultextension=suffix,
            filetypes=[(f"{carrier.kind} image", " ".join(f"*{e}" for e in carrier.extensions))],
        )
        if not chosen:
            return
        output = Path(chosen)
        try:
            notes.check_result_type(carrier, output)
        except StegoError as error:
            self.set_status(str(error), error=True)
            return

        def hide(report):
            options = {"sturdy": sturdy, "survives": survives, "progress": report}
            if recipient is not None:
                return core.hide_for(carrier, message, recipient, **options)
            return core.hide(carrier, message, passphrase, params=self.app.params, **options)

        def work(report):
            # The detection tests run on the original and the result before it is saved.
            result, changes = detect.checked(carrier, hide, report)
            carrier.save(output)
            return result, changes

        def done(outcome) -> None:
            result, changes = outcome
            self.passphrase.set("")
            self.repeat.set("")
            summary = notes.hiding_summary(len(message), output, result, carrier)
            if shrunk := notes.shrink_summary(carrier):
                summary = f"{shrunk} {summary}"
            if recipient is not None:
                summary += " Only the owner of the private key for that public key can read it."
            after = notes.after_hiding(result)
            notable = any(change.notable for change in changes)
            self.set_status(f"{summary} {notes.result_check(changes)}\n\n{after}", success=not notable, caution=notable)

        self._in_background(work, done, "Hiding the message…", measured=True)


class ReadPage(_Page):
    def __init__(self, notebook: ttk.Notebook, app: App):
        super().__init__(notebook, app)
        self.image = tk.StringVar()
        self.unlock = tk.StringVar(value="passphrase")
        self.key_file = tk.StringVar()
        self.found: bytes | None = None

        with self._card():
            self._file_row("Image:", self.image, self.choose_image)
            self._choice_row(
                "Unlock with:",
                self.unlock,
                [("a passphrase", "passphrase"), ("my key file", "key")],
                self._unlock_changed,
            )
            with self._group() as self._key_widgets:
                self._file_row("Key file:", self.key_file, self.choose_key_file)
            (self.passphrase,) = self._passphrase_rows(["Passphrase:"])
        self.read_button = self._action_row("Read the message", self.read_message, accent=True)

        with self._card(grow=True):
            self.message = self._text_box("Message:")
            # Read-only, but still selectable and copyable.
            self.message.bind("<Key>", _ignore_editing)
            for event in ("<<Paste>>", "<<Cut>>", "<<Clear>>"):
                self.message.bind(event, lambda _: "break")
            self.save_button = self._action_row("Save the message as a file…", self.save_message)
        self._status_rows()
        self._show(None)
        self._unlock_changed()

    @property
    def with_key(self) -> bool:
        return self.unlock.get() == "key"

    def _unlock_changed(self) -> None:
        self._show_group(self._key_widgets, self.with_key)
        self.passphrase_labels[0].configure(text="Its passphrase:" if self.with_key else "Passphrase:")

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(parent=self.frame, title="Choose an image", filetypes=_IMAGES)
        if path:
            self.image.set(path)
            self._show(None)
            self.set_status("")

    def choose_key_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.frame, title="Choose your key file", filetypes=_KEY_FILES
        )
        if path:
            self.key_file.set(path)

    def read_message(self) -> None:
        passphrase = self.passphrase.get()
        key_file = Path(self.key_file.get().strip()) if self.with_key else None
        self._show(None)
        try:
            image = Path(self.image.get().strip())
            if not image.name:
                raise StegoError("Choose the image that holds the message.")
            if key_file is not None:
                if not key_file.name:
                    raise StegoError("Choose your key file.")
                keys.public_of(key_file)  # is it a key file at all?
            notes.check_passphrase(passphrase)
        except (StegoError, OSError) as error:
            self.set_status(notes.describe(error), error=True)
            return

        def work() -> bytes:
            carrier = open_carrier(image)
            if key_file is not None:
                return core.reveal_with(carrier, keys.load(key_file, passphrase, params=self.app.params))
            return core.reveal(carrier, passphrase, params=self.app.params)

        def done(message: bytes) -> None:
            self.passphrase.set("")
            self._show(message)

        self._in_background(work, done, "Looking for a message…")

    def save_message(self) -> None:
        if self.found is None:
            return
        chosen = filedialog.asksaveasfilename(
            parent=self.frame, title="Save the message", initialfile="message"
        )
        if not chosen:
            return
        try:
            Path(chosen).write_bytes(self.found)
        except OSError as error:
            self.set_status(notes.describe(error), error=True)
            return
        self.set_status(f"Saved the {len(self.found):,}-byte message to {chosen}.", success=True)

    def _show(self, message: bytes | None) -> None:
        """Show a found message, or clear the box (``None``) so no old message is left on screen."""
        self.found = message
        self.message.delete("1.0", "end")
        self.save_button.state(["!disabled"] if message is not None else ["disabled"])
        if message is None:
            return
        try:
            self.message.insert("1.0", message.decode("utf-8"))
            self.set_status(f"Found a {len(message):,}-byte message.", success=True)
        except UnicodeDecodeError:
            self.set_status(
                f"Found a {len(message):,}-byte message, but it isn't plain text. "
                "Save it as a file to open it with the right program."
            )


class KeysPage(_Page):
    def __init__(self, notebook: ttk.Notebook, app: App):
        super().__init__(notebook, app)
        self.public = tk.StringVar()

        with self._card():
            intro = ttk.Label(
                self.area,
                style="Description.TLabel",
                wraplength=self.px(_WRAP),
                justify="left",
                text="With a key pair, others can hide messages for you without agreeing on a passphrase "
                "first. You keep the private key: a file, locked with its own passphrase. You give the "
                "public key to anyone who should be able to write to you.",
            )
            self._wraps(self._place(intro, row=self._next_row(), column=0, columnspan=3, sticky="w"), across=True)
            self.passphrase, self.repeat = self._passphrase_rows(["Passphrase:", "Repeat it:"])
            self.passphrase_note = self._short_passphrase_note(self.passphrase)
        self.make_button = self._action_row(
            "Make a key pair and save the private key as…", self.make_keys, accent=True
        )

        with self._card():
            row = self._next_row()
            self._label("Public key:", row)
            shown = ttk.Entry(self.area, textvariable=self.public, state="readonly")
            self._place(shown, row=row, column=1, sticky="ew", padx=(self.px(theme.LABEL_GAP), self.px(theme.GAP)))
            self.copy_button = self._button("Copy", self.copy_public)
            self._place(self.copy_button, row=row, column=2)
            self.show_button = self._action_row("Show the public key of a key file…", self.show_public)
        self._status_rows()
        self.body.rowconfigure(self._next_row(), weight=1)  # spare height goes below it all
        self._public_changed()

    def make_keys(self) -> None:
        passphrase = self.passphrase.get()
        try:
            notes.check_passphrase(passphrase, self.repeat.get())
        except StegoError as error:
            self.set_status(str(error), error=True)
            return
        chosen = filedialog.asksaveasfilename(
            parent=self.frame,
            title="Save your private key",
            initialfile="private.key",
            defaultextension=".key",
            filetypes=_KEY_FILES,
        )
        if not chosen:
            return

        def done(public: str) -> None:
            self.passphrase.set("")
            self.repeat.set("")
            self._set_public(public)
            self.set_status(
                f"Saved your private key to {chosen}. Keep it, and its passphrase, secret: without both, "
                "messages hidden for you can't be read. Give the public key above to anyone who should be "
                "able to hide messages for you.",
                success=True,
            )

        def work() -> str:
            return keys.create(chosen, passphrase, params=self.app.params)

        self._in_background(work, done, "Making keys…")

    def show_public(self) -> None:
        path = filedialog.askopenfilename(parent=self.frame, title="Choose a key file", filetypes=_KEY_FILES)
        if not path:
            return
        try:
            self._set_public(keys.public_of(path))
        except (StegoError, OSError) as error:
            self.set_status(notes.describe(error), error=True)
            return
        self.set_status(f"The public key of {path}.", success=True)

    def copy_public(self) -> None:
        self.frame.clipboard_clear()
        self.frame.clipboard_append(self.public.get())
        self.set_status("Copied the public key.", success=True)

    def _set_public(self, public: str) -> None:
        self.public.set(public)
        self._public_changed()

    def _public_changed(self) -> None:
        self.copy_button.state(["!disabled"] if self.public.get() else ["disabled"])


def _ignore_editing(event: tk.Event) -> str | None:
    control = bool(event.state & 0x4)
    if event.keysym in _READ_ONLY_KEYS or (control and event.keysym.lower() in {"c", "a"}):
        return None
    return "break"


class CheckPage(_Page):
    def __init__(self, notebook: ttk.Notebook, app: App):
        super().__init__(notebook, app)
        self.image = tk.StringVar()
        self.findings: list[detect.Finding] = []

        with self._card():
            intro = ttk.Label(
                self.area,
                style="Description.TLabel",
                wraplength=self.px(_WRAP),
                justify="left",
                text=f"{notes.CHECK_INTRO} {notes.CHECK_NOTE}",
            )
            self._wraps(self._place(intro, row=self._next_row(), column=0, columnspan=3, sticky="w"), across=True)
            self._file_row("Image:", self.image, self.choose_image)
        self.check_button = self._action_row("Check the image", self.check_image, accent=True)

        with self._card(grow=True):
            self.results = ttk.Frame(self.area, style="OnCard.TFrame")
            self._place(self.results, row=self._next_row(), column=0, columnspan=3, sticky="nsew")
            self.results.columnconfigure(0, weight=1)
            self.results.bind("<Configure>", self._rewrap_results)
        self._status_rows()
        self._show([])

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(parent=self.frame, title="Choose an image to check", filetypes=_IMAGES)
        if path:
            self.image.set(path)
            self._show([])
            self.set_status("")

    def check_image(self) -> None:
        image = Path(self.image.get().strip())
        self._show([])
        if not image.name:
            self.set_status("Choose the image to check.", error=True)
            return

        def work(report) -> tuple[list[detect.Finding], list[str]]:
            carrier = open_carrier(image)
            return detect.check(carrier, part(report, 0.0, 0.9)), detect.file_notes(carrier)

        def done(outcome: tuple[list[detect.Finding], list[str]]) -> None:
            findings, file_notes = outcome
            self._show(findings, file_notes)
            self.set_status(notes.check_summary(findings), caution=notes.check_found_something(findings))

        self._in_background(work, done, "Checking the image…", measured=True)

    def _show(self, findings: list[detect.Finding], file_notes: list[str] = ()) -> None:
        """Show each test's finding and the notes on the file, or (with none) say where they will
        appear."""
        self.findings, self.file_notes = findings, list(file_notes)
        for child in self.results.winfo_children():
            child.destroy()
        if not findings:
            ttk.Label(
                self.results, style="Description.TLabel", justify="left",
                text="The tests' results appear here.",
            ).grid(row=0, column=0, sticky="w")
        colors = {detect.Verdict.UNUSUAL: _WARNING, detect.Verdict.STRONG: _ERROR}
        for number, finding in enumerate(findings):
            row = 3 * number
            space = (self.px(2 * theme.GAP) if number else 0, 0)
            ttk.Label(self.results, style="Card.TLabel", text=finding.test.name).grid(
                row=row, column=0, sticky="w", pady=space
            )
            looks_for = finding.test.looks_for
            ttk.Label(
                self.results, style="Note.TLabel", justify="left",
                text=f"Looks for {looks_for}.",
            ).grid(row=row + 1, column=0, sticky="w")
            details = ttk.Label(
                self.results, style="Card.TLabel", justify="left", text=notes.finding_details(finding)
            )
            if finding.verdict in colors:
                details.configure(foreground=colors[finding.verdict])
            details.grid(row=row + 2, column=0, sticky="w", pady=(self.px(2), 0))
        row = 3 * len(findings)
        if file_notes:
            ttk.Label(self.results, style="Card.TLabel", text=notes.FILE_NOTES, justify="left").grid(
                row=row, column=0, sticky="w", pady=(self.px(3 * theme.GAP), 0)
            )
        for number, note in enumerate(file_notes, 1):
            ttk.Label(self.results, style="Note.TLabel", justify="left", text=note).grid(
                row=row + number, column=0, sticky="w", pady=(self.px(2), 0)
            )
        self._rewrap_results()

    def _rewrap_results(self, event: tk.Event | None = None) -> None:
        width = event.width if event is not None else self.results.winfo_width()
        wrap = max(self.px(200), width)
        for label in self.results.winfo_children():
            if str(label.cget("wraplength")) != str(wrap):
                label.configure(wraplength=wrap)


def _sharp_on_high_dpi() -> None:
    """Without this, Windows scales the window up as a blurry picture on high-resolution screens."""
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def main() -> None:
    if sys.platform == "win32":
        _sharp_on_high_dpi()
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()

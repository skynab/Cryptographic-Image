"""A small window for hiding and reading messages, for use without a terminal.

Start it with ``stego-gui`` (installed with the package) or ``python -m stego.gui``. It does what
the ``stego`` command does, with the same checks, settings and files: one page hides a message,
the other reads one.

Nothing is written anywhere except the files you choose: no settings, no list of recent files, no
log. Passphrases are cleared from the window after each use. Hiding runs in the background, so the
window stays responsive; it can't be closed until that has finished, so no file is left half done.
"""

from __future__ import annotations

import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from stego import core, notes
from stego.carriers import open_carrier
from stego.crypto import DEFAULT_KDF, OVERHEAD, KdfParams, packed_size
from stego.errors import StegoError

_PAD = 8
_WRAP = 540  # pixels at which notes and status messages wrap
_ERROR = "#b00020"
_WARNING = "#8a5a00"
_IMAGES = [("Images", "*.jpg *.jpeg *.png"), ("All files", "*.*")]
# Keys that only move around or copy, which a read-only text box still lets through.
_READ_ONLY_KEYS = {"Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next", "Tab"}


class App:
    def __init__(self, root: tk.Tk, *, params: KdfParams = DEFAULT_KDF):
        self.root = root
        self.params = params  # tests use cheaper Argon2 settings
        root.title("Cryptographic Image")
        root.minsize(600, 560)
        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True, padx=_PAD, pady=_PAD)
        self.hide_page = HidePage(notebook, self)
        self.read_page = ReadPage(notebook, self)
        notebook.add(self.hide_page.frame, text="Hide a message")
        notebook.add(self.read_page.frame, text="Read a message")
        root.protocol("WM_DELETE_WINDOW", self.close)

    @property
    def busy(self) -> bool:
        return self.hide_page.busy or self.read_page.busy

    def close(self) -> None:
        if self.busy:
            for page in (self.hide_page, self.read_page):
                if page.busy:
                    page.set_status("Please wait until this has finished; then the window can close.")
            return
        self.root.destroy()


class _Page:
    def __init__(self, notebook: ttk.Notebook, app: App):
        self.app = app
        self.frame = ttk.Frame(notebook, padding=2 * _PAD)
        self.frame.columnconfigure(1, weight=1)
        self.busy = False
        self._buttons: list[ttk.Button] = []
        self._row = 0

    # --- Building ---

    def _next_row(self) -> int:
        self._row += 1
        return self._row - 1

    def _file_row(self, label: str, variable: tk.StringVar, choose) -> ttk.Entry:
        row = self._next_row()
        ttk.Label(self.frame, text=label).grid(row=row, column=0, sticky="w", pady=_PAD // 2)
        entry = ttk.Entry(self.frame, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", padx=(_PAD, _PAD))
        self._button("Choose…", choose).grid(row=row, column=2)
        return entry

    def _passphrase_rows(self, labels: list[str]) -> list[tk.StringVar]:
        variables, entries = [], []
        for label in labels:
            row = self._next_row()
            ttk.Label(self.frame, text=label).grid(row=row, column=0, sticky="w", pady=_PAD // 2)
            variable = tk.StringVar()
            entry = ttk.Entry(self.frame, textvariable=variable, show="•")
            entry.grid(row=row, column=1, columnspan=2, sticky="ew", padx=(_PAD, 0))
            variables.append(variable)
            entries.append(entry)
        shown = tk.BooleanVar(value=False)

        def toggle() -> None:
            for entry in entries:
                entry.configure(show="" if shown.get() else "•")

        ttk.Checkbutton(self.frame, text="Show passphrase", variable=shown, command=toggle).grid(
            row=self._next_row(), column=1, sticky="w", padx=(_PAD, 0)
        )
        return variables

    def _text_box(self, label: str, **options) -> tk.Text:
        """A multi-line text box with a scroll bar, taking up any spare height of the page."""
        row = self._next_row()
        ttk.Label(self.frame, text=label).grid(row=row, column=0, sticky="nw", pady=_PAD // 2)
        holder = ttk.Frame(self.frame)
        holder.grid(row=row, column=1, columnspan=2, sticky="nsew", padx=(_PAD, 0), pady=_PAD // 2)
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        box = tk.Text(holder, height=9, wrap="word", font="TkTextFont", **options)
        box.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(holder, orient="vertical", command=box.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        box.configure(yscrollcommand=scroll.set)
        self.frame.rowconfigure(row, weight=1)
        return box

    def _button(self, text: str, command) -> ttk.Button:
        button = ttk.Button(self.frame, text=text, command=command)
        self._buttons.append(button)
        return button

    def _status_rows(self) -> None:
        self.progress = ttk.Progressbar(self.frame, mode="indeterminate")
        self.progress.grid(row=self._next_row(), column=0, columnspan=3, sticky="ew", pady=(_PAD, 0))
        self.progress.grid_remove()  # shown only while working
        self.status = ttk.Label(self.frame, wraplength=_WRAP, justify="left")
        self.status.grid(row=self._next_row(), column=0, columnspan=3, sticky="w", pady=(_PAD, 0))

    # --- Running ---

    def set_status(self, text: str, *, error: bool = False) -> None:
        self.status.configure(text=text, foreground=_ERROR if error else "")

    def _in_background(self, work, done, message: str) -> None:
        """Run ``work()`` on another thread, then ``done(result)`` back on the window's thread."""
        self.busy = True
        was_disabled = [button.instate(["disabled"]) for button in self._buttons]
        for button in self._buttons:
            button.state(["disabled"])
        self.progress.grid()
        self.progress.start(12)
        self.set_status(message)
        outcome: dict = {}

        def run() -> None:
            try:
                outcome["result"] = work()
            except Exception as error:  # reported in the window below
                outcome["error"] = error

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def check() -> None:
            if thread.is_alive():
                self.frame.after(50, check)
                return
            self.busy = False
            self.progress.stop()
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


class HidePage(_Page):
    def __init__(self, notebook: ttk.Notebook, app: App):
        super().__init__(notebook, app)
        self.cover = tk.StringVar()
        self._capacity: int | None = None
        self._pending_size = None

        entry = self._file_row("Image:", self.cover, self.choose_cover)
        entry.bind("<Return>", lambda _: self.refresh_cover())
        entry.bind("<FocusOut>", lambda _: self.refresh_cover())
        self.cover_info = ttk.Label(self.frame, wraplength=_WRAP, justify="left")
        self.cover_info.grid(row=self._next_row(), column=1, columnspan=2, sticky="w", padx=(_PAD, 0))

        self.message = self._text_box("Message:", undo=True)
        self.message.bind("<<Modified>>", self._message_changed)
        self.size = ttk.Label(self.frame)
        self.size.grid(row=self._next_row(), column=1, columnspan=2, sticky="w", padx=(_PAD, 0))

        self.passphrase, self.repeat = self._passphrase_rows(["Passphrase:", "Repeat it:"])
        self.passphrase_note = ttk.Label(self.frame, wraplength=_WRAP, justify="left", foreground=_WARNING)
        self.passphrase_note.grid(row=self._next_row(), column=1, columnspan=2, sticky="w", padx=(_PAD, 0))
        self.passphrase.trace_add("write", lambda *_: self._passphrase_changed())

        self.hide_button = self._button("Hide and save as…", self.hide_message)
        self.hide_button.grid(row=self._next_row(), column=1, columnspan=2, sticky="e", pady=(_PAD, 0))
        self._status_rows()

    def choose_cover(self) -> None:
        path = filedialog.askopenfilename(parent=self.frame, title="Choose an image", filetypes=_IMAGES)
        if path:
            self.cover.set(path)
            self.refresh_cover()

    def refresh_cover(self) -> None:
        self._capacity = None
        path = self.cover.get().strip()
        if not path:
            self.cover_info.configure(text="")
        else:
            try:
                carrier = open_carrier(path)
            except (StegoError, OSError) as error:
                self.cover_info.configure(text=notes.describe(error), foreground=_ERROR)
            else:
                self._capacity = core.safe_capacity(carrier)
                lines = [f"{carrier.kind} image. It can safely hide up to {self._capacity:,} bytes."]
                lines += [f"Note: {warning}" for warning in carrier.warnings]
                self.cover_info.configure(text="\n".join(lines), foreground="")
        self._update_size()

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
        needed = packed_size(message) - OVERHEAD  # after compression, as the limit counts it
        if self._capacity is None:
            self.size.configure(text=f"{needed:,} bytes after compression", foreground="")
        elif needed > self._capacity:
            self.size.configure(text=f"{needed:,} of {self._capacity:,} bytes: too long", foreground=_ERROR)
        else:
            self.size.configure(text=f"{needed:,} of {self._capacity:,} bytes", foreground="")

    def _passphrase_changed(self) -> None:
        length = len(self.passphrase.get())
        short = 0 < length < notes.SHORT_PASSPHRASE
        self.passphrase_note.configure(text=notes.SHORT_PASSPHRASE_NOTE if short else "")

    def _message_bytes(self) -> bytes:
        return self.message.get("1.0", "end-1c").encode("utf-8")

    def hide_message(self) -> None:
        message = self._message_bytes()
        passphrase = self.passphrase.get()
        try:
            cover = Path(self.cover.get().strip())
            if not cover.name:
                raise StegoError("Choose the image to hide the message in.")
            carrier = open_carrier(cover)
            if not message:
                raise StegoError("The message is empty.")
            core.check_fits(carrier, message)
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

        def work():
            result = core.hide(carrier, message, passphrase, params=self.app.params)
            carrier.save(output)
            return result

        def done(result) -> None:
            self.passphrase.set("")
            self.repeat.set("")
            summary = notes.hiding_summary(len(message), output, result, carrier)
            self.set_status(f"{summary}\n\n{notes.AFTER_HIDING}")

        self._in_background(work, done, "Hiding the message. This can take a few seconds…")


class ReadPage(_Page):
    def __init__(self, notebook: ttk.Notebook, app: App):
        super().__init__(notebook, app)
        self.image = tk.StringVar()
        self.found: bytes | None = None

        self._file_row("Image:", self.image, self.choose_image)
        (self.passphrase,) = self._passphrase_rows(["Passphrase:"])
        self.read_button = self._button("Read the message", self.read_message)
        self.read_button.grid(row=self._next_row(), column=1, columnspan=2, sticky="e", pady=(_PAD, 0))

        self.message = self._text_box("Message:")
        # Read-only, but still selectable and copyable.
        self.message.bind("<Key>", _ignore_editing)
        for event in ("<<Paste>>", "<<Cut>>", "<<Clear>>"):
            self.message.bind(event, lambda _: "break")

        self.save_button = self._button("Save the message as a file…", self.save_message)
        self.save_button.grid(row=self._next_row(), column=1, columnspan=2, sticky="e")
        self._status_rows()
        self._show(None)

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(parent=self.frame, title="Choose an image", filetypes=_IMAGES)
        if path:
            self.image.set(path)
            self._show(None)
            self.set_status("")

    def read_message(self) -> None:
        passphrase = self.passphrase.get()
        self._show(None)
        try:
            image = Path(self.image.get().strip())
            if not image.name:
                raise StegoError("Choose the image that holds the message.")
            notes.check_passphrase(passphrase)
        except StegoError as error:
            self.set_status(str(error), error=True)
            return

        def work() -> bytes:
            return core.reveal(open_carrier(image), passphrase, params=self.app.params)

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
        self.set_status(f"Saved the {len(self.found):,}-byte message to {chosen}.")

    def _show(self, message: bytes | None) -> None:
        """Show a found message, or clear the box (``None``) so no old message is left on screen."""
        self.found = message
        self.message.delete("1.0", "end")
        self.save_button.state(["!disabled"] if message is not None else ["disabled"])
        if message is None:
            return
        try:
            self.message.insert("1.0", message.decode("utf-8"))
            self.set_status(f"Found a {len(message):,}-byte message.")
        except UnicodeDecodeError:
            self.set_status(
                f"Found a {len(message):,}-byte message, but it isn't plain text. "
                "Save it as a file to open it with the right program."
            )


def _ignore_editing(event: tk.Event) -> str | None:
    control = bool(event.state & 0x4)
    if event.keysym in _READ_ONLY_KEYS or (control and event.keysym.lower() in {"c", "a"}):
        return None
    return "break"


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

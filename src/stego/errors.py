"""Errors the tool reports to the user. The command line prints their message and exits."""


class StegoError(Exception):
    """Base class for every error with a message meant for the user."""


class DecryptionError(StegoError):
    """No message could be recovered from the data."""


class NotFoundError(DecryptionError):
    """There is no message, or the passphrase is wrong (the two can't be told apart)."""


class UnsupportedFormatError(StegoError):
    """A message was found but uses a format this version doesn't understand."""


class UnsupportedImageError(StegoError):
    """The image can't be used to hide a message."""


class CapacityError(StegoError):
    """The message is too big to hide safely in the image."""

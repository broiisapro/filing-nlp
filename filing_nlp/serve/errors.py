"""Why a request to classify cannot be answered.

The messages are shown to whoever asked, so they never hold a path of this machine.
"""


class RequestError(Exception):
    """A request that cannot be answered."""


class BadInput(RequestError):
    """What was sent cannot be used."""


class TooLarge(RequestError):
    """What was sent is larger than is read."""


class NotFound(RequestError):
    """There is no such filing."""


class Unavailable(RequestError):
    """The filing cannot be had now."""

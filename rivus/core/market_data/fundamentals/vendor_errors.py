"""Exception sets for the vendor fetch boundary of the fundamental-data adapters.

Optional SDKs: ``ImportError`` means unconfigured and must not fail a tool call.
``OSError`` covers sockets, ``requests``/``curl_cffi`` and ``urllib``;
``PANDAS_COMPUTE_ERRORS`` unexpected payload shapes; SDK bases that are not
``OSError`` are resolved by name to avoid importing them.
"""

import importlib
import importlib.util

from rivus.core.market_data.fundamentals.constants import PANDAS_COMPUTE_ERRORS

VENDOR_HTTP_ERRORS: tuple[type[BaseException], ...] = (
    ImportError,
    OSError,
    *PANDAS_COMPUTE_ERRORS,
)

# nltk raises LookupError when the VADER lexicon is not installed (social-sentiment adapters).
NLTK_LEXICON_MISSING = "builtins.LookupError"
# require_http_success raises TransientVenueError (429 / 5xx); other statuses are OSError.
VENUE_FAULT_EXCEPTION_NAMES = ("rivus.core.market_data.fetch.errors.TransientVenueError",)
YFINANCE_EXCEPTION_NAMES = ("yfinance.exceptions.YFException", "curl_cffi.curl.CurlError")
REDDIT_EXCEPTION_NAMES = (
    "prawcore.exceptions.PrawcoreException",
    "praw.exceptions.PRAWException",
    NLTK_LEXICON_MISSING,
)
TWITTER_EXCEPTION_NAMES = ("tweepy.errors.TweepyException", NLTK_LEXICON_MISSING)


def vendor_errors(*sdk_exception_names: str) -> tuple[type[BaseException], ...]:
    """``VENDOR_HTTP_ERRORS`` plus the named SDK exception classes whose package is installed.

    A package that is not installed contributes nothing: the SDK call then raises
    ``ImportError``, which is already in the set.
    """
    sdk_errors: list[type[BaseException]] = []
    for qualified_name in sdk_exception_names:
        module_name, class_name = qualified_name.rsplit(".", 1)
        if importlib.util.find_spec(module_name.split(".")[0]) is None:
            continue
        sdk_errors.append(getattr(importlib.import_module(module_name), class_name))
    return (*VENDOR_HTTP_ERRORS, *sdk_errors)

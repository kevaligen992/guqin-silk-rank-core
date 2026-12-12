"""Package entrypoint for `python3 -m guqin_silk_rank`."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

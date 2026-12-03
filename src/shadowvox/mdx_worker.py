"""Run one separation job inside the Manager-selected Python environment."""
import sys
from pathlib import Path


def main(song, models, output):
    try:
        import numpy as np
        from .mdx_portable import _separate_local
    except (ImportError, OSError):
        return 86
    stems = _separate_local(song, Path(models), print)
    np.savez(output, **stems)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    sys.path.insert(0, str(folder.parent))
    try:
        from gupy import Gupy, preset_options
    except ImportError as error:
        dependency = error.name or "a dependency"
        title = "Oops, something went wrong."
        detail = f"Couldn't load {dependency}."
        hint = "(?) Use the Python environment with PyTorch and normie.chatbot installed."
        if (
            sys.stderr.isatty()
            and os.environ.get("TERM") != "dumb"
            and "NO_COLOR" not in os.environ
        ):
            title = f"\x1b[1;91m{title}\x1b[0m"
            detail = f"\x1b[2;3;31m{detail}\x1b[0m"
            hint = f"\x1b[3;91m{hint}\x1b[0m"
        print(title, detail, hint, sep="\n", file=sys.stderr)
        raise SystemExit(1) from None

    with preset_options(__file__) as options:
        model = Gupy(**vars(options))
        _ = model << (folder / "Yamabuki.json")
        _ = model >> (folder / "Yamabuki.gupy")

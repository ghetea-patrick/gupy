import errno
import sys
from argparse import Namespace
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, TypeVar, overload

from dojo import (
    Example,
    Samples,
    Terminal,
    TrainingOptions,
    check_resolution,
    done,
    examples,
    failure,
    read_dataset,
    script_options,
    train_to,
    write_checkpoint,
)
from guru import (
    Angles,
    CoinInput,
    Combination,
    Device,
    Disk,
    GupyNetwork,
    Prompts,
    predict_angles,
    read_checkpoint,
)

CoinTuple: TypeAlias = tuple[CoinInput, ...]
ExampleRow = TypeVar("ExampleRow", bound=Example)
ComboKey = TypeVar("ComboKey", bound=CoinTuple | str)
Predictions: TypeAlias = Combination | list[Combination] | tuple[Combination, ...]


@dataclass(frozen=True)
class errorstring:
    @staticmethod
    def missing_coins() -> RuntimeError:
        return RuntimeError('Choose your coins first. Try model << ("salmon", "tuna").')

    @staticmethod
    def empty_pairs() -> ValueError:
        return ValueError("Add at least one pair of coins and text.")

    @staticmethod
    def source_format() -> ValueError:
        return ValueError("Open a .json dataset, a .gupy checkpoint, or a .gupy.tmp checkpoint.")

    @staticmethod
    def source_type() -> TypeError:
        return TypeError(
            "Pass a coin tuple, an example mapping, a list of example pairs, or a file path."
        )

    @staticmethod
    def destination_type() -> TypeError:
        return TypeError('Give the checkpoint a path, like model >> "sushi".')

    @staticmethod
    def empty_filename() -> ValueError:
        return ValueError("Give your checkpoint a filename.")

    @staticmethod
    def directory_destination() -> ValueError:
        return ValueError("There's a folder with that name. Choose a filename for the checkpoint.")

    @staticmethod
    def nothing_to_save() -> RuntimeError:
        return RuntimeError("Add some examples or load a checkpoint before saving.")

    @staticmethod
    def untrained(name: str = "Gupy") -> RuntimeError:
        if name != "Gupy":
            return RuntimeError(
                f"Train {name} with python {name}/{name}.py, then open {name}() again."
            )
        return RuntimeError(
            'Train with model >> "sushi" or open a checkpoint with model << "sushi.gupy".'
        )


def is_checkpoint_path(path: Path) -> bool:
    return path.name.lower().endswith((".gupy", ".gupy.tmp"))


class Gupy:
    _preset = False

    def __init__(
        self,
        *,
        epochs: int | None = None,
        batch_size: int | None = None,
        learning_rate: float | None = None,
        patience: int | None = None,
        min_delta: float | None = None,
        progress: bool = True,
        device: Device = "cpu",
    ) -> None:
        self._options = TrainingOptions(
            epochs, batch_size, learning_rate, patience, min_delta, progress
        )
        self._device = device
        self._disk: Disk | None = None
        self._samples: Samples = []
        self._model: GupyNetwork | None = None
        if self._preset:
            name = type(self).__name__
            path = Path(__file__).resolve().parent / name / f"{name}.gupy"
            if path.stat().st_size:
                _ = self << path

    @property
    def coins(self) -> Combination | None:
        return None if self._disk is None else self._disk.coins

    def _start(self, disk: Disk, samples: Samples) -> None:
        if self._options.progress:
            check_resolution(disk)
        self._disk, self._samples, self._model = disk, samples, None

    def __lshift__(
        self, source: CoinTuple | Mapping[ComboKey, Prompts] | list[ExampleRow] | str | Path
    ) -> "Gupy":
        if isinstance(source, tuple):
            self._start(Disk(source), [])
        elif isinstance(source, (Mapping, list)):
            if isinstance(source, list) and not source:
                raise errorstring.empty_pairs()
            if self._disk is None:
                raise errorstring.missing_coins()
            pairs = source.items() if isinstance(source, Mapping) else source
            rows = examples(self._disk, pairs)
            self._samples.extend(rows)
            self._model = None
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if path.suffix.lower() == ".json":
                self._start(*read_dataset(path))
            elif is_checkpoint_path(path):
                disk, model = read_checkpoint(path, self._device)
                if self._options.progress:
                    check_resolution(disk)
                self._disk, self._samples, self._model = disk, [], model
            else:
                raise errorstring.source_format()
        else:
            raise errorstring.source_type()
        return self

    def __rshift__(self, destination: str | Path) -> "Gupy":
        if not isinstance(destination, (str, Path)):
            raise errorstring.destination_type()
        path = Path(destination)
        if path.name in ("", ".."):
            raise errorstring.empty_filename()
        if not is_checkpoint_path(path):
            path = path.with_name(path.name + ".gupy")
        if path.is_dir():
            raise errorstring.directory_destination()
        if self._disk is None:
            raise errorstring.nothing_to_save()
        if self._model is not None:
            write_checkpoint(path, self._disk, self._model)
            if self._options.progress:
                done(path)
        else:
            if not self._samples:
                raise errorstring.nothing_to_save()
            self._model = train_to(path, self._disk, self._samples, self._options, self._device)
        return self

    @overload
    def angle(self, raw_prompt: str) -> float: ...

    @overload
    def angle(self, raw_prompt: list[str]) -> list[float]: ...

    @overload
    def angle(self, raw_prompt: tuple[str, ...]) -> tuple[float, ...]: ...

    def angle(self, raw_prompt: Prompts) -> Angles:
        if self._model is None:
            raise errorstring.untrained(type(self).__name__)
        return predict_angles(self._model, raw_prompt)

    @overload
    def __call__(self, raw_prompt: str) -> Combination: ...

    @overload
    def __call__(self, raw_prompt: list[str]) -> list[Combination]: ...

    @overload
    def __call__(self, raw_prompt: tuple[str, ...]) -> tuple[Combination, ...]: ...

    def __call__(self, raw_prompt: Prompts) -> Predictions:
        disk = self._disk
        if disk is None:
            raise errorstring.untrained(type(self).__name__)
        angles = self.angle(raw_prompt)
        if isinstance(angles, (int, float)):
            return disk.lookup(angles)
        results = [disk.lookup(angle) for angle in angles]
        return tuple(results) if isinstance(raw_prompt, tuple) else results


class _Preset(Gupy):
    _preset = True


class Kin(_Preset):
    """Pick out the Tokyo neighborhoods on your itinerary."""


class Gin(_Preset):
    """Take a sushi order, from one tuna roll to a mixed plate."""


class Ryukin(_Preset):
    """Spot what a subway rider needs help with, from tickets to exits."""


class Wakin(_Preset):
    """Find the Osaka sights on your list, from the castle to the aquarium."""


class Demekin(_Preset):
    """Turn a Japanese meal idea into a short list of ingredients."""


class Kohaku(_Preset):
    """Catch the details of a cafe order, right down to the ice."""


class Tancho(_Preset):
    """Pick out the items on a convenience store shopping list."""


class Yamabuki(_Preset):
    """Sort guest requests at a hotel in Japan, from fresh towels to breakfast."""


class Ponyo(_Preset):
    """Find the food, games, music and fireworks in a summer festival plan."""


PRESETS = {
    preset.__name__: preset
    for preset in (Kin, Gin, Ryukin, Wakin, Demekin, Kohaku, Tancho, Yamabuki, Ponyo)
}


@contextmanager
def preset_options(script: str | Path) -> Iterator[Namespace]:
    script = Path(script).resolve()
    name = script.stem
    description = PRESETS[name].__doc__ or f"Train {name}."
    args = script_options(script, description)
    try:
        yield args
    except KeyboardInterrupt:
        term = Terminal(sys.stderr)
        term.write(term.paint("Cancelled.", "3") + "\n")
        raise SystemExit(130) from None
    except (ValueError, TypeError, RuntimeError, ArithmeticError, OSError) as error:
        if isinstance(error, FileNotFoundError):
            message = (
                f"Couldn't find {Path(error.filename).name}."
                if error.filename
                else "A file is missing."
            )
            hint = (
                f"Keep {name}.json beside {name}.py."
                if error.filename == str(script.with_suffix(".json"))
                else "Check the file location and try again."
            )
        elif isinstance(error, PermissionError):
            message = "Gupy can't read or write a file in this folder."
            hint = "Check your permissions for the model and Backup folders."
        elif isinstance(error, OSError) and error.errno == errno.ENOSPC:
            message = "There isn't enough space to save this run."
            hint = "Free up some space in the model folder and try again."
        elif isinstance(error, UnicodeDecodeError):
            message = f"Gupy couldn't read the text in {name}.json."
            hint = "Save the dataset as UTF-8 and try again."
        else:
            message = str(error)
            hint = ""
        failure(message, hint)
        raise SystemExit(1) from None


def train_preset(script: str | Path) -> None:
    path = Path(script).resolve()
    with preset_options(path) as options:
        router = Gupy(**vars(options))
        _ = router << path.with_suffix(".json")
        _ = router >> path.with_suffix(".gupy")

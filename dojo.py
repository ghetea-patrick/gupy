import argparse
import errno
import json
import math
import os
import re
import shutil
import sys
import textwrap
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, NoReturn, TextIO, TypeAlias

import torch
from guru import (
    CoinInput,
    Combination,
    Device,
    Disk,
    GupyNetwork,
    Prompts,
    characters,
    normalized,
    pad_characters,
    unique_object,
)
from torch.utils.data import DataLoader, Dataset

if os.name == "nt":
    import ctypes
    import msvcrt
else:
    import fcntl


Example: TypeAlias = tuple[Sequence[CoinInput], Prompts] | list[Sequence[CoinInput] | Prompts]
Samples: TypeAlias = list[tuple[str, int]]
Row: TypeAlias = tuple[torch.Tensor, float]
Batch: TypeAlias = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class errorstring:
    @staticmethod
    def example_text() -> ValueError:
        return ValueError(
            "Give each combination a prompt or a nonempty list of prompts. Use text for every prompt."
        )

    @staticmethod
    def missing_examples() -> ValueError:
        return ValueError("Add at least one training example.")

    @staticmethod
    def dataset_fields() -> ValueError:
        return ValueError("Give your JSON file two fields, Coins and Combo.")

    @staticmethod
    def combo_row() -> ValueError:
        return ValueError('Pair each combination with its text, like [["tuna"], "One tuna roll."].')

    @staticmethod
    def combo_format() -> ValueError:
        return ValueError("Use a list of pairs or an object for Combo.")

    @staticmethod
    def invalid_json(path: Path, error: json.JSONDecodeError) -> ValueError:
        return ValueError(
            f"Check {path.name} at line {error.lineno}, column {error.colno}. {error.msg}."
        )

    @staticmethod
    def encoded_key(key: str) -> ValueError:
        return ValueError(f"Check the Combo key {key!r}. Use a JSON array of coins.")

    @staticmethod
    def positive_integer(name: str) -> ValueError:
        return ValueError(f"Choose a whole number above zero for {name}.")

    @staticmethod
    def finite_value(name: str) -> ValueError:
        return ValueError(f"Use a finite number for {name}.")

    @staticmethod
    def learning_rate() -> ValueError:
        return ValueError("Pick a learning rate above zero.")

    @staticmethod
    def min_delta() -> ValueError:
        return ValueError("Set min_delta to zero or more.")

    @staticmethod
    def progress_option() -> TypeError:
        return TypeError("Set progress to True or False.")

    @staticmethod
    def epoch_floor(minimum: int) -> ValueError:
        return ValueError(
            f"This disk needs at least {minimum} epochs. Pick a higher limit or let Gupy choose."
        )

    @staticmethod
    def conflicting_targets() -> ValueError:
        return ValueError(
            "The same normalized prompt points to different combinations. Give it one target."
        )

    @staticmethod
    def nonfinite_loss() -> FloatingPointError:
        return FloatingPointError("The loss is no longer finite. Try a smaller learning rate.")

    @staticmethod
    def incomplete_log() -> OSError:
        return OSError("Couldn't finish writing the log. Check free space and try again.")

    @staticmethod
    def missing_snapshot() -> RuntimeError:
        return RuntimeError("Training ended before Gupy could save a valid set of weights.")

    @staticmethod
    def device(name: str) -> ValueError:
        return ValueError(f"Can't train on {name!r} here. Try using the CPU.")


def check_resolution(disk: Disk) -> None:
    if disk.width < 1:
        width = f"{disk.width:.6g}" if disk.width else f"360/2^{disk.coin_count}"
        message = f"Each sector spans {width} degrees. Small errors can change the combination."
        if disk.coin_count > 52:
            message += " Some sectors contain no representable binary64 angle."
        term = Terminal(sys.stderr)
        term.write(
            term.paragraph("Small sectors", "1;93") + "\n" + term.paragraph(message, "3") + "\n"
        )


def examples(disk: Disk, pairs: Iterable[Example]) -> Samples:
    rows: Samples = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise errorstring.combo_row()
        combo, texts = pair
        if isinstance(combo, str):
            try:
                combo = json.loads(combo, object_pairs_hook=unique_object)
            except json.JSONDecodeError as error:
                raise errorstring.encoded_key(combo) from error
        sector = disk.rank(combo)
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, (list, tuple)) or not texts:
            raise errorstring.example_text()
        for text in texts:
            if not isinstance(text, str):
                raise errorstring.example_text()
            rows.append((text, sector))
    if not rows:
        raise errorstring.missing_examples()
    return rows


def read_dataset(path: str | Path) -> tuple[Disk, Samples]:
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig") as source:
            data = json.load(source, object_pairs_hook=unique_object)
    except json.JSONDecodeError as error:
        raise errorstring.invalid_json(path, error) from error
    if not isinstance(data, dict) or set(data) != {"Coins", "Combo"}:
        raise errorstring.dataset_fields()
    disk = Disk(data["Coins"])
    entries = data["Combo"]
    if not isinstance(entries, (dict, list)):
        raise errorstring.combo_format()
    return disk, examples(disk, entries.items() if isinstance(entries, dict) else entries)


def positive_int(name: str, value: int) -> int:
    if type(value) is not int or value < 1:
        raise errorstring.positive_integer(name)
    return value


def finite_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise errorstring.finite_value(name)
    return value


@dataclass(frozen=True)
class TrainingOptions:
    epochs: int | None = None
    batch_size: int | None = None
    learning_rate: float | None = None
    patience: int | None = None
    min_delta: float | None = None
    progress: bool = True

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "patience"):
            value = getattr(self, name)
            if value is not None:
                positive_int(name, value)
        if (
            self.learning_rate is not None
            and finite_number("learning_rate", self.learning_rate) <= 0
        ):
            raise errorstring.learning_rate()
        if self.min_delta is not None and finite_number("min_delta", self.min_delta) < 0:
            raise errorstring.min_delta()
        if type(self.progress) is not bool:
            raise errorstring.progress_option()


def sector_count(disk: Disk) -> str:
    return str(disk.count) if disk.coin_count < 64 else f"2^{disk.coin_count}"


def recommended_examples(disk: Disk) -> int:
    per_sector = 2 + (disk.coin_count + 1) // 2
    return disk.count * per_sector


def minimum_epochs(disk: Disk) -> int:
    return 4 + 2 * (1 + disk.coin_count.bit_length())


@dataclass(frozen=True)
class TrainingPlan:
    epochs: int
    batch_size: int
    learning_rate: float
    minimum_epochs: int
    patience: int
    min_delta: float

    @classmethod
    def for_disk(cls, disk: Disk, sample_count: int, options: TrainingOptions) -> "TrainingPlan":
        positive_int("sample_count", sample_count)
        bits = disk.coin_count
        minimum = minimum_epochs(disk)
        batch = options.batch_size or min(sample_count, 64)
        steps = math.ceil(sample_count / batch)
        epochs = options.epochs or minimum + math.ceil((64 + 80 * bits) / steps)
        if epochs < minimum:
            raise errorstring.epoch_floor(minimum)
        rate = options.learning_rate or 0.0024 / (1 + bits**2)
        delta = (disk.width / 360) ** 2 / 2048 if options.min_delta is None else options.min_delta
        return cls(epochs, batch, rate, minimum, options.patience or 3 + bits.bit_length(), delta)


class TrainingRows(Dataset[Row]):
    def __init__(self, rows: list[Row], distinct: int, covered: int) -> None:
        self.rows = rows
        self.distinct = distinct
        self.covered = covered

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Row:
        return self.rows[index]


def prepare_rows(disk: Disk, samples: Samples) -> TrainingRows:
    texts = normalized([text for text, _ in samples])
    targets: dict[str, int] = {}
    rows: list[Row] = []
    for text, (_, index) in zip(texts, samples, strict=True):
        if targets.setdefault(text, index) != index:
            raise errorstring.conflicting_targets()
        rows.append((characters(text), disk.center(index)))
    return TrainingRows(rows, len(targets), len(set(targets.values())))


def collate(rows: list[Row]) -> Batch:
    inputs, targets = zip(*rows)
    return pad_characters(list(inputs)), torch.tensor(targets, dtype=torch.float64)


def circular_loss(angles: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    arc = (angles - targets + 180.0).remainder(360.0) - 180.0
    return (arc / 180.0).square().mean()


def train_epoch(
    model: GupyNetwork, loader: DataLoader[Row], optimizer: torch.optim.Optimizer, device: Device
) -> None:
    model.train()
    for inputs, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = circular_loss(model(inputs.to(device)), targets.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


@torch.inference_mode()
def measure_loss(model: GupyNetwork, loader: DataLoader[Row], device: Device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for inputs, targets in loader:
        loss = circular_loss(model(inputs.to(device)), targets.to(device))
        total += loss.item() * len(targets)
        count += len(targets)
    if not count:
        raise errorstring.missing_examples()
    result = total / count
    if not math.isfinite(result):
        raise errorstring.nonfinite_loss()
    return result


class Plateau:
    def __init__(self, plan: TrainingPlan) -> None:
        self.plan = plan
        self.previous: float | None = None
        self.streak = 0

    def observe(self, epoch: int, loss: float) -> tuple[str, bool]:
        marker = ""
        if self.previous is not None:
            change = loss - self.previous
            if change != 0:
                marker = " (+)" if change > 0 else " (-)"
            if abs(change) <= self.plan.min_delta and epoch >= self.plan.minimum_epochs:
                self.streak += 1
            else:
                self.streak = 0
        self.previous = loss
        return marker, self.streak >= self.plan.patience


def timestamp() -> str:
    return datetime.now().strftime("%y%m%d.%H%M%S.%f")


@contextmanager
def temporary_file(directory: Path) -> Iterator[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, prefix="", suffix=".gupy.tmp", delete=False) as handle:
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def publish_exclusive(staged: Path, destination: Path) -> None:
    try:
        os.link(staged, destination)
        return
    except OSError as error:
        if error.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.EPERM, errno.EXDEV):
            raise
    destination.touch(exist_ok=False)
    try:
        staged.replace(destination)
    except OSError:
        destination.unlink()
        raise


def publish_backup(source: Path, directory: Path, name: str, epoch: int, loss: float) -> Path:
    with temporary_file(directory) as copy:
        shutil.copyfile(source, copy)
        precision = 12
        while True:
            destination = directory / f"{name}_{epoch}_{loss:.{precision}e}.gupy"
            try:
                publish_exclusive(copy, destination)
                return destination
            except FileExistsError:
                precision += 1


@contextmanager
def locked_log(path: Path) -> Iterator[BinaryIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b", buffering=0) as log:
        log.seek(0)
        if os.name == "nt":
            msvcrt.locking(log.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(log, fcntl.LOCK_EX)
        try:
            log.seek(0, os.SEEK_END)
            yield log
        finally:
            if os.name == "nt":
                log.seek(0)
                msvcrt.locking(log.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(log, fcntl.LOCK_UN)


def checkpoint_coins(coins: Combination) -> Combination | str:
    max_long1_bits = 255 * 8 - 1
    pending = list(coins)
    while pending:
        value = pending.pop()
        if isinstance(value, int) and value.bit_length() > max_long1_bits:
            return json.dumps(coins, allow_nan=False)
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return coins


def clean(text: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", " ", text).strip()


def columns(stream: TextIO) -> int:
    if not stream.isatty():
        return 80
    try:
        width = os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        width = 0
    return max(1, (width or shutil.get_terminal_size((80, 24)).columns) - 1)


def printable(stream: TextIO, text: str) -> str:
    encoding = stream.encoding or "utf-8"
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        replacements = str.maketrans({"◆": "*", "◇": ".", "◈": "|", "·": "-", "✓": "+", "─": "-"})
        return text.translate(replacements).encode(encoding, "replace").decode(encoding)
    return text


def supports_ansi(stream: TextIO) -> bool:
    if not stream.isatty() or os.environ.get("TERM") == "dumb" or "NO_COLOR" in os.environ:
        return False
    if os.name == "nt":
        try:
            handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
            mode = ctypes.c_ulong()
            kernel = ctypes.windll.kernel32
            if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
                return False
            virtual_terminal = 0x0004
            if not mode.value & virtual_terminal:
                return bool(kernel.SetConsoleMode(handle, mode.value | virtual_terminal))
        except (AttributeError, OSError, ValueError):
            return False
    return True


class Terminal:
    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.ansi = supports_ansi(stream)
        if (
            os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit")
            or "WT_SESSION" in os.environ
        ):
            self.mint, self.pink = "38;2;133;226;185", "38;2;231;178;242"
        elif "256color" in os.environ.get("TERM", ""):
            self.mint, self.pink = "38;5;121", "38;5;225"
        else:
            self.mint, self.pink = "92", "95"

    def paint(self, text: str, code: str) -> str:
        if self.ansi and text:
            return f"\x1b[{code}m{text}\x1b[0m"
        return text

    def write(self, text: str) -> None:
        self.stream.write(printable(self.stream, text))
        self.stream.flush()

    def paragraph(self, text: str, code: str) -> str:
        return self.paint(textwrap.fill(clean(text), columns(self.stream)), code)


def failure(message: str, hint: str = "") -> None:
    term = Terminal(sys.stderr)
    lines = [
        term.paragraph("Oops, something went wrong.", "1;91"),
        term.paragraph(message, "2;3;31"),
    ]
    if hint:
        lines.append(term.paragraph(f"(?) {hint}", "3;91"))
    term.write("\n".join(lines) + "\n")


def done(path: Path, detail: str = "") -> None:
    term = Terminal(sys.stdout)
    width = columns(sys.stdout)
    message = f"Saved {clean(path.name)}."
    title = term.paint("✓ Done", f"1;{term.mint}")
    gap = "  " if len(message) + 8 <= width else "\n"
    line = title + gap + term.paragraph(message, "3")
    if detail:
        gap = " " if len(message) + len(detail) + 9 <= width else "\n"
        line += gap + term.paragraph(detail, "3")
    term.write(line + "\n")


def checkpoints(total: int) -> tuple[int, ...]:
    return tuple(sorted({(total * part + 3) // 4 for part in range(1, 5)}))


def goal_label(disk: Disk) -> str:
    goal = recommended_examples(disk)
    if disk.coin_count < 64:
        return str(goal)
    return f"{goal // disk.count} x {sector_count(disk)}"


def capacity_line(term: Terminal, count: int, disk: Disk, width: int) -> str:
    goal = recommended_examples(disk)
    target = goal_label(disk)
    label = "Dataset   " if width >= 40 else ""
    first, last = (str(count), target) if count < goal else (target, str(count))
    start, middle, end = "| 0 | ", f" | {first} | " if count != goal else "", f" | {last} |"
    size = width - len(label + start + middle + end)
    if size < 4:
        return term.paint(textwrap.fill(f"{label}{count} / {target}", width), "1")
    split = size
    if middle:
        low, high = sorted((count, goal))
        split = min(size - 1, max(int(low > 0), (size * low + high // 2) // high))
    color = term.mint if count >= goal else term.pink
    filled = term.paint("◆" * split, color)
    rest = (
        term.paint("◆" * (size - split), "1;" + term.mint)
        if count > goal
        else term.paint("◇" * (size - split), "2")
    )
    return (
        term.paint(label, "3")
        + term.paint(start, "2")
        + filled
        + term.paint(middle, "1;" + color)
        + rest
        + term.paint(end, "1;" + (term.mint if count >= goal else "39"))
    )


def checkpoint_positions(epochs: list[int], total: int, width: int) -> list[int]:
    positions: list[int] = []
    left = 0
    for i, epoch in enumerate(epochs):
        right = width - len(epochs) + i
        position = min(right, max(left, (width * epoch - 1) // total))
        positions.append(position)
        left = position + 1
    return positions


class TrainingDisplay:
    def __init__(self, stream: TextIO) -> None:
        self.term = Terminal(stream)
        self.live = stream.isatty() and os.environ.get("TERM") != "dumb"
        self.total = 0
        self.epoch = 0
        self.saved: dict[int, tuple[float, str]] = {}
        self.previous: list[str] = []

    def start(self, name: str, rows: TrainingRows, disk: Disk, total: int) -> None:
        self.total = total
        prompts = f"{rows.distinct} prompt" + ("s" if rows.distinct != 1 else "")
        if rows.distinct != len(rows):
            prompts = f"{rows.distinct} unique of {len(rows)} prompts"
        sectors = f"{rows.covered}/{sector_count(disk)} sectors"
        width = min(76, columns(self.term.stream))
        items = [
            clean(name),
            prompts,
            f"{goal_label(disk)} recommended",
            sectors,
            f"{total} epochs",
        ]
        heading: list[str] = []
        for item in items:
            if heading and len(heading[-1]) + 5 + len(item) <= width:
                heading[-1] += "  ·  " + item
            else:
                heading.extend(textwrap.wrap(item, width))
        capacity = capacity_line(self.term, rows.distinct, disk, width)
        self.term.write(self.term.paint("\n".join(heading), "1") + "\n" + capacity + "\n")
        self.update(0)

    def record(self, epoch: int, loss: float, marker: str) -> None:
        self.saved[epoch] = loss, marker

    def bar(self, width: int, finished: bool) -> str:
        term = self.term
        total = self.epoch if finished else self.total
        percent = 100 if finished else min(99, 100 * self.epoch // total)
        color = term.mint if finished else term.pink
        label = "Training  " if width >= 40 else ""
        suffix = f" | {percent:3}% |"
        size = width - len(label + "| " + suffix)
        if size < max(4, len(self.saved)):
            return term.paint(f"{percent}%", "1;" + color)
        filled = size * self.epoch // total
        parts = [term.paint(label, "3"), "| "]
        left = 0
        for position in checkpoint_positions(sorted(self.saved), total, size):
            parts.append(term.paint("◆" * (position - left), color))
            parts.append(term.paint("◈", "1;" + term.mint))
            left = position + 1
        filled = max(left, filled)
        parts.append(term.paint("◆" * (filled - left), color))
        parts.append(term.paint("◇" * (size - filled), "2"))
        parts.append(term.paint(suffix, "1;" + color))
        return "".join(parts)

    def losses(self, width: int) -> list[str]:
        lines: list[str] = []
        digits = len(str(self.total))
        for epoch, (loss, marker) in sorted(self.saved.items()):
            prefix = "Saved     " if not lines else " " * 10
            label = self.term.paint(prefix, "3") if width >= 40 else ""
            trend = self.term.paint(marker, "93" if marker == " (+)" else self.term.mint)
            value = f"{loss:.8f}" if width >= 20 + digits else f"{loss:.3g}"
            lines.append(f"{label}| {epoch:{digits}d} | {value}{trend}")
        return lines

    def update(self, epoch: int, *, finished: bool = False) -> None:
        self.epoch = epoch
        if not self.live and not finished:
            return
        width = min(76, columns(self.term.stream))
        lines = [self.bar(width, finished)]
        if finished or (self.term.ansi and width >= 40):
            lines.extend(self.losses(width))
        if self.previous == lines and not finished:
            return
        move = ""
        if self.previous:
            move = "\r"
            if len(self.previous) > 1:
                move += f"\x1b[{len(self.previous) - 1}A"
            if self.term.ansi:
                move += "\x1b[J"
        self.term.write(move + "\n".join(lines) + ("\n" if finished else ""))
        self.previous = [] if finished else lines

    def interrupt(self) -> None:
        if self.previous:
            self.term.write("\n")
            self.previous = []


@dataclass(frozen=True)
class TrainingResult:
    model: GupyNetwork
    epoch: int
    loss: float
    lines: list[str]
    marker: str = ""
    digits: int = 1


def snapshot(model: GupyNetwork) -> dict[str, torch.Tensor]:
    return {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}


def save_weights(path: Path, disk: Disk, model: GupyNetwork) -> None:
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"coins": checkpoint_coins(disk.coins), "state_dict": state}, path)


def append_log(log: BinaryIO, lines: list[str]) -> None:
    record = ("\n".join(lines) + "\n").encode("utf-8")
    start = log.tell()
    try:
        if log.write(record) != len(record):
            raise errorstring.incomplete_log()
    except BaseException:
        log.truncate(start)
        raise


@dataclass(frozen=True)
class Journal:
    path: Path
    log: BinaryIO

    @property
    def name(self) -> str:
        return self.path.stem

    def checkpoint(
        self,
        staged: Path,
        epoch: int,
        loss: float,
        destination: Path | None = None,
        *,
        digits: int = 1,
    ) -> None:
        folder = self.path.parent
        root = folder.parent if folder.name == self.name else folder
        directory = root / "Backup" / self.name
        backup = publish_backup(staged, directory, self.name, epoch, loss)
        start = self.log.tell()
        kind = "Best" if destination is not None else "Checkpoint"
        lines = [f"{epoch:{digits}d}@{timestamp()}: | {kind}  {clean(backup.name)}"]
        if destination is not None:
            lines.append("-" * 69)
        try:
            append_log(self.log, lines)
            if destination is not None:
                staged.replace(destination)
        except BaseException:
            try:
                self.log.truncate(start)
            finally:
                backup.unlink(missing_ok=True)
            raise


@contextmanager
def journal_for(path: Path) -> Iterator[Journal]:
    checkpoint = path.with_suffix("") if path.name.lower().endswith(".gupy.tmp") else path
    with locked_log(checkpoint.with_suffix(".log")) as log:
        yield Journal(checkpoint, log)


def write_checkpoint(
    path: Path, disk: Disk, model: GupyNetwork, run: TrainingResult | None = None
) -> None:
    with temporary_file(path.parent) as staged:
        save_weights(staged, disk, model)
        if run is None:
            staged.replace(path)
        else:
            with journal_for(path) as journal:
                start = journal.log.tell()
                try:
                    append_log(journal.log, run.lines)
                    journal.checkpoint(staged, run.epoch, run.loss, path, digits=run.digits)
                except BaseException:
                    journal.log.truncate(start)
                    raise


def fit(
    disk: Disk,
    samples: Samples,
    options: TrainingOptions,
    device: Device,
    journal: Journal | None = None,
    display: TrainingDisplay | None = None,
) -> TrainingResult:
    plan = TrainingPlan.for_disk(disk, len(samples), options)
    rows = prepare_rows(disk, samples)
    train = DataLoader(rows, batch_size=plan.batch_size, shuffle=True, collate_fn=collate)
    measure = DataLoader(rows, batch_size=plan.batch_size, collate_fn=collate)
    try:
        model = GupyNetwork(disk.coins).to(device)
    except (RuntimeError, ValueError, AssertionError) as error:
        raise errorstring.device(str(device)) from error
    optimizer = torch.optim.Adam(model.parameters(), lr=plan.learning_rate)
    schedule = None
    if options.learning_rate is None:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=plan.epochs, eta_min=plan.learning_rate * 0.1
        )
    plateau = Plateau(plan)
    best_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_marker = ""
    digits = len(str(plan.epochs))
    lines: list[str] = []
    milestones = checkpoints(plan.epochs)
    if journal is not None:
        append_log(
            journal.log,
            [
                f"{clean(journal.name)}  |  {timestamp()}  |  {len(samples)} prompts  |  {sector_count(disk)} sectors  |  {plan.epochs} epochs"
            ],
        )
    if options.progress and journal is None and display is None:
        display = TrainingDisplay(sys.stdout)
    if display is not None:
        display.start("Gupy" if journal is None else journal.name, rows, disk, plan.epochs)
    for epoch in range(1, plan.epochs + 1):
        train_epoch(model, train, optimizer, device)
        loss = measure_loss(model, measure, device)
        if schedule is not None:
            schedule.step()
        marker, stop = plateau.observe(epoch, loss)
        finished = stop or epoch == plan.epochs
        line = f"{epoch:{digits}d}@{timestamp()}: {loss:.12f}{marker}"
        lines.append(line)
        if loss < best_loss:
            best_epoch, best_loss, best_marker = epoch, loss, marker
            best_state = snapshot(model)
        if journal is not None:
            append_log(journal.log, [line])
            if epoch in milestones and not finished:
                with temporary_file(journal.path.parent) as staged:
                    save_weights(staged, disk, model)
                    journal.checkpoint(staged, epoch, loss, digits=digits)
                if display is not None:
                    display.record(epoch, loss, marker)
        if display is not None:
            display.update(epoch, finished=finished and journal is None)
        if stop:
            break
    if best_state is None:
        raise errorstring.missing_snapshot()
    model.load_state_dict(best_state)
    return TrainingResult(model.eval(), best_epoch, best_loss, lines, best_marker, digits)


def train_to(
    path: Path,
    disk: Disk,
    samples: Samples,
    options: TrainingOptions,
    device: Device,
) -> GupyNetwork:
    display = TrainingDisplay(sys.stdout) if options.progress else None
    with journal_for(path) as journal:
        start = journal.log.tell()
        try:
            run = fit(disk, samples, options, device, journal, display)
            with temporary_file(path.parent) as staged:
                save_weights(staged, disk, run.model)
                journal.checkpoint(staged, run.epoch, run.loss, path, digits=run.digits)
        except BaseException:
            if journal.log.tell() > start:
                append_log(
                    journal.log,
                    [f"{timestamp()}  |  Stopped before saving {clean(path.name)}", "-" * 69],
                )
            if display is not None:
                display.interrupt()
            raise
    if display is not None:
        display.record(run.epoch, run.loss, run.marker)
        display.update(len(run.lines), finished=True)
        done(path, f"Best loss {run.loss:.8f} at epoch {run.epoch}.")
    return run.model


class TrainingParser(argparse.ArgumentParser):
    def format_help(self) -> str:
        term = Terminal(sys.stdout)
        width = columns(sys.stdout)
        lines = [
            term.paint("Gupy", "1;" + term.mint),
            term.paragraph(self.description or "", "3"),
            "",
            term.paint("Settings", "1"),
        ]
        for action in self._actions:
            flag = ", ".join(action.option_strings)
            detail = action.help or ""
            if action.dest == "help":
                detail = "Show this guide."
            if width >= 50:
                lines.extend(
                    textwrap.wrap(
                        detail, width, initial_indent=f"  {flag:18}", subsequent_indent=" " * 20
                    )
                )
            else:
                lines.extend(textwrap.wrap(flag, width))
                lines.extend(textwrap.wrap(detail, width))
        lines.extend(
            [
                "",
                term.paint("Try it", "1"),
                term.paragraph(f"python {self.prog}", term.mint),
                term.paragraph(f"python {self.prog} --epochs 60", term.mint),
            ]
        )
        return printable(sys.stdout, "\n".join(lines) + "\n")

    def error(self, message: str) -> NoReturn:
        hint = ""
        if message.startswith("unrecognized arguments:"):
            extra = message.partition(":")[2].strip()
            message = f"Gupy doesn't recognize {extra!r}."
            hint = "Check the spelling and remove any extra arguments."
        elif message.startswith("argument "):
            option = message.partition(":")[0].removeprefix("argument ")
            if option in ("--epochs", "--batch-size", "--patience"):
                message = f"Give {option} a whole number above zero."
            elif option in ("--learning-rate", "--min-delta"):
                message = f"Give {option} a number."
            elif option == "--quiet":
                message = "The quiet option doesn't need a value."
            else:
                message = f"Give {option} a value."
        failure(message, hint)
        self.exit(2)


def script_options(script: Path, description: str) -> argparse.Namespace:
    parser = TrainingParser(
        prog=f"{script.stem}/{script.name}",
        description=f"{script.stem} · {description}",
        allow_abbrev=False,
    )
    parser.add_argument("--epochs", type=int, help="Maximum number of passes over the prompts.")
    parser.add_argument("--batch-size", type=int, help="Prompts to process together.")
    parser.add_argument("--learning-rate", type=float, help="Step size for the optimizer.")
    parser.add_argument("--patience", type=int, help="How long to wait when the loss levels off.")
    parser.add_argument("--min-delta", type=float, help="Changes up to this size count as flat.")
    parser.add_argument("--device", default="cpu", help="Where to train, for example cpu or cuda.")
    parser.add_argument(
        "--quiet", dest="progress", action="store_false", help="Hide the training display."
    )
    return parser.parse_args()

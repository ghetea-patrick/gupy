import json
import math
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import torch
from normie import chatbot
from torch import nn
from torch.nn import functional as F

Scalar: TypeAlias = str | int | float | bool | None
CoinInput: TypeAlias = Scalar | Sequence["CoinInput"] | Mapping[str, "CoinInput"]
Coin: TypeAlias = Scalar | list["Coin"] | dict[str, "Coin"]
Combination: TypeAlias = tuple[Coin, ...]
Prompts: TypeAlias = str | list[str] | tuple[str, ...]
Angles: TypeAlias = float | list[float] | tuple[float, ...]
Device: TypeAlias = str | torch.device


@dataclass(frozen=True)
class errorstring:
    @staticmethod
    def coins_type() -> TypeError:
        return TypeError("Put the coins in an ordered list or tuple.")

    @staticmethod
    def coin_type() -> TypeError:
        return TypeError("Use JSON values for coins. Tuples turn into arrays.")

    @staticmethod
    def coin_value() -> ValueError:
        return ValueError("Check your coins for circular references and nonfinite numbers.")

    @staticmethod
    def duplicate_key(key: str) -> ValueError:
        return ValueError(f"Duplicate JSON key {key!r}. Keep just one copy.")

    @staticmethod
    def duplicate_coins() -> ValueError:
        return ValueError("Each coin needs to be unique. Check the list for repeats.")

    @staticmethod
    def combo_type() -> TypeError:
        return TypeError("Put each combination in a list or tuple. Use () for no matches.")

    @staticmethod
    def combo_size() -> ValueError:
        return ValueError("This combination has more entries than the disk has coins.")

    @staticmethod
    def unknown_coin(coin: object) -> ValueError:
        return ValueError(
            f"Unknown coin {coin!r}. Check its value and type against the declared coins."
        )

    @staticmethod
    def repeated_coin(combo: object) -> ValueError:
        return ValueError(f"Repeated coin in {combo!r}. Include each coin only once.")

    @staticmethod
    def sector_index() -> ValueError:
        return ValueError("Choose a sector index inside this disk, starting at zero.")

    @staticmethod
    def angle_range() -> ValueError:
        return ValueError("Use an angle from 0 degrees up to, but excluding, 360.")

    @staticmethod
    def normalized_string() -> TypeError:
        return TypeError("Check normie.chatbot. A single prompt needs to produce a string.")

    @staticmethod
    def normalized_batch() -> TypeError:
        return TypeError("Check normie.chatbot. Each input needs one string back.")

    @staticmethod
    def prompt_type() -> TypeError:
        return TypeError("Pass a string, a list of strings, or a tuple of strings.")

    @staticmethod
    def invalid_prediction() -> FloatingPointError:
        return FloatingPointError("The model produced an invalid angle. Try another checkpoint.")

    @staticmethod
    def empty_checkpoint(path: Path) -> ValueError:
        return ValueError(f"{path.name} is empty. Train it first or open a saved backup.")

    @staticmethod
    def checkpoint_format(path: Path) -> ValueError:
        return ValueError(f"Can't read {path.name} as a Gupy checkpoint. Try a complete backup.")

    @staticmethod
    def disk_weights() -> ValueError:
        return ValueError("The weights don't match the coins in this checkpoint.")

    @staticmethod
    def invalid_weight(name: str) -> ValueError:
        return ValueError(f"Can't use the weights for {name}. Try another checkpoint.")


def unique_object(pairs: list[tuple[str, Coin]]) -> dict[str, Coin]:
    result: dict[str, Coin] = {}
    for key, value in pairs:
        if key in result:
            raise errorstring.duplicate_key(key)
        result[key] = value
    return result


def encode_coin(value: CoinInput) -> str:
    try:
        return json.dumps(value, allow_nan=False)
    except TypeError as error:
        raise errorstring.coin_type() from error
    except (ValueError, RecursionError) as error:
        raise errorstring.coin_value() from error


def coin_key(encoded: str) -> str:
    def unsigned_zero(number: str) -> float:
        value = float(number)
        return 0.0 if value == 0.0 else value

    value = json.loads(encoded, object_pairs_hook=unique_object, parse_float=unsigned_zero)
    return json.dumps(value, sort_keys=True, allow_nan=False)


class Disk:
    def __init__(self, coins: Sequence[CoinInput]) -> None:
        if not isinstance(coins, (tuple, list)):
            raise errorstring.coins_type()
        self._encoded = tuple(encode_coin(coin) for coin in coins)
        self._positions = {coin_key(coin): i for i, coin in enumerate(self._encoded)}
        if len(self._positions) != self.coin_count:
            raise errorstring.duplicate_coins()
        self.count = 1 << self.coin_count
        self.width = math.ldexp(360.0, -self.coin_count)

    @property
    def coins(self) -> Combination:
        return tuple(json.loads(coin) for coin in self._encoded)

    @property
    def coin_count(self) -> int:
        return len(self._encoded)

    def rank(self, combo: Sequence[CoinInput]) -> int:
        if not isinstance(combo, (tuple, list)):
            raise errorstring.combo_type()
        n = self.coin_count
        if len(combo) > n:
            raise errorstring.combo_size()
        positions: list[int] = []
        for coin in combo:
            position = self._positions.get(coin_key(encode_coin(coin)))
            if position is None:
                raise errorstring.unknown_coin(coin)
            positions.append(position)
        if len(set(positions)) != len(positions):
            raise errorstring.repeated_coin(combo)
        positions.sort()
        k = len(positions)
        rank = sum(math.comb(n, size) for size in range(k))
        start = 0
        for offset, position in enumerate(positions):
            remaining = k - offset
            rank += math.comb(n - start, remaining) - math.comb(n - position, remaining)
            start = position + 1
        return rank

    def combination(self, index: int) -> Combination:
        if type(index) is not int or not 0 <= index < self.count:
            raise errorstring.sector_index()
        n = self.coin_count
        k = 0
        while index >= (block := math.comb(n, k)):
            index -= block
            k += 1
        chosen: list[Coin] = []
        for position, coin in enumerate(self._encoded):
            if k == 0:
                break
            block = math.comb(n - position - 1, k - 1)
            if index < block:
                chosen.append(json.loads(coin))
                k -= 1
            else:
                index -= block
        return tuple(chosen)

    def sector(self, angle: float) -> int:
        if not isinstance(angle, (int, float)) or isinstance(angle, bool) or not 0 <= angle < 360:
            raise errorstring.angle_range()
        numerator, denominator = angle.as_integer_ratio()
        return numerator * self.count // (360 * denominator)

    def lookup(self, angle: float) -> Combination:
        return self.combination(self.sector(angle))

    def center(self, index: int) -> float:
        if type(index) is not int or not 0 <= index < self.count:
            raise errorstring.sector_index()
        angle = (2 * index + 1) * 180 / self.count
        return min(angle, math.nextafter(360.0, 0.0))


def normalized(raw_prompt: Prompts) -> Prompts:
    prompt = chatbot(raw_prompt)
    if isinstance(raw_prompt, str):
        if not isinstance(prompt, str):
            raise errorstring.normalized_string()
    elif (
        not isinstance(prompt, (list, tuple))
        or len(prompt) != len(raw_prompt)
        or any(not isinstance(item, str) for item in prompt)
    ):
        raise errorstring.normalized_batch()
    return prompt


def characters(text: str) -> torch.Tensor:
    return torch.tensor([ord(char) + 1 for char in text], dtype=torch.long)


def pad_characters(rows: list[torch.Tensor]) -> torch.Tensor:
    if all(row.numel() == 0 for row in rows):
        return torch.zeros(len(rows), 1, dtype=torch.long)
    return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)


class GupyNetwork(nn.Module):
    def __init__(self, coins: Sequence[CoinInput]) -> None:
        super().__init__()
        capacity = 1 + len(coins).bit_length()
        width = 8 * capacity
        self.low = nn.Embedding(256, width)
        self.middle = nn.Embedding(256, width)
        self.high = nn.Embedding(17, width)
        self.filters = nn.ModuleList(
            nn.Conv1d(width, width, size, padding=size // 2) for size in (1, 3, 5)
        )
        self.features = nn.Sequential(nn.Linear(width * len(self.filters), width), nn.GELU())
        self.direction = nn.Linear(width, 1, dtype=torch.float64)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        valid = encoded.ne(0).unsqueeze(1)
        code = (encoded - 1).clamp_min(0)
        embedded = (
            self.low(code % 256) + self.middle((code // 256) % 256) + self.high(code // 65536)
        )
        features = embedded.transpose(1, 2).masked_fill(~valid, 0.0)
        pooled: list[torch.Tensor] = []
        for layer in self.filters:
            response = F.relu(layer(features)).masked_fill(~valid, 0.0)
            pooled.append(response.amax(dim=2))
        hidden = self.features(torch.cat(pooled, dim=1))
        turns = self.direction(hidden.double()).squeeze(-1)
        return (turns.remainder(1.0) * 360.0).clamp_max(math.nextafter(360.0, 0.0))


@torch.inference_mode()
def predict_angles(model: GupyNetwork, raw_prompt: Prompts) -> Angles:
    if not isinstance(raw_prompt, str) and (
        not isinstance(raw_prompt, (list, tuple))
        or any(not isinstance(text, str) for text in raw_prompt)
    ):
        raise errorstring.prompt_type()
    prompts = normalized(raw_prompt)
    texts = [prompts] if isinstance(prompts, str) else prompts
    device = next(model.parameters()).device
    angles: list[float] = []
    for start in range(0, len(texts), 32):
        rows = [characters(text) for text in texts[start : start + 32]]
        angles.extend(model(pad_characters(rows).to(device)).tolist())
    if not all(math.isfinite(angle) and 0 <= angle < 360 for angle in angles):
        raise errorstring.invalid_prediction()
    if isinstance(raw_prompt, str):
        return angles[0]
    return tuple(angles) if isinstance(raw_prompt, tuple) else angles


def read_checkpoint(path: str | Path, device: Device) -> tuple[Disk, GupyNetwork]:
    path = Path(path)
    if path.stat().st_size == 0:
        raise errorstring.empty_checkpoint(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (
        pickle.UnpicklingError,
        EOFError,
        IndexError,
        RuntimeError,
        ValueError,
        KeyError,
    ) as error:
        raise errorstring.checkpoint_format(path) from error
    if not isinstance(payload, dict) or set(payload) != {"coins", "state_dict"}:
        raise errorstring.checkpoint_format(path)
    coins = payload["coins"]
    if isinstance(coins, str):
        coins = json.loads(coins, object_pairs_hook=unique_object)
    disk = Disk(coins)
    model = GupyNetwork(disk.coins)
    weights = payload["state_dict"]
    expected = model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        raise errorstring.disk_weights()
    for name, reference in expected.items():
        value = weights[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != reference.shape
            or value.dtype != reference.dtype
            or value.layout != torch.strided
            or value.is_meta
            or not value.isfinite().all()
        ):
            raise errorstring.invalid_weight(name)
    model.load_state_dict(weights)
    return disk, model.to(device).eval()

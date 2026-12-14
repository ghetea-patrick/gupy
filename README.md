# Gupy

**Tuna, salmon, or both? “Both” gets its own slice.**

Gupy is a small Python library for finding several topics in one piece of text. Give it a set of labels and a few ways people ask for each combination. A character-level PyTorch model learns to point to one angle on a disk. The slice it lands in tells you which labels go together.

Gupy calls a label a *coin*. Gin, the sushi example, has four of them. That gives it room for sixteen possible orders, including “Just the check, please.”

[Get started](#get-started) · [A quick example](#a-quick-example) · [Build your own disk](#build-your-own-disk) · [Use a JSON file](#use-a-json-file) · [The nine presets](#the-nine-presets) · [Read a training run](#read-a-training-run) · [Reference](#reference) · [How the disk works](#how-the-disk-works) · [Good to know](#good-to-know)

## Get started

Use Python 3.12 or newer for the setup below. Open a terminal in the folder containing `gupy.py`, `guru.py` and `dojo.py`. Install PyTorch and Normie in that same Python environment.

```sh
python -m pip install torch wowland-normie
```

The distribution is called `wowland-normie`. Gupy imports `chatbot` from `normie` and uses it for both training and prediction. You can hand Gupy the original text.

> [!IMPORTANT]
> The nine presets ship with examples and empty weight files. Train the one you want before you use it. You can leave the other eight alone.

Start with Gin.

```sh
python Gin/Gin.py
```

When you see **✓ Done**, open Python in the same folder.

## A quick example

```python
from gupy import Gin

sushi = Gin()
print(sushi("Salmon and tuna, please."))
print(sushi(["One tuna roll.", "Just the check, please."]))
```

Here’s one run.

```text
('salmon', 'tuna')
[('tuna',), ()]
```

Where did the check go? Gin knows about salmon, tuna, shrimp and eel. The bill is none of those. The empty tuple is a perfectly good answer.

You can also ask for the angle behind a prediction.

```python
print(sushi.angle("Salmon and tuna, please."))
```

The exact number can change between runs. Two angles in the same sector give you the same order.

## Build your own disk

Suppose you run a coffee stand. Every order starts with coffee, so all you need to keep track of is milk and ice.

```python
from gupy import Gupy

coffee = Gupy()
_ = coffee << ("milk", "ice")
_ = coffee << {
    (): ["Black coffee.", "A plain espresso.", "Hot and black, please."],
    ("milk",): ["Coffee with milk.", "A hot latte.", "Add a splash of milk."],
    ("ice",): ["Iced black coffee.", "An espresso over ice.", "Black with ice."],
    ("milk", "ice"): ["An iced latte.", "Milk and ice, please.", "Iced coffee with milk."],
}
_ = coffee >> "coffee"

print(coffee("An iced latte."))
```

Read the arrows from the model’s point of view. **`<<` brings something in. `>>` writes something out.** Both return the same model. The `_ =` just gives that return value somewhere to go.

The first line with `<<` sets the coins and their order. The second adds examples. The first `>>` trains the model and saves the best weights to `coffee.gupy`. You can use the trained model immediately.

To pick up the same model tomorrow, load its checkpoint.

```python
from gupy import Gupy

coffee = Gupy() << "coffee.gupy"
print(coffee.coins)
print(coffee(("Black coffee.", "Coffee with milk.")))
```

> [!TIP]
> Keep the comma in `("milk",)`. Without it, Python sees a string. Python has fairly strong opinions about what makes a tuple.

## Use a JSON file

For a longer menu, put the examples in a file. Here’s the coffee stand again. Save this as `coffee.json` in UTF-8.

```json
{
  "Coins": ["milk", "ice"],
  "Combo": [
    [[], ["Black coffee.", "A plain espresso.", "Hot and black, please."]],
    [["milk"], ["Coffee with milk.", "A hot latte.", "Add a splash of milk."]],
    [["ice"], ["Iced black coffee.", "An espresso over ice.", "Black with ice."]],
    [["milk", "ice"], ["An iced latte.", "Milk and ice, please.", "Iced coffee with milk."]]
  ]
}
```

Each row pairs a combination with one prompt or a list of prompts. Use `[]` for the empty combination. You can repeat a combination across rows.

```python
from pathlib import Path
from gupy import Gupy

coffee = Gupy()
_ = coffee << Path("coffee.json")
_ = coffee >> "counter.gupy"
```

That’s the same pattern the nine training scripts use. The scripts also read your command-line options and locate the files beside each script, so you can run them from another directory.

## The nine presets

Each preset has four coins, sixteen sectors and 64 ASCII prompts. Every combination gets four examples, including the empty one. That makes 576 prompts across the nine datasets.

| Preset | What it picks out | Coins in disk order |
| --- | --- | --- |
| [Kin](Kin/Kin.py) | Stops on a Tokyo itinerary | `shibuya`, `asakusa`, `ueno`, `shinjuku` |
| [Gin](Gin/Gin.py) | A sushi order | `salmon`, `tuna`, `shrimp`, `eel` |
| [Ryukin](Ryukin/Ryukin.py) | What a subway rider needs help with | `ticket`, `route`, `transfer`, `exit` |
| [Wakin](Wakin/Wakin.py) | Sights on an Osaka day trip | `castle`, `aquarium`, `market`, `tower` |
| [Demekin](Demekin/Demekin.py) | Ingredients for a Japanese meal | `rice`, `egg`, `chicken`, `onion` |
| [Kohaku](Kohaku/Kohaku.py) | The details of a cafe order | `matcha`, `coffee`, `milk`, `ice` |
| [Tancho](Tancho/Tancho.py) | A convenience store shopping list | `onigiri`, `bento`, `water`, `umbrella` |
| [Yamabuki](Yamabuki/Yamabuki.py) | Hotel guest requests | `towels`, `wifi`, `luggage`, `breakfast` |
| [Ponyo](Ponyo/Ponyo.py) | Plans for a summer festival | `fireworks`, `games`, `music`, `food` |

To try another preset, use its name in both places. For example, run `python Kohaku/Kohaku.py`, then use `from gupy import Kohaku` and `cafe = Kohaku()`.

## Read a training run

The first bar tells you about the dataset. The second follows training. Here’s a shortened view of a run with eight distinct prompts and a recommendation of 64.

```text
Dataset   | 0 | ◆◆◆ | 8 | ◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇ | 64 |
Training  | ◆◆◆◆◆◆◆◈◆◆◆◆◆◆◆◈◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇◇ |  50% |
Saved     |  25 | 0.16894327 (-)
          |  50 | 0.04157329 (-)
```

- **◆** shows the prompts you have or the training already completed.
- **◇** shows the gap to the recommendation or the training still ahead.
- **◈** marks a saved epoch. Each marked epoch has a loss row underneath.

Pass the recommendation and the dataset bar grows to fit your actual count. The recommendation stays marked along the way. Check the sector count too. Sixty-four ways to order tuna still cover just one sector.

A `(+)` means the loss rose since the previous epoch. A `(-)` means it fell. The first epoch and unchanged losses have no sign. The log records every epoch, including the ones between saves.

For Gin, the files end up here.

| Path | What you’ll find |
| --- | --- |
| [`Gin/Gin.json`](Gin/Gin.json) | The coins and training prompts |
| `Gin/Gin.gupy` | Weights from the lowest-loss epoch in the run |
| `Gin/Gin.log` | Epochs, timestamps, losses and checkpoint names |
| `Backup/Gin/` | Saved snapshots you can load separately |

Training can finish early when the loss levels off. The best epoch can come before the last one. Gin loads the best one.

## Reference

### Work with a model

| Expression | What happens |
| --- | --- |
| `model = Gupy()` | Start a new model on the CPU. |
| `model << ("milk", "ice")` | Start a fresh disk in the given coin order. |
| `model << examples` | Add a mapping or list of combination and prompt pairs. |
| `model << "coffee.json"` | Replace the disk and examples with the file’s contents. |
| `model >> "coffee"` | Train and save, or export the model if it already has weights. |
| `model << "coffee.gupy"` | Load the coins and weights from a checkpoint. |
| `model.coins` | Read the ordered coins, or `None` before a disk is set. |
| `model(text)` | Get the combination for a prompt. |
| `model.angle(text)` | Get the predicted angle in degrees. |

File operations accept strings and `pathlib.Path` objects. Both `.gupy` and `.gupy.tmp` work for complete checkpoints.

### Send a batch

| Input | `model(...)` returns | `model.angle(...)` returns |
| --- | --- | --- |
| One string | One tuple of coins | One float |
| List of strings | List of tuples | List of floats |
| Tuple of strings | Tuple of tuples | Tuple of floats |

The outer container keeps the input order. Inside each result, coins follow disk order. Asking for “ice and milk” can give you `("milk", "ice")`.

### Adjust training

Run `python Gin/Gin.py --help` for the command guide. All nine scripts accept the same options.

| Python argument | Script option | What it controls |
| --- | --- | --- |
| `epochs` | `--epochs` | Maximum passes over the dataset. A four-coin disk needs at least 12. |
| `batch_size` | `--batch-size` | Prompts in each training batch |
| `learning_rate` | `--learning-rate` | Optimizer step size. Leave it out for the automatic schedule. |
| `patience` | `--patience` | Consecutive small changes before early stopping |
| `min_delta` | `--min-delta` | Largest absolute loss change that counts as flat |
| `device` | `--device` | Where to run the model. Defaults to `cpu`. |
| `progress=False` | `--quiet` | Hide the display while keeping the log and checkpoints |

Set `NO_COLOR` to turn off ANSI styling. Redirected output gets a static summary.

## How the disk works

With *n* coins, Gupy divides 360° into 2ⁿ equal sectors. It starts with the empty combination, then lists combinations by size and by the order of the coins. Here’s the whole coffee stand.

| Angle | Center | Combination |
| --- | --- | --- |
| 0° ≤ angle < 90° | 45° | `()` |
| 90° ≤ angle < 180° | 135° | `("milk",)` |
| 180° ≤ angle < 270° | 225° | `("ice",)` |
| 270° ≤ angle < 360° | 315° | `("milk", "ice")` |

The model reads normalized characters and predicts one angle. Training measures the shortest distance around the circle to the correct sector’s center, divides by 180°, squares the result and averages it across the batch. That’s why 359° and 1° are only two degrees apart.

A boundary belongs to the sector that starts there. At exactly 90°, you get milk. The angle tells you where the prediction landed. It doesn’t tell you how confident the model is.

## Good to know

- Give the empty combination its own examples. Every angle lands somewhere, and an unfamiliar prompt can still land in a nonempty sector.
- Give each normalized prompt one target. If Normie turns two spellings into the same text and their combinations disagree, Gupy stops before training.
- Adding examples to a loaded model starts a fresh fit on the next save. A checkpoint holds the coins and weights. Keep the original examples if you plan to retrain.
- Every extra coin doubles the sector count and halves the width of each sector. Start with the distinctions you actually need.
- Set aside a few prompts for testing. A small training loss tells you how well the model fits the examples it saw. Tomorrow’s customers may phrase things differently.

**And give “Just the check, please” a place on the disk. Someone always asks.**

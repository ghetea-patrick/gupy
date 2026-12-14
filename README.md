# Gupy

**Tuna, salmon, or both? “Both” gets its own slice.**

Gupy is a small Python library for finding several topics in one piece of text. It calls each label a *coin* and gives every combination of coins a slice of a disk. A character-level PyTorch model reads your prompt and predicts one angle. The slice it lands in gives you the whole combination.

**All nine models come trained and ready to use.** Pick one, give it a sentence and get a tuple back. If you have your own menu in mind, you can build a disk from scratch, too.

> [!TIP]
> Want to keep up with the latest changes, release notes, news, or updates across my projects? Visit **[wowland.org](https://wowland.org)**, where I list all my projects and keep you up to date with what I'm working on.

> [!IMPORTANT]
> **Now on PyPI!** You no longer need to clone the repository, sacrifice a weekend, and manually summon the source code. Just install it:
>
> ```bash
> pip install wowland-gupy
> ```
>
> Then import it in Python using the module name, minus the `wowland-` prefix:
>
> ```python
> import gupy
> ```
>
> Remember: `wowland-gupy` is the package name; `gupy` is the import name. Two names, one project. Don't overthink it. Python already does enough of that.
>
> Happy hacking!

[Get started](#get-started) · [Meet the nine](#meet-the-nine) · [Build your own disk](#build-your-own-disk) · [Use a JSON file](#use-a-json-file) · [Training results](#training-results) · [Three runs in the terminal](#three-runs-in-the-terminal) · [A little geometry](#a-little-geometry) · [Reference](#reference) · [Good to know](#good-to-know)

## Get started

Open a terminal in the folder containing `gupy.py`, `guru.py` and `dojo.py`. Use Python 3.12 or newer and install the two dependencies in the same environment.

```sh
python -m pip install torch wowland-normie
```

Open Python in that folder. Let’s order something.

```python
from gupy import Gin

sushi = Gin()
print(sushi("Salmon and tuna, please."))
print(sushi(["One tuna roll.", "Just the check, please."]))
```

Here’s what that looks like.

```text
('salmon', 'tuna')
[('tuna',), ()]
```

Where did the check go? Gin knows about salmon, tuna, shrimp and eel. The bill is none of those. The empty tuple is a perfectly good answer.

You can also ask for the angle behind a prediction.

```python
print(sushi.angle("Salmon and tuna, please."))
```

Two angles in the same sector give you the same order. We’ll [come back to the angle](#a-little-geometry) over coffee.

> [!TIP]
> Keep each model’s folder beside `gupy.py`. Calling `Gin()` loads `Gin/Gin.gupy` for you. Gupy also calls Normie’s `chatbot()` during both training and prediction, so you can hand it the original text.

## Meet the nine

Each model has four coins and sixteen possible answers. The snippets use prompts from the included datasets. Follow a model’s **examples** link to see all 64.

| If you’re looking for… | Try |
| :--- | :--- |
| Places to go | [Kin](#kin) for Tokyo · [Wakin](#wakin) for Osaka |
| Help along the way | [Ryukin](#ryukin) for the subway · [Yamabuki](#yamabuki) for the hotel |
| Something to pick up | [Tancho](#tancho) for the convenience store · [Gin](#gin) for sushi · [Kohaku](#kohaku) for coffee |
| Plans for tonight | [Demekin](#demekin) for dinner · [Ponyo](#ponyo) for the festival |

### Kin

**Tokyo**  ·  `shibuya` · `asakusa` · `ueno` · `shinjuku`  ·  [Examples](Kin/Kin.json)

Use Kin to turn a Tokyo itinerary into a set of neighborhood filters. Handy when somebody sends you a paragraph and the map would really prefer two pins.

```python
from gupy import Kin

tokyo = Kin()
print(tokyo("Ueno and Shibuya are on my list."))
```

```text
('shibuya', 'ueno')
```

Ueno came first in the sentence. Shibuya comes first on Kin’s disk. Keep the original text if you also need the order of the stops.

### Wakin

**Osaka**  ·  `castle` · `aquarium` · `market` · `tower`  ·  [Examples](Wakin/Wakin.json)

Wakin picks out Osaka sights. Use the result to pull up the right cards in a day planner, even when lunch gets as much attention as the sightseeing.

```python
from gupy import Wakin

osaka = Wakin()
print(osaka("Castle first, Kuromon Market for lunch."))
```

```text
('castle', 'market')
```

That’s one card for the castle and one for the market. Lunch is between you and the market.

### Ryukin

**Subway help**  ·  `ticket` · `route` · `transfer` · `exit`  ·  [Examples](Ryukin/Ryukin.json)

Ryukin sorts questions at a subway help desk. One person can need both the route map and the instructions for changing trains.

```python
from gupy import Ryukin

subway = Ryukin()
print(subway("Which subway line do I take and where do I transfer?"))
```

```text
('route', 'transfer')
```

Your app can open both guides. It still needs a transit map to tell anyone which train to catch.

### Yamabuki

**Hotel requests**  ·  `towels` · `wifi` · `luggage` · `breakfast`  ·  [Examples](Yamabuki/Yamabuki.json)

Yamabuki picks up the separate requests in a guest’s message. Use it at the front desk to find the relevant hotel information in one pass.

```python
from gupy import Yamabuki

desk = Yamabuki()
print(desk("Can we leave our bags here during breakfast?"))
```

```text
('luggage', 'breakfast')
```

Bring up the luggage policy alongside the breakfast hours. Nobody has to ask twice.

### Tancho

**Convenience store lists**  ·  `onigiri` · `bento` · `water` · `umbrella`  ·  [Examples](Tancho/Tancho.json)

Tancho turns a quick message into a shopping list. It’s a good fit for a convenience store search box, especially when the weather has just changed.

```python
from gupy import Tancho

basket = Tancho()
print(basket("I need a boxed lunch and an umbrella."))
```

```text
('bento', 'umbrella')
```

“Boxed lunch” goes on the list as `bento`. The umbrella gets to keep its name.

### Gin

**Sushi orders**  ·  `salmon` · `tuna` · `shrimp` · `eel`  ·  [Examples](Gin/Gin.json)

Gin picks out the kinds of sushi in an order. Use it to narrow down a menu or tag a message for the kitchen.

```python
from gupy import Gin

sushi = Gin()
print(sushi("Two tuna rolls and one salmon nigiri."))
```

```text
('salmon', 'tuna')
```

Two tuna rolls still give you one `tuna` coin. Keep the quantities on the ticket.

### Kohaku

**Cafe orders**  ·  `matcha` · `coffee` · `milk` · `ice`  ·  [Examples](Kohaku/Kohaku.json)

Kohaku picks out drinks and extras for a cafe menu. Sometimes the most useful words in an order are the ones the customer left out.

```python
from gupy import Kohaku

cafe = Kohaku()
print(cafe("One iced latte."))
```

```text
('coffee', 'milk', 'ice')
```

Three coins from three words. Nobody had to say “coffee” or “milk.”

### Demekin

**Meal ingredients**  ·  `rice` · `egg` · `chicken` · `onion`  ·  [Examples](Demekin/Demekin.json)

Demekin turns a meal idea into ingredients for a recipe filter. It knows four staples, which happen to come together rather nicely in a bowl of oyakodon.

```python
from gupy import Demekin

kitchen = Demekin()
print(kitchen("Let's make oyakodon with chicken, egg and onion over rice."))
```

```text
('rice', 'egg', 'chicken', 'onion')
```

All four coins in one bowl. You’ll still want the recipe for quantities and seasoning.

### Ponyo

**Summer festivals**  ·  `fireworks` · `games` · `music` · `food`  ·  [Examples](Ponyo/Ponyo.json)

Ponyo picks out the parts of a festival someone wants to see, hear, play or eat. Use it to filter an evening program.

```python
from gupy import Ponyo

festival = Ponyo()
print(festival("Takoyaki and fireworks, please."))
```

```text
('fireworks', 'food')
```

Show the food stalls and the fireworks schedule. Preferably in that order.

## Build your own disk

Remember Kohaku’s iced latte? Suppose your stand sells exactly one thing, and it’s coffee. Now the only questions are “Milk?” and “Ice?” Two coins will do nicely.

```python
from gupy import Gupy

coffee = Gupy()
coffee << ("milk", "ice")
coffee << {
    (): ["Black coffee.", "A plain espresso.", "Hot and black, please."],
    ("milk",): ["Coffee with milk.", "A hot latte.", "Add a splash of milk."],
    ("ice",): ["Iced black coffee.", "An espresso over ice.", "Black with ice."],
    ("milk", "ice"): ["An iced latte.", "Milk and ice, please.", "Iced coffee with milk."],
}
coffee >> "coffee"

print(coffee("An iced latte."))
```

Read the arrows from the model’s point of view. **`<<` brings something in. `>>` writes something out.** Both return the same model.

The first line with `<<` sets the coins and their order. The second adds examples. The first `>>` trains the model and saves the best weights to `coffee.gupy`. You can use the trained model immediately. This time an iced latte needs just `("milk", "ice")`. The coffee goes without saying.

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
coffee << Path("coffee.json")
coffee >> "counter.gupy"
```

Want to try a different training setup with Gin’s examples? Give your experiment its own filename so the original stays where it is.

```python
from gupy import Gupy

experiment = Gupy(epochs=100, batch_size=16)
experiment << "Gin/Gin.json"
experiment >> "experiments/sushi.gupy"
```

The nine training scripts use the same arrows. They look for the dataset beside the script and write back to the preset’s own `.gupy` file. Run one when you want to **retrain** that model.

## Training results

Each model trained on 64 distinct prompts, four for each of its sixteen sectors. That’s 576 ASCII prompts across the nine datasets, including examples for “none of the above.”

Here are the saved losses from those runs. Lower means the model landed closer to the centers it was aiming for. Read across a row to follow one model from its first checkpoint to its best one.

| Model | Epoch 99 | Epoch 198 | Best epoch | Best training loss |
| :--- | ---: | ---: | ---: | ---: |
| [Kin](#kin) | `0.00376887` | — | 156 | **`0.00000761`** |
| [Wakin](#wakin) | `0.02259594` | `0.00053351` | 269 | **`0.00007217`** |
| [Ryukin](#ryukin) | `0.00139432` | — | 148 | **`0.00000285`** |
| [Yamabuki](#yamabuki) | `0.03184012` | `0.00038737` | 256 | **`0.00008090`** |
| [Tancho](#tancho) | `0.02993499` | `0.00012185` | 226 | **`0.00002946`** |
| [Gin](#gin) | `0.02628002` | `0.00019700` | 236 | **`0.00003874`** |
| [Kohaku](#kohaku) | `0.03213264` | `0.00039757` | 257 | **`0.00005706`** |
| [Demekin](#demekin) | `0.02608482` | `0.00014556` | 230 | **`0.00003742`** |
| [Ponyo](#ponyo) | `0.02046635` | — | 192 | **`0.00001474`** |

A dash means there’s no separate checkpoint at epoch 198. Kin, Ryukin and Ponyo had already found their best weights by then. The 396 epochs in the terminal are an upper limit. Gupy can stop early once the loss settles down, and it keeps the weights from the best epoch.

> [!NOTE]
> These numbers measure the fit on the training prompts. Check the sector count alongside the prompt count. Sixty-four ways to order tuna still cover just one sector.

## Three runs in the terminal

The **Dataset** bar compares distinct normalized prompts with the recommended count. Go past the recommendation and the bar grows to fit. The **Training** bar follows the epochs.

**◆** Complete  ·  **◇** Still to go  ·  **◈** Checkpoint saved

The sign beside each loss compares it with the **previous epoch**. A `(-)` means it fell, a `(+)` means it rose. The first epoch and unchanged losses have no sign. The log keeps the epochs between checkpoints, too.

### Yamabuki · [`Yamabuki.py`](Yamabuki/Yamabuki.py)

```text
Yamabuki  ·  64 prompts  ·  64 recommended  ·  16/16 sectors  ·  396 epochs
Dataset   | 0 | ◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆ | 64 |
Training  | ◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◈◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◈◆◆◆◆◆◆◆◆◆◆◆◈ | 100% |
Saved     |  99 | 0.03184012 (-)
          | 198 | 0.00038737 (-)
          | 256 | 0.00008090 (-)
✓ Done  Saved Yamabuki.gupy. Best loss 0.00008090 at epoch 256.
```

### Wakin · [`Wakin.py`](Wakin/Wakin.py)

```text
Wakin  ·  64 prompts  ·  64 recommended  ·  16/16 sectors  ·  396 epochs
Dataset   | 0 | ◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆ | 64 |
Training  | ◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◈◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◈◆◆◆◆◆◆◆◆◆◆◆◆◆◈ | 100% |
Saved     |  99 | 0.02259594 (-)
          | 198 | 0.00053351 (-)
          | 269 | 0.00007217 (-)
✓ Done  Saved Wakin.gupy. Best loss 0.00007217 at epoch 269.
```

### Ponyo · [`Ponyo.py`](Ponyo/Ponyo.py)

```text
Ponyo  ·  64 prompts  ·  64 recommended  ·  16/16 sectors  ·  396 epochs
Dataset   | 0 | ◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆ | 64 |
Training  | ◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◈◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◈ | 100% |
Saved     |  99 | 0.02046635 (-)
          | 192 | 0.00001474 (-)
✓ Done  Saved Ponyo.gupy. Best loss 0.00001474 at epoch 192.
```

Ponyo got there in two saves. The fireworks were apparently on a schedule.

Every model uses the same folder layout. Here’s where Gin keeps things.

| Path | What you’ll find |
| --- | --- |
| [`Gin/Gin.json`](Gin/Gin.json) | The coins and training prompts |
| `Gin/Gin.gupy` | Weights from the lowest-loss epoch in the run |
| `Gin/Gin.log` | Epochs, timestamps, losses and checkpoint names |
| `Backup/Gin/` | Saved snapshots you can load separately |

## A little geometry

### How much room does an iced latte get?

Back at the coffee stand, each extra can be in or out. With $n$ coins, that gives us $N$ combinations. Split one turn into $N$ equal slices and call the width of a slice $\Delta$.

$$
N = 2^n
\qquad\qquad
\Delta = \frac{360^\circ}{N}
$$

With milk and ice we get four slices of $90^\circ$ each. Gupy starts with the empty combination, then works through combinations by size, following the original coin order within each size.

The little hat in $\hat{\phi}$ marks the angle the model **picked**. The bar in $\bar{\phi}$ marks the **middle** of a slice.

| Sector $k$ | Angle on the disk | Middle $\bar{\phi}(k)$ | What goes in the cup |
| ---: | :--- | ---: | :--- |
| 0 | $0^\circ \le \hat{\phi} < 90^\circ$ | $45^\circ$ | `()` |
| 1 | $90^\circ \le \hat{\phi} < 180^\circ$ | $135^\circ$ | `("milk",)` |
| 2 | $180^\circ \le \hat{\phi} < 270^\circ$ | $225^\circ$ | `("ice",)` |
| 3 | $270^\circ \le \hat{\phi} < 360^\circ$ | $315^\circ$ | `("milk", "ice")` |

### Where do we point?

During training we aim for the middle of the right slice. That gives us the most room on either side.

$$
\bar{\phi}(k) = \left(k+\frac{1}{2}\right)\Delta
$$

The network reads the characters and produces one number, $t$, in turns. Gupy wraps it around the disk and converts it to degrees. Divide by the slice width and round down to find the sector.

$$
\hat{\phi}=360^\circ\,(t\bmod 1)
\qquad\qquad
\hat{k}=\left\lfloor\frac{\hat{\phi}}{\Delta}\right\rfloor
$$

A prediction of $300^\circ$ lands in sector 3. So does $315^\circ$. Both orders get milk and ice. Only one prediction hits the middle.

A boundary belongs to the slice that starts there. At exactly $90^\circ$, you get milk.

### Why go the long way around?

Imagine two marks at $359^\circ$ and $1^\circ$. They’re two degrees apart. Going the other way takes $358^\circ$, which is a bit of a walk for a cup of coffee.

For prompt $i$, call the middle of its target slice $\bar{\phi}_i = \bar{\phi}(k_i)$. Subtract that from the prediction $\hat{\phi}_i$ and take the short way around. The sign tells us which way we missed.

$$
d_i = \bigl((\hat{\phi}_i-\bar{\phi}_i+180^\circ)\bmod 360^\circ\bigr)-180^\circ
$$

Divide by half a turn, square the result and take the average over the $B$ prompts in the batch.

$$
\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B}\left(\frac{d_i}{180^\circ}\right)^2
$$

For that $300^\circ$ prediction, the target was $315^\circ$. The miss is $-15^\circ$, so this order contributes $(-15/180)^2=1/144$ before averaging. **Right drink, a little off-center.** That’s how a model can get the combination right and still have a little loss left.

Gupy measures the same loss across the full training set after each epoch. That’s the number you see in the log. The angle itself tells you where the prediction landed. It doesn’t tell you how confident the model is.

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

## Good to know

- Give the empty combination its own examples. Every angle lands somewhere, and an unfamiliar prompt can still land in a nonempty sector.
- Give each normalized prompt one target. If Normie turns two spellings into the same text and their combinations disagree, Gupy stops before training.
- Adding examples to a loaded model starts a fresh fit on the next save. A checkpoint holds the coins and weights. Keep the original examples if you plan to retrain.
- Every extra coin doubles the sector count and halves the width of each sector. Start with the distinctions you actually need.
- Set aside a few prompts for testing. A small training loss tells you how well the model fits the examples it saw. Tomorrow’s customers may phrase things differently.

**And give “Just the check, please” a place on the disk. Someone always asks.**

# Units

Numbers with units keep their meaning. Write a unit straight after a number and mimas checks that the arithmetic makes sense:

```lina
const LOAD = 25kW;                       // power
const HOURS = 8h;                        // time
let energy = LOAD * HOURS;               // 25kW * 8h is energy: 200 kWh
let bill = energy * 0.14usd/kWh;         // money
let oops = LOAD + HOURS;                 // compile error: cannot add power (W) and time (s)
```

Nothing changes at run time. A quantity is an ordinary `float` kept in base units -- `25kW` is `25000.0`, watts -- so there's no speed cost and no new value type. What you get is a checker that follows each number's *dimension* through your program and refuses what doesn't add up.

## Writing units

A unit is a name glued to a number: `25kW`, `3.5m`, `90deg`, `6pct`, `0.14usd/kWh`, `9.81m/s^2`. A unit with a `/` divides, and `^n` raises to a power. There are no spaces: `25 kW` is the number 25 followed by a variable called `kW`.

Where a type goes, the same names mean "a float measured in this":

```lina
fn cost(energy: kWh, price: usd/kWh) -> usd {
    energy * price
}

struct Plan { load: kW, tariff: usd/kWh }
```

If your program declares a type with the same name as a unit (a `struct W`, say), yours wins in type position.

## The units

| Kind | Units |
| :--- | :--- |
| length | `m` `km` `cm` `mm` `inch` `ft` `mi` `mile` `miles` |
| volume | `gal` `gallon` `gallons` (US liquid — `1gal` is `3.785L`), `L` `l` `liter` `liters` `litre` `litres` `mL` `ml` (`1L` is `0.001` m³) |
| mass | `kg` `g` `mg` `lb` `tonne` |
| time | `s` `ms` `us` `min` `h` `d` `wk` `yr` |
| electricity | `A` `mA` `V` `kV` `C` |
| mechanics | `Hz` `kHz` `N` `kN` `Pa` `kPa` |
| energy | `J` `kJ` `MJ` `Wh` `kWh` `MWh` |
| power | `W` `mW` `kW` `MW` |
| other SI | `K` `mol` `cd` |
| money | `usd` |
| graphics | `px` `spx` `frame` (so `px/frame` is a speed in pixels per frame) |
| music | `beat` `meas` `phrase` `bpm` `cpm` (`1meas` is 4 beats, `132bpm` is 2.2 beats per second) |
| pitch | `st` `oct` (semitones; `1oct` is `12st`) |
| data | `b` `bit` `B` `kB` `KiB` `MB` `MiB` `GB` `GiB` `TB` (`b` is **bit**, not beat; `B` is a byte) |
| index | `idx` `index` (an `int` position into a collection — see below) |
| plain numbers | `rad` `deg` `pct` `bp` `prob` `logit` (`90deg` is `1.5708`, `6pct` is `0.06`, `25bp` is `0.0025`; `prob`/`logit` are intent annotations like `rad`, scale 1) |

Money, music, pitch, data and the graphics units are dimensions of their own: `usd` can't be added to `s`, `px` isn't a length, and `beat` converts to `s` only through a tempo (`4meas / 132bpm` is a time). The `music` stdlib's mini-notation abuses `b` for *beat* inside pattern strings (`"C2 1b"`) — the checker never sees those, and in real code `b` stays a bit.

`spx` is a *screen pixel*: coordinates a host measured in its own space (a browser point, a viewport extent, a sheet position) and handed the page. It takes the same axes as `px` — `spx↔`, `spx↕` — but it can never meet `px` in arithmetic or a typed slot: the page crosses the seam deliberately (`game::to_world`, `game::to_screen`), so a host-measured coordinate can't slip into world math unconverted. Page-authored code almost never writes `spx` itself; it appears on host input fields like `input().mouse_x`.

`index` (or `idx`) is the odd one out: it's the only unit that annotates as `int`, because a position into a collection has to be one — `xs[i]` takes it directly. It's still its own dimension, so an index can't mix with a quantity: `i + 3px` and `let p: px = i` are errors. But plain numbers convert freely, since stepping and bounds-checking are the whole point of an index: `i += 1`, `i < xs.len()`, and `f(3)` into an `i: index` parameter all just work.

```lina
struct Cursor { xs: [str], i: index }

let c = Cursor { xs = ["a", "b", "c"], i = 0 };
c.i += 1;
print(c.xs[c.i]);   // "b"
print(c.i + 1px);   // compile error: cannot add index (idx) and pixels (px)
```

## What the checker enforces

* `+`, `-`, `%` and comparisons need the same dimension on both sides (comparing against a literal `0` is always fine).
* `*` and `/` combine dimensions: `kW * h` is energy, `usd / kWh` is a price, `m / s` is a speed.
* A plain `float` (or `int`) has **no** unit. It scales anything -- `2.0 * 5kW` -- but is not itself a power: passing `5kW` to a `float` parameter, or writing `let p: float = 5kW`, is an error. That's the point: a parameter that says `float` while you hand it kilowatts is exactly the bug.
* `.abs()`, `.round()`, `.min(q)`, `.max(q)` and `.clamp(a, b)` keep the dimension; `.sqrt()` halves it (all exponents must be even); `.pow(n)` scales it; `.sin()`, `.exp()` and friends need a plain number.
* Struct fields, function parameters, return types and list elements (`[kW]`) take unit annotations, and the dimension follows values through them.

Native functions can declare their units too: a Rust parameter wrapped in a unit type (`Secs`, `Hz`, `Beats`, `St`, `Tempo`, `Bits` — thin `f64` wrappers in `mimas::vm`) lands in the API record as the slot's dimension, so `music::play_for(tab, n, amp, 0.5s, 1200Hz)` in the wrong order is a compile error, not a silent honk. Natives that declare nothing, unannotated closures, and anything else the checker can't follow are simply *unknown*, and unknown never causes an error. So code without units is unaffected, and you can adopt them one function at a time.

## Intervals and columns keep their units

An `Interval` of quantities is an interval *in that unit*. `Interval::pm(30000.0usd, 0.1)` is a range of dollars; `+ - * /` carry the unit through it like they do for a single number, and `.lo`, `.mid`, `.hi` come out as plain quantities. Write the type as `Interval<usd>`:

```lina
fn payback(net: Interval<usd>, saved: Interval<usd>) -> Interval<yr> {
    net / saved * 1yr
}
```

Table columns are bare numbers until you say what they measure. `df.pull_as("kwh", "kWh")` reads a numeric column as a list of quantities in that unit (scaled to base units, like a literal), so `let load: [kWh] = df.pull_as("kwh", "kWh")!` is checked from there on. In the literate environment a data cell's header can carry the unit -- `month,kwh (kWh)` -- and the page gets a typed accessor for it.

## Reading a number back

`q.to("unit")` turns a quantity into a plain float in that unit, and the compiler checks the unit measures the same kind of thing:

```lina
let e = 25kW * 4h;
print(e.to("kWh"));   // 100
print(e.to("kW"));    // compile error: cannot express energy (J) in kW
```

Printing a quantity shows its base-unit value with its unit (`25kW` prints `25000 W`, `9ft / 24px` prints `0.1143 m/px`). Convert with `to` first when you want a different unit — `print(e.to("kWh"))` prints `100`.

## Axes and directions

A quantity can also say *which axis it runs along* and *which reading is positive*. A direction after the value is a convention claim, not a negation — `40.0px↓` is the float `+40.0` measured down-positive:

```lina
const PADDLE_SPEED = 460.0px/s;
let p: px↕ = 330.0px;
p += PADDLE_SPEED↑ * dt;        // a speed measured up-positive, along y
p += PADDLE_SPEED↓ * dt;
let v = 3.0px→;                 // 3 px measured right-positive, along x
let w = 3.0px←;                 // 3 px measured left-positive
```

The builtin axes are `x` (`left`, `right`; `← →`), `y` (`down`, `up`; `↓ ↑` — up is positive, the way the games draw), `z` (`outward`, `inward`; `⊙ ⊗`) and `t` (`earlier`, `later`; `⏪ ⏩`). A program declares its own with the negative end first:

```lina
axis flow (out, in);
let bal = 10usd@in + 4usd@out;   // 6 usd along flow
axis y (south, north);           // renames y's words; `south` is now the negative end
axis y (up, down);               // a mirror: `down` becomes positive page-wide
```

A direction without a glyph spells `@word` (`5usd@in`); a builtin word with a glyph must spell the glyph in value position — `@up` is an error pointing at `↑`. `in`/`out` are contextual: they read as direction words after `@` and inside `axis (…)` while `for x in xs` and `2 ∈ xs` keep their meanings.

In a type, the axis goes after the unit: `px↕`, `px/s↔`, `usd@flow` (`@name` for any axis, glyph or not). A direction glyph on a *type* claims a convention: `wpx↑` is world pixels read up-positive. A literal takes the same suffixes: `40.0px↕`, `40.0px↑`.

```lina
fn paddle(top: px↕) -> px↕ { top + 110.0px↓ }
fn rise(dy: wpx↑) -> wpx↑ { dy }
fn pay(bal: usd@flow, amt: usd@flow) -> usd@flow { bal + amt }
```

What the checker enforces, on top of the dimension rules above:

- `+`, `-`, comparisons and slots need agreeing axes. An untagged quantity adopts the other side's axis (`b.x + BALL` is along x; a size has no direction of its own), the way a plain number meets an `index`. Two different axes are an error that names both: `cannot add pixels (px) along y and pixels (px) along x`.
- Opposed conventions *convert*, they do not error: `50↑ + 20↓` reads both at the positive end (`50 + (−20)` is `30↑`), and `40wpx↓` into `rise` above is negated at the call. An unsigned `↕`/`↔` slot accepts either convention and reads the value at the positive end.
- `*` and `/` xor the axes: along x times along x is along neither (a square, a ratio), along x times along y is along `x·y` (an area, a slope), and `slope * dx` lands back on y. Signed factors read at their positive end first.
- `.to("px")` reads the stored magnitude as a plain number; `.to("px↓")` re-expresses in that convention and flips the sign when the ends differ.
- The one sign error left is a place: `inout`/`&` can't convert — a `px↑` slot can't lend to a `px↓` place, since a write-back would land in the wrong convention.

At run time `50.0px↓` is the float `50.0`; the flips the checker inserted are ordinary negations.

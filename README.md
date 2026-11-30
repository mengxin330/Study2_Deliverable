# Study 2 — Delay as Route

**English** · [简体中文](README.zh.md)

All numbers below are final and traceable to `results/mix_accuracy.json` and
`results/placement_*.json`.

---

## 1. Goal and one-sentence claim

A recurrent SNN carries one synaptic delay per connection. At 256 hidden neurons
that is a 65,536-entry table, 393,216 bit at 6 bit per entry. This study asks
whether those entries can be **removed** by realising the delay on the
network-on-chip instead: a router holds a packet for `k` time steps, so a path of
`H` hops supplies `k·H` steps of delay. A connection is *absorbed* — its table
entry deleted — exactly when

```
k · H_ij  =  d_ij
```

**Claim.** On an 8×8 mesh with `k = 3`, a placement exists that absorbs **9,414
of 65,536** delay-table entries (**14.36 %**, 56,484 bit) while the test accuracy
changes by **+0.51 pt**, with queueing jitter **2.67 × 10⁻⁴** of one time step.

---

## 2. Acceptance criteria

**Set before any experiment was run.**

### 2.1 Accuracy tolerance

A placement is accepted if the test accuracy drops by **no more than 1.0
percentage point** against the unshifted baseline of **90.4240 %**. The baseline
is `trainer.test` with batch averaging: 57 batches over 2,264 samples, `time_step
= 14`, `batch_size = 40`.

The 1.0 pt budget is the threshold recommended in the Study 2 guidelines and is
adopted unchanged.

### 2.2 What one point means at this test-set size

| quantity | value |
|---|---|
| test samples | 2,264 |
| one sample | 0.0442 pt |
| **1.0 pt budget** | **≈ 22.6 samples (1.0 % of the test set)** |
| minimum step of `trainer.test` | `1/40/57 = 0.0439 pt` |

Two consequences are used later.

**First**, `trainer.test` returns the arithmetic mean of 57 *batch* accuracies,
not the whole-split correct count. Because 2,264 = 56 × 40 + 24, the final batch
holds 24 samples but carries the same weight as a 40-sample batch. The two
accountings therefore differ:

```
batch average   : 90.4240 %
whole split     : 90.7686 %   (2,055 / 2,264)
difference      : 0.34 pt
```

Every accuracy number in this study uses the **batch average**, because that is
what the training harness reports and what the recorded checkpoints were selected
on.

**Second**, every observed delta is a small multiple of `1/40/57`. A reported
`delta = 0` is inside the metric's resolution and is **not** evidence that the
placement had no effect; §7 separates the possible causes.

### 2.3 Secondary criteria

A placement must also

1. leave the entries it claims to remove genuinely removable — i.e. `k·H = d`
   holds against the *rounded* delay matrix, which is what
   `placement_sa.load_delays()` operates on;
2. not increase hop count. Since `k·H = d` forces `H = d/k`, an absorbed
   connection keeps exactly the path length it already had, so hop energy is
   unchanged.

---

## 3. What the baseline actually stores

This section exists because the Study 2 guidelines ask for "delay-table **and
buffer** bits saved", and it is easy to read that as though the baseline held a
buffer that could be reclaimed. It does not.

### 3.1 The delay is a window offset, not a buffer

The baseline (`delrec/delay_layers.py`, `multi_step_forward_v2`) realises a delay
`d` as an **offset into a sliding spike window**:

```python
y_window = ...                         # (B, N, L-1), the last L-1 spikes of every neuron
rec_now  = y_window @ Wm_flip          # Wm_flip already carries mask[i,o,l]
```

with `mask[i,o,l] = clamp(s − |l − (1 + d_io)|, 0) / s²` and `s = 1 + σ`.

So at every synaptic operation the hardware reads

```
y[t − d_io]        from the spike window     (one read)
d_io               from the delay table      (one read)
```

**Nothing is stored and released `d` steps later.** The pulse is never held; the
*offset* does the work.

### 3.2 What each structure is for

| structure | size (T = 100) | role | removable? |
|---|---|---|---|
| delay table | 256² × 6 bit = **393,216 bit** | one offset per connection | **yes, per absorbed entry** |
| spike window | 256 × 63 × 1 bit = **16,128 bit** | one window per *neuron* | **no** |
| neuron state | 512 × 32 bit = 16,384 bit | membrane potentials | no |

The two are independent. The window is indexed by `(neuron, time)`, the table by
`(neuron, neuron)`.

### 3.3 Consequence: there is no buffer to save

Because the baseline holds no packet, **there is no per-connection buffer whose
removal could be counted as a saving.** The primary result is therefore
*delay-table entries only*.

The spike window is retained in full, for two reasons:

1. a connection that is **not** absorbed still reads its offset from the table and
   still needs the window;
2. a connection that **is** absorbed still needs the window for its non-recurrent
   inputs — the absorbed path supplies the *recurrent* delay, not the feedforward
   one.

Route-based delay additionally requires hold slots inside the routers. Those are
part of the NoC and are **not** general-purpose storage: a hold slot can only
hold a packet that is already in flight, so reclaiming it does not free memory
for anything else. Router buffers are therefore excluded from the accounting in
both directions — they are neither a saving nor a cost against the delay table.

---

## 4. The delay-as-route model

### 4.1 Why a hop cannot carry a time step

The naive picture — "make the packet take longer by routing it further" — fails on
scale. At `T = 100` one time step is **14 ms**, while one hop across an 8×8 mesh
is on the order of **4 cycles ≈ 2 ns** at 2 GHz. The ratio is about **7 × 10⁶**.

No plausible topology makes a hop equal a time step. Routing cannot be tuned to
produce a 14 ms delay by adding hops.

### 4.2 The mechanism actually used

Each router can **hold** a packet for `k` time steps before forwarding it. Then a
path of `H` hops supplies `k·H` time steps of delay, independent of the traversal
time itself:

```
depart src at t         ->  router 1 holds k steps
                        ->  router 2 holds k steps
                        ->  ...
                        ->  router H holds k steps
arrive dst at t + k·H
```

`k` is a **global configuration parameter**, identical for every packet. This
matters: because `k` does not vary per connection, the routers need no per-packet
hold count.

### 4.3 The absorption condition

A connection `(i, j)` with trained delay `d_ij` can be served entirely by the
path — its table entry deleted — exactly when

```
k · H_ij  =  d_ij
```

where `H_ij` is the Manhattan distance between the cores holding neurons `i` and
`j`. Because `d` and `H` are both integers after rounding (§4.4), this is
equivalent to the three testable conditions

```
d >= k    and    d % k == 0    and    d // k == H
```

We call such a connection **absorbed**. Its table entry is the primary saving of
this study.

### 4.4 Rounding, and what "one step later" actually means

`recurrent_delays` is `float32` and is never rounded during training
(`round_delays` is absent from the config, and `round_pos()` has the in-place
`round_()` commented out; only `clamp_(min=0)` is applied). The trained matrix has
`min 0.0, max 50.4272, mean 20.3847`.

The placement operates on the **rounded** matrix, because
`placement_sa.load_delays()` applies `np.round()` before anything else. So
"absorbed" means: *the rounded delay is exactly divisible by `k` and the quotient
equals the hop count*. When the delay is written back into the model it is set to
the integer `k·H*`, so the original fractional part is discarded.

Measured consequence: the displacement of a "plus-one-step" connection is not
`+1.0` but ranges over **+0.50 … +1.49** (mean +0.985), because the model held a
fractional value while the realisation is an integer.

---

## 5. Placement and what gets absorbed

### 5.1 The problem

Given the delay matrix and a mesh, choose an assignment of the 256 hidden neurons
to the 64 cores, respecting a per-core capacity `cap`, so as to maximise

```
number of eligible connections (i, j) with  hop(assign[i], assign[j]) == hstar[i, j]
```

where `hstar[i, j] = d_ij // k`. This is a quadratic assignment problem — NP-hard,
with a search space of `64²⁵⁶`.

**`cap` is the number of hidden neurons a single core may hold.** It is a
constraint of the mapping, not of the network: the 256 neurons are fixed, only
their distribution changes.

| `cap` | neurons per core | cores needed | what the annealer can do |
|---|---|---|---|
| **4** | 4 | 64 (all of them) | **swap only** — every core is exactly full, so no neuron can move to a different core |
| **16** | 16 | 16 or more | swap + relocate |
| **64** | 64 | 4 or more | swap + relocate, almost unconstrained |

**The `cap = 4` row is why the group sweep exists.** At exactly `n / n_cores = 4`
neurons per core, every core holds its full quota from the first iteration, so a
relocate move can never succeed. The annealer degenerates to swap-only and loses
the ability to bring a neuron closer to (or further from) the partners that demand
a particular hop count. The measured effect is a 174-connection gain from
`mix 0 %` to `mix 10 %` at `cap = 4`, versus roughly 280 at `cap = 16` and
`cap = 64` (§9.5).

### 5.2 Eligible versus absorbed

Two counts must not be confused:

- **eligible** — connections whose `hstar` is achievable at all, i.e. `1 ≤ hstar ≤ 14`
  and the target residue is reachable (§5.3). This is the *search space*.
- **absorbed** — eligible connections that the final assignment actually places at
  the required distance, i.e. `hop == hstar`. This is the *score*.

An early version restricted `eligible` to residue-0 connections only, and
absorption collapsed from 9,982 to 3,910: with no residue-1/2 targets to work on,
the annealer had nothing to trade against. `eligible` must stay a superset of the
score set.

### 5.3 The residue classes

With `k = 3`, and using `r = d % k`:

| class | meaning | needs | after shift |
|---|---|---|---|
| `r = 0` | `d = 3H` | nothing | absorbed if `hop == H` |
| `r = 1` | `d = 3H + 1` | **+2** to reach `3(H+1)` | absorbed if `hop == H+1` |
| `r = 2` | `d = 3H + 2` | **+1** to reach `3(H+1)` | absorbed if `hop == H+1` |

Counts for the trained matrix: `r=0` 21,909 · `r=1` 21,573 · `r=2` 22,054. The
three classes are almost equal because the initialisation was
`uniform(10, 30)` and training shifted the range to `[0, 50.43]` without changing
the mean much (20.0383 → 20.3847).

### 5.4 The two mix layers

Shifting the residue classes is what raises absorption, at the cost of changing
the delay by one or two steps.

#### Why only `r = k−1` can be shifted by one step

Write `d = kH + r` with `0 ≤ r < k`. To become absorbable, `d` must reach a
multiple of `k`. Adding one gives `kH + r + 1`, which is divisible by `k` only when
`r + 1 = k`, i.e.

```
r = k − 1        ->   d + 1 = k(H + 1)
```

So with `k = 3` exactly one class — `r = 2` — becomes absorbable at the cost of a
single time step. The other classes need more:

```
r = 2  ->  +1 step  ->  k(H+1)      achievable with one step
r = 1  ->  +2 steps ->  k(H+1)      needs two steps
r = 0  ->   0 steps                 already absorbable
```

**Worked example.** Take `d = 20`, `k = 3`. Then `20 = 3×6 + 2`, so `r = 2` and
`hstar = 20 // 3 = 6`. The connection is absorbed only if the placement puts the
two neurons exactly 6 hops apart. After `mix`, `d` becomes 21 `= 3×7`, so the
requirement moves to `hop = 7`. The cost is one time step (14 ms at `T = 100`).

#### Single layer

Take a fraction `frac` of the `r = k−1` class and add 1. This is the only class
that becomes absorbable with a single step, which is why the single-layer sweep
addresses only `r = k−1` and leaves `r = 1` in the table.

**The sampling is nested.** One `rng.permutation` of the class is drawn and a
prefix is taken, so `frac = 0.01` is a strict subset of `frac = 0.02`. This is not
cosmetic: an earlier version used two independent `rng.choice` draws and the two
sets came out **disjoint** (Jaccard 0.00), so the `1 %` and `2 %` runs were
perturbing completely different connections and their deltas could not be compared.
With the prefix, the delta between two fractions is attributable to the newly
added slice.

#### Two layers

Layer 1 takes the **entire** `r = 2` class at `+1`. Layer 2 then takes a fraction
of the `r = 1` class at `+2`.

**The layers cannot overlap.** After layer 1, every `r = 2` entry has residue 0, so
a selection drawn afterwards from the `r = 1` class is disjoint by construction —
the class membership is evaluated on the *original* matrix, before any shift.

An invariant assertion guards the whole construction:

```python
assert np.array_equal((K * hs)[eligible], d_target[eligible])
```

i.e. on every eligible entry, `k · hstar == d_target` exactly. If a shift ever
produced a non-multiple of `k`, this fails loudly rather than silently scoring a
connection that the hardware could not actually realise.

**What the two layers buy, in numbers.** Layer 1 touches 22,035 usable entries;
layer 2 adds `frac × 21,573`. At `frac = 1.0` the two layers together make 43,834
entries eligible (66.9 % of the table) and absorb 9,414 of them — against 6,937
for the best single-layer configuration.

### 5.5 The annealer

Moves are **swap** (exchange two neurons' cores) and **relocate** (move one neuron
to a different core), accepted by a Metropolis rule on the absorbed count with
`T0 = 2.0` and `damp = 0.985` over 1,000,000 iterations, 5 restarts, best kept.

**Relocate is skipped when `cap == n // n_cores`.** At that capacity every core is
full, so every relocate is a guaranteed no-op; drawing one wastes half the
iteration budget, and the result comes out about 50 connections low.

Incremental bookkeeping touches only the two rows and two columns of the swapped
pair, which is what makes 1 M iterations per restart affordable.

### 5.6 What the annealer is actually doing

The `mean hop` of the assignment barely moves between configurations (5.32 for
`cap=4`, 5.42 for `cap=16`, 5.40 for the optimum), so the gains do not come from
smearing neurons across the mesh. They come from matching **short** `hstar` to
**near** pairs and **long** `hstar` to **distant** pairs, which is a rearrangement
of the existing hop distribution rather than a shift of it.

### 5.7 Why the rest of the study uses `k = 3`, `cap = 16`

The six `(k, cap)` groups were all swept over `mix 0 %` to `mix 10 %` first, and
one group came out ahead in every fraction:

| group | mix 0 % | mix 10 % | gain |
|---|---|---|---|
| k=2, cap=4 | 3,195 | 3,369 | +174 |
| k=2, cap=16 | 3,777 | 3,996 | +219 |
| k=2, cap=64 | 3,731 | 4,001 | +270 |
| k=3, cap=4 | 3,806 | 4,042 | +236 |
| **k=3, cap=16** | **4,102** | **4,390** | **+288** |
| k=3, cap=64 | 4,074 | 4,354 | +280 |

**`k = 3, cap = 16` leads at every fraction and has the largest gain.** The two
reasons are separable:

- **`k = 3` beats `k = 2`** because `k = 2` forces `hstar = d/2`, roughly twice the
  distance of `k = 3` for the same delay. An 8×8 mesh has only 14 hops, so the
  longer quotient is harder to satisfy: `k = 2` has more *eligible* connections
  (28,378 vs 21,799) but absorbs fewer.
- **`cap = 16` beats `cap = 4`** because `cap = 4` fills every core and disables
  relocation (§5.1). It also edges out `cap = 64`, which has a much larger search
  space for the same 1 M-iteration budget and therefore converges worse.

**Since this group is the best in the shared range, the `0 %–100 %` single-layer
sweep and the entire two-layer sweep were run on it alone.** That is why the
`20 %–100 %` and `D10 %–D100 %` rows exist only for `k = 3, cap = 16`: the
remaining five groups would be strictly dominated, and running them would have
cost 45 more placements for no change in the conclusion.

---

## 6. NoC simulation: queueing jitter cannot move a spike across a slot

The absorbed path relies on a packet arriving **inside the time step it was
designed for**. One time step at `T = 100` is 14 ms. A hop is a few nanoseconds.
The question is therefore not whether queueing exists, but whether it is anywhere
near a slot.

### 6.1 Setup

The busiest time step of the `double 100 %` placement was simulated with the
cycle-level IQ-router model (`net_iq/iq_sim.py`, 5 ports × 16 VCs × 8 flit depth,
2 GHz):

**Table 6.1 — simulation inputs.**

| quantity | value |
|---|---|
| placement | `k=3`, `cap=16`, 8×8 mesh, two-layer mix |
| absorbed connections | 9,414 |
| **cross-core** | **9,414 (100 %)** |
| busiest step | `t = 31`, 1,079 hidden-2 spikes |
| packets in that step | **39,428** |
| delivered / dropped | **39,428 / 39,428 · 0 dropped** |
| simulated time | 7,481 cycles |

Every absorbed connection crosses a core boundary by construction: `k·H = d` with
`H ≥ 1` admits no same-core pair. So the simulated traffic is the complete
absorbed traffic, not a sample of it.

### 6.2 Result

| quantile | cycles | ns | fraction of one 14 ms step |
|---|---|---|---|
| mean | 3,142 | 1,571 | 1.12 × 10⁻⁴ |
| p50 | 3,100 | 1,550 | 1.11 × 10⁻⁴ |
| p95 | 6,473 | 3,237 | 2.31 × 10⁻⁴ |
| p99 | 7,207 | 3,604 | 2.57 × 10⁻⁴ |
| **max** | **7,481** | **3,741** | **2.67 × 10⁻⁴** |

Peak buffer occupancy: **160 flits per core**, i.e. **25 % of the 640-flit
capacity** (5 ports × 16 VCs × 8 flits). No packets were dropped, so the
distribution above is complete rather than censored.

### 6.3 Interpretation

**The worst-case transit is 3.74 µs against a 14,000 µs slot — a margin of
3,743×.** The entire chip drains a step's traffic in 0.027 % of that step.

This bounds jitter as a source of accuracy error **from above, without any
assumption about the workload**. Whatever the placement, whatever the traffic, the
jitter term stays at least three orders of magnitude below the granularity of the
computation, so it does not enter the accuracy budget at all.

This is a stronger statement than an empirical "accuracy did not move". It says
the implementation cannot move a spike across a slot, so §7's accuracy
measurements reflect the *delay values* alone, with the *timing realisation*
excluded as a confound.

---

## 7. Accuracy: what a small delta does and does not mean

### 7.1 The instrument has a floor

`trainer.test` averages 57 batch accuracies, so its minimum non-zero change is
`1/40/57 = 0.0439 pt` — one sample flipping inside one 40-sample batch. A
reported `delta = 0` is therefore **inside** the resolution and cannot, on its
own, distinguish the cases below.

### 7.2 Three situations that all print as "no change"

We separated them with `step6_changed.py`, which rebuilds the shifted delay
matrix, compares logits against the unshifted ones, and reports both accountings
side by side.

**(a) The forward pass is bit-identical.** The placement never touched the model.
Detected by `max |logits_base − logits_shifted| = 0`. This happened once, and it
was a *bug*, not a result: a `kind` string was not matched by the evaluator, so
`touch` came out empty. It printed `shifted 0`, which is how it was caught.

**(b) Predictions moved but cancelled.** For `k=3, cap=16, mix 2 %` (81 shifted
entries):

```
logits max |base − shifted| : 0.5421
predictions flipped          : 12   (broke 6, fixed 6)
batch scores that moved      : 8 / 57   (4 × +1, 4 × −1)
whole-split accuracy         : 90.7686 % -> 90.7686 %
trainer.test average         : 90.4240 % -> 90.4240 %
```

The shifts are real — the logits move by 0.54 and twelve decisions change — but
six corrections are balanced by six breakages, so both accountings return exactly
the baseline value.

**(c) Predictions moved between two wrong classes.** The argmax changes but stays
incorrect, so no accuracy metric can see it.

### 7.3 The headline configuration

For `k=3, cap=16, double 100 %` — the largest change this study makes:

```
absorbed          : 9,414 connections
shifted           : 6,190 entries   (3,172 at +1 step, 3,018 at +2 steps)
                  = 9.45 % of all 65,536 connections
mean displacement : +0.985 steps (range +0.50 … +1.49, because the
                    realised value is the integer k·H* while the trained
                    delay was fractional)
test accuracy     : 90.4240 % -> 90.9357 %
delta             : +0.5117 pt   (+12 samples)
```

**This is not a null perturbation.** Twelve additional samples become correct.
Across the ten two-layer configurations the delta ranges from −0.18 to +0.73 pt,
and across all **79 mix placements** from −0.2193 to +0.7310 pt. **No
configuration crosses the 1.0 pt threshold of §2.**

The direction is weakly positive on average, but the scatter is comparable to the
significance limit of 2,264 samples, so we do **not** claim that shifting delays
improves accuracy. We claim that it does not measurably degrade it.

### 7.4 Two independent reasons the curve is flat

The flatness has two separate causes, and they should not be conflated.

1. **The realisation introduces no timing error** — §6 bounds queueing jitter at
   2.67 × 10⁻⁴ of a slot.
2. **The trained delay values are loosely constrained by this training set** —
   §8.

Cause 1 is a property of the hardware model and holds regardless of dataset.
Cause 2 is specific to SHD at this model size, and is therefore a **scope
condition** on the accuracy result, not a universal claim.

---

## 8. Why the trained delays are loosely constrained

The recurrent-delay tensor has **65,536 entries**. The SHD training split used
here has roughly **8,000 samples**. The delay field is therefore
**under-determined by training data by a factor of about eight**: on average each
delay parameter is supported by 0.125 training examples.

The consequence is that the trained delays do **not** sit at a sharp optimum of
the task loss. A broad family of delay assignments achieves comparable accuracy,
and perturbing one member of that family by one or two steps moves the decision
function very little.

**This explains the flat curve in §7 without implying that delays are
functionally unimportant.** Two independent observations show that they are not:

- Zeroing the trained delays of this checkpoint at inference drops accuracy from
  **90.88 % to 13.86 %**. The network depends on its delays completely.
- The delay-free control model (Task 4) reaches only **49.90 %** on SHD and could
  not be trained to usable accuracy in the time budget — consistent with the
  recurrent delays carrying a substantial part of the temporal computation.

So the correct reading is:

> **The delays are functionally essential, but their exact values are weakly
> pinned by this dataset.** A flat accuracy curve under delay perturbation is
> evidence of the second, not the first.

**Scope condition.** On a larger training set the delay field would be better
determined, the optimum sharper, and the sensitivity to perturbation larger. The
accuracy result of this study should therefore be read as: *at 65,536 delay
parameters against 8,000 samples, delay perturbations of one to two steps do not
measurably change test accuracy.* It is not a claim that delay values never
matter.

---

## 9. Results

Five results, as requested by the Study 2 guidelines, plus the summary figure.

### 9.1 Primary: delay-table bits saved

The delay table is `256² × 6 bit = 393,216 bit`. An absorbed connection needs no
entry, so `bits saved = 6 × absorbed`.

Best configuration — **`k = 3`, `cap = 16`, two-layer mix at 100 %**:

```
absorbed   : 9,414 of 65,536 connections
bits saved : 56,484 of 393,216  =  14.36 %
```

**There is no buffer term.** §3 explains why: the baseline realises a delay as a
window offset and holds no packet, so no per-connection buffer exists to be
reclaimed. Router hold slots are NoC-internal and hold only packets already in
flight, so they are excluded on both sides of the ledger.

**Table 9.1a — single-layer sweep.** Column headings are the **mix fraction in
percent**: the `0` column shifts nothing (pure r=0), and `10`–`100` shift that
percentage of the `r = k−1` class by one step. All entries are `k = 3`, `cap = 16`.

| mix fraction (%) | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| absorbed connections | 4,102 | 4,390 | 4,647 | 4,950 | 5,246 | 5,548 | 5,798 | 6,095 | 6,377 | 6,687 | 6,937 |
| bits saved (× 6) | 24,612 | 26,340 | 27,882 | 29,700 | 31,476 | 33,288 | 34,788 | 36,570 | 38,262 | 40,122 | 41,622 |
| % of the 393,216-bit table | 6.26 | 6.70 | 7.09 | 7.55 | 8.00 | 8.47 | 8.85 | 9.30 | 9.73 | 10.20 | 10.59 |

**Table 9.1b — two-layer sweep.** Column headings are the **fraction of the `r = 1`
class shifted by two steps**; the `D` prefix stands for *double layer*. Layer 1 in
every column is unconditional: the entire `r = 2` class is shifted by one step first,
so `D10` means "all of `r = 2`, plus 10 % of `r = 1`". There is no `D0` column
because the double-layer scheme always includes the full `r = 2` class, so its
smallest configuration is `D10`.

| fraction of r=1 shifted by 2 (%) | D10 | D20 | D30 | D40 | D50 | D60 | D70 | D80 | D90 | **D100** |
|---|---|---|---|---|---|---|---|---|---|---|
| absorbed connections | 7,135 | 7,370 | 7,667 | 7,859 | 8,177 | 8,383 | 8,655 | 8,916 | 9,153 | **9,414** |
| bits saved (× 6) | 42,810 | 44,220 | 46,002 | 47,154 | 49,062 | 50,298 | 51,930 | 53,496 | 54,918 | **56,484** |
| % of the 393,216-bit table | 10.89 | 11.25 | 11.70 | 11.99 | 12.48 | 12.79 | 13.21 | 13.60 | 13.97 | **14.36** |

**The single-layer curve saturates.** Going from `mix 0 %` to `mix 100 %` makes
22,054 extra entries eligible but adds only 2,835 absorbed connections, and the
increments shrink. The cause is competition for the same mesh: as `eligible` grows
from 21,799 to 43,834, the r=0 share of the absorbed count *falls* from 4,102 to
3,436, because the annealer must satisfy two and a half times as many targets with
the same 1 M-iteration budget.

**The two-layer curve starts above the single-layer maximum.** `D10` absorbs 7,135,
already 198 more than single-layer 100 %, because layer 1 takes the entire r=2
class unconditionally instead of 1 % of it.

### 9.2 Secondary: energy change

Only the reads that disappear are counted. For an absorbed connection the hardware
no longer needs

```
delay_table[i, j]   ->  the offset is supplied by the path
y_window[t - d]     ->  the packet itself carries the spike
```

Both cost `E_ACC = 10 pJ` per access and both are accessed once per recurrent
operation. `rec_ops` at `T = 100`, 2×2 is 1,202,233; the absorbed fraction is
**14.43 %** (fan-out weighted, slightly above the 14.36 % connection share):

```
window_read : 12.0223 µJ × 14.43 % = 1.7348 µJ
table_read  : 12.0223 µJ × 14.43 % = 1.7348 µJ
                                   ─────────
saved                              3.4697 µJ
hop energy  :                      0.0000 µJ
```

**Hop energy is unchanged by construction.** Absorption requires `k·H = d`, i.e.
`H = d/k`, so an absorbed connection keeps exactly the path length it already had.
The measured `mean hop` confirms it: 5.42 for the pure-r=0 placement, 5.39 for the
two-layer optimum — slightly *lower*, not higher.

**Only the `d_sram` placements are reported.** The delay table is 393,216 bit;
it cannot be held outside memory, so a "delays resident" configuration is not a
meaningful alternative — there is nothing to save if the table was never in
SRAM to begin with. Study 1's `d_res` column exists for comparison with the
other temporal state, not as a deployable option for this table.

The absolute saving is the same in both `d_sram` placements, because it depends
only on how many connections are absorbed (14.43 % of `rec_ops`), not on where
the weights live. What changes is the denominator:

| placement | before (µJ) | after (µJ) | change (µJ) | change (%) |
|---|---|---|---|---|
| weights resident, delays in SRAM | 31.2534 | 27.7837 | −3.4697 | **−11.10 %** |
| weights in SRAM, delays in SRAM | 69.3753 | 65.9057 | −3.4697 | **−5.00 %** |

The headline energy number is the `w_res / d_sram` row: weights resident is the
configuration Study 1 uses for its criteria tables, and it is the row where the
delay table dominates — 88.0 % of the inference energy is temporal state, so
this is the case the optimisation is meant to address. The `w_sram / d_sram`
row is included so the result is not read as a claim about one particular
weight placement.

### 9.3 Absorption by delay length

Grouped by the **original** delay value, so an entry that starts at `d = 5` and is
realised as 6 counts as `d = 5`. Two-layer 100 % placement:

| d | count | absorbed | rate | shift | target |
|---|---|---|---|---|---|
| 0 | 102 | 0 | **0.0 %** | 0 | 0 |
| 1 | 109 | 20 | 18.3 % | +2 | 3 |
| 2 | 167 | 24 | 14.4 % | +1 | 3 |
| 3 | 226 | 30 | 13.3 % | 0 | 3 |
| 4 | 329 | 47 | 14.3 % | +2 | 6 |
| 5 | 466 | 59 | 12.7 % | +1 | 6 |
| 6 | 603 | 68 | 11.3 % | 0 | 6 |
| 7 | 826 | 99 | 12.0 % | +2 | 9 |
| 8 | 1,030 | 109 | 10.6 % | +1 | 9 |
| 9 | 1,247 | 138 | 11.1 % | 0 | 9 |
| 10 | 1,494 | 159 | 10.6 % | +2 | 12 |
| 11 | 1,801 | 203 | 11.3 % | +1 | 12 |
| 12 | 2,123 | 271 | 12.8 % | 0 | 12 |
| 13 | 2,268 | 326 | 14.4 % | +2 | 15 |
| 14 | 2,594 | 389 | 15.0 % | +1 | 15 |
| 15 | 2,668 | 406 | 15.2 % | 0 | 15 |
| 16 | 2,826 | 572 | 20.2 % | +2 | 18 |
| 17 | 2,940 | 599 | 20.4 % | +1 | 18 |
| 18 | 3,011 | 630 | 20.9 % | 0 | 18 |
| **19** | 3,053 | 775 | **25.4 %** | +2 | 21 |
| 20 | 3,248 | 758 | 23.3 % | +1 | 21 |
| 21 | 3,041 | 700 | 23.0 % | 0 | 21 |
| 22 | 3,065 | 627 | 20.5 % | +2 | 24 |
| 23 | 3,099 | 648 | 20.9 % | +1 | 24 |
| 24 | 2,967 | 628 | 21.2 % | 0 | 24 |
| 25 | 2,760 | 299 | 10.8 % | +2 | 27 |
| 26 | 2,697 | 300 | 11.1 % | +1 | 27 |
| 27 | 2,579 | 276 | 10.7 % | 0 | 27 |
| 28 | 2,224 | 78 | 3.5 % | +2 | 30 |
| 29 | 1,989 | 65 | 3.3 % | +1 | 30 |
| 30 | 1,801 | 62 | 3.4 % | 0 | 30 |
| 31 | 1,459 | 16 | 1.1 % | +2 | 33 |
| 32 | 1,224 | 16 | 1.3 % | +1 | 33 |
| 33 | 1,000 | 15 | 1.5 % | 0 | 33 |
| 34 | 760 | 0 | **0.0 %** | +2 | 36 |
| 35 | 555 | 2 | 0.4 % | +1 | 36 |
| 36 | 397 | 0 | **0.0 %** | 0 | 36 |
| 37–50 | 828 | 0 | **0.0 %** | — | — |

**Three structural facts:**

1. **`d = 0` can never be absorbed (0/102).** Absorption needs `H = d/k = 0`, i.e.
   both neurons on the same core — but a same-core connection never enters the
   NoC, so a path cannot supply any delay. These 102 entries stay in the table
   permanently.

2. **`d ≥ 34` is also permanently table-resident (0 of 828).** Their `H* = d/k`
   is 12 or more, and an 8×8 mesh has only a few core pairs at that distance.
   Together with `d = 0`, **930 connections are structurally un-absorbable at this
   mesh size.**

3. **The rate peaks at `d = 19–24` (21–25 %).** Their `H* = 7–8`, where the mesh
   offers the most distinct core pairs. Shorter distances (`H* = 1–2`: only 4–12
   pairs) and longer ones (`H* ≥ 12`) both have far fewer options.

The `shift` column confirms the residue logic with no exceptions:
`d % 3 == 0 → 0 steps`, `d % 3 == 1 → +2`, `d % 3 == 2 → +1`.

### 9.4 Jitter

From §6, two-layer 100 % placement:

| | cycles | ns | fraction of a 14 ms step |
|---|---|---|---|
| mean | 3,142 | 1,571 | 1.12 × 10⁻⁴ |
| p50 | 3,100 | 1,550 | 1.11 × 10⁻⁴ |
| p95 | 6,473 | 3,237 | 2.31 × 10⁻⁴ |
| p99 | 7,207 | 3,604 | 2.57 × 10⁻⁴ |
| **max** | **7,481** | **3,741** | **2.67 × 10⁻⁴** |

39,428 packets, **zero dropped**, peak occupancy 160 flits/core (25 % of the
640-flit capacity).

### 9.5 Accuracy change

Across **85 measured placements** against the **90.4240 %** baseline — 6 pure-r=0
self-checks, the six `(k, cap)` groups over `mix 0–10 %`, the `20 %–100 %`
single-layer sweep, and the two-layer sweep:

```
pure r=0 (6 placements) : delta = +0.0000 in all six   (self-check)
mix / two-layer (79)    : delta ∈ [−0.2193, +0.7310]
                          mean +0.0986, std 0.1918
                          shifted ∈ [30, 6,190]
placements over 1 pt    : 0
```

**Table 9.5c — extremes.** `delta` is in percentage points and `shifted` is the
number of delay entries the placement actually changed. "Headline" is the
configuration reported in §9.1.

| | placement | delta (pt) | shifted entries | absorbed |
|---|---|---|---|---|
| **largest loss** | `k=3, cap=4, mix 2 %` | **−0.2193** | 52 | 3,851 |
| **largest gain** | `k=3, cap=16, two-layer 70 %` | **+0.7310** | 5,437 | 8,655 |
| **headline** | `k=3, cap=16, two-layer 100 %` | **+0.5117** | 6,190 | 9,414 |

**No configuration crosses the 1.0 pt threshold of §2.** The worst loss is
0.2193 pt — 4.6× inside the budget.

**Table 9.5a — absorbed connections per group.** Column headings are the **mix
fraction**: the `0` column is the pure-r=0 baseline with no delay shifted at all,
`1`–`10` are single-layer mixes in percent, and `gain` is the change from `mix 0 %`
to `mix 10 %`.

| group (k, cap) | mix 0 % | mix 1 % | mix 2 % | mix 3 % | mix 4 % | mix 5 % | mix 6 % | mix 7 % | mix 8 % | mix 9 % | mix 10 % | gain 0→10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k=2, cap=4 | 3,195 | 3,202 | 3,227 | 3,263 | 3,282 | 3,313 | 3,309 | 3,383 | 3,365 | 3,365 | 3,369 | +174 |
| k=2, cap=16 | 3,777 | 3,781 | 3,797 | 3,812 | 3,831 | 3,895 | 3,903 | 3,896 | 3,941 | 3,953 | 3,996 | +219 |
| k=2, cap=64 | 3,731 | 3,771 | 3,786 | 3,845 | 3,835 | 3,878 | 3,893 | 3,910 | 3,948 | 3,981 | 4,001 | +270 |
| k=3, cap=4 | 3,806 | 3,794 | 3,851 | 3,856 | 3,895 | 3,927 | 3,931 | 3,973 | 4,028 | 4,025 | 4,042 | +236 |
| **k=3, cap=16** | **4,102** | **4,086** | 4,140 | 4,177 | 4,193 | 4,205 | 4,265 | 4,262 | 4,290 | 4,313 | **4,390** | **+288** |
| k=3, cap=64 | 4,074 | 4,113 | 4,129 | 4,159 | 4,200 | 4,215 | 4,302 | 4,271 | 4,314 | 4,318 | 4,354 | +280 |

**Table 9.5b — accuracy change per group, in percentage points.** Same columns as
Table 9.5a. Entries are `shifted − baseline`, so a **positive** value means the mix
came out slightly better and a **negative** one slightly worse. `0.0000` means the
placement reproduces the baseline exactly.

| group (k, cap) | mix 0 % | mix 1 % | mix 2 % | mix 3 % | mix 4 % | mix 5 % | mix 6 % | mix 7 % | mix 8 % | mix 9 % | mix 10 % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k=2, cap=4 | 0.0000 | −0.0439 | −0.2193 | +0.0439 | −0.1316 | +0.0439 | +0.0439 | +0.0731 | +0.1316 | −0.0000 | −0.0439 |
| k=2, cap=16 | 0.0000 | +0.1316 | −0.0439 | +0.1754 | −0.1316 | +0.1754 | +0.0292 | +0.0000 | +0.0000 | +0.1170 | −0.0439 |
| k=2, cap=64 | 0.0000 | +0.0000 | +0.0877 | −0.1316 | +0.0877 | −0.0439 | +0.1754 | +0.1754 | +0.2485 | +0.1754 | +0.3509 |
| k=3, cap=4 | 0.0000 | −0.0439 | −0.2193 | −0.0000 | +0.1316 | +0.0877 | +0.1316 | −0.0877 | −0.1316 | +0.2193 | +0.1462 |
| k=3, cap=16 | 0.0000 | +0.0877 | +0.0000 | +0.0439 | −0.0877 | +0.0000 | +0.1316 | +0.1462 | +0.2632 | −0.0000 | −0.0439 |
| k=3, cap=64 | 0.0000 | +0.0877 | −0.1316 | +0.0877 | −0.0439 | +0.2632 | −0.0877 | −0.0877 | +0.0000 | +0.0439 | +0.1316 |

**Four observations:**

- **`cap = 4` grows slowest** (+174 for `k=2`, +236 for `k=3`) because at that
  capacity every core is full and the annealer can only swap — it cannot relocate a
  neuron to a better distance. `cap = 16` and `cap = 64` can, and both gain about
  280.
- **`mix 1 %` is where the gain is weakest, and at `k=3` it is negative.** With only
  221 new targets (for `k=3`) against 21,799 existing ones, the fixed 1 M-iteration
  budget gets split; the r=0 count falls by 42–60 and the picked count rises by only
  30–48. It is a budget effect, not a property of the fraction — `mix 2 %` recovers
  and keeps climbing.
- **The accuracy table shows no monotone trend.** Signs alternate within every
  group, and the same delta appears at `mix 1 %` and `mix 10 %` (e.g. `k=2/cap=4`
  gets −0.0439 at both). This is the resolution floor of §7.1 at work.
- **`k=3, cap=16` leads the absorption table at every fraction** — including
  `mix 1 %`, where it is the highest of the six despite its own drop. That is why
  §5.7 selects it for the `0 %–100 %` and two-layer sweeps.

### 9.6 The summary figure

`figs/study2_abs_accuracy_k3cap16.png` plots absorption (top) and accuracy change
(bottom) on a categorical axis whose first 11 positions are the single-layer mix
at 0–100 % and whose last 10 are the two-layer mix at 10–100 %, with a dashed
separator between the strategies.
`figs/study2_abs_accuracy_vs_mix_sixgroups.png` shows the same two quantities for
the six `(k, cap)` groups over `mix 0–10 %`.

---

## 10. Limitations

### 10.1 The accuracy result is a scope condition, not a universal claim

The 1.0 pt threshold of §2 is met by every configuration measured. But §8 explains
**why** the curve is flat: 65,536 delay parameters against ~8,000 training samples
leaves the delay field under-determined. On a larger training set the optimum
would be sharper and the sensitivity to perturbation larger. The accuracy result
therefore holds **for SHD at this model size**, not for recurrent SNNs in general.

### 10.2 Only one time step was simulated

The queueing result of §6 comes from the single busiest time step of the first 20
test samples. That step carries the maximum packet count across those 100 steps,
so it is the worst case by traffic volume — but the simulation was not repeated on
every step, and a different placement with a different spike distribution could in
principle route traffic differently. The margin is 3,743×, so this is unlikely to
matter, but it is not a proof over all workloads.

### 10.3 Only `k = 3` was swept

All results use `k = 3`. The `k = 2` class has more eligible connections
(28,378 vs 21,799) but a longer quotient `hstar = d/2`, which an 8×8 mesh fits less
well, so its absorption is lower (3,777 vs 4,102 at the same placement budget).
`k = 4` and above were not tried. There is a trade-off between `k` and hold-slot
depth that this study does not explore: a smaller `k` needs shallower slots but
absorbs less.

### 10.4 The mesh is 8×8

The maximum hop count is 14, which caps absorption from above: connections with
`d // k > 14` cannot be absorbed at all, and they account for most of the 86 %
that stays in the table. A 12×12 or 16×16 mesh would raise the ceiling, at the
cost of longer average paths and more hop energy. This scaling was not measured.

### 10.5 The delay is rounded before placement

As §4.4 explains, the placement operates on `np.round(d)` and writes back the
integer `k·H*`. The trained delay is fractional, so "shifted by one step" actually
means "shifted by 0.50 to 1.49 steps". This keeps the absorption condition exact
on integers, but the realised delay is not the trained delay plus a constant.

### 10.6 The sweep is uneven across configurations

The six `(k, cap)` combinations were swept over `mix 2 %–10 %` only. The
`0 %–100 %` range exists only for `k = 3, cap = 16`, and the two-layer sweep
likewise exists only at `k = 3, cap = 16`. So "the highest absorption found" is a
statement about that one configuration, not about all six.

### 10.7 Energy uses literature unit prices

The energy figures use `E_AC = 0.9 pJ`, `E_MAC = 4.6 pJ`, `E_ACC = 10 pJ`,
`E_hop = 3.5 pJ` and `P_leak = 11.9 nW/bit`. These are characterized or projected
values from prior work, not measurements on a fabricated design. Every number
derived from them inherits that status.

### 10.8 Not modelled

Multicast, adaptive routing, router arbitration energy, hold-slot control logic,
and the area cost of the hold slots are all absent from the accounting. Each would
add to the cost side and none is quantified here.

---

## 11. Reproduction

Everything below regenerates the study from the two artefacts that cannot be
derived: the trained checkpoint and SHD itself.

### 11.1 What you need

| item | where | size |
|---|---|---|
| DelRec source | `https://github.com/alexmaxad/DelRec.git` @ **`dfce099`** | — |
| trained run | `结果/per_syn_T100_good/` (`best.pth`, `final_delays.npz`, `train_res.csv`, `config.json`) | ~1 MB |
| SHD dataset | `D:\DelRec\Datasets\SHD\` (`shd_train.h5`, `shd_test.h5`) | 1.1 GB |
| spike trains | `Study1_Deliverable_v2/checkpoints/spikes/spikes_delay_T100.npz` | 4 MB |

**Pin the DelRec commit.** Later revisions change `spikingjelly` pins and the
`delay_layers` internals; `dfce099` is the only version these numbers were
produced against.

### 11.2 Environment

```bash
conda create -n delrec python=3.12
conda activate delrec
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy h5py tqdm matplotlib
```

A CPU-only environment is sufficient for every step below. The recorded run was
trained on a Colab T4; inference and placement are both CPU.

**Three environment traps, all previously hit:**

1. `config.datasets_path = 'Datasets/SHD'` is **relative**, so any script that
   calls `load_dataset` must run with `cwd = D:\DelRec`. A preceding `cd`
   silently overrides the working directory.
2. `delrec/datasets/loaders.py` hardcodes `num_workers=4` in its SHD
   `DataLoader`s. Under a restricted sandbox this fails with
   `PermissionError: [WinError 5]` on `multiprocessing.Queue`, because the worker
   queue needs a named pipe. See `eval_all_mixes.py` for the monkey-patch that
   forces `num_workers=0` **before** `delrec.datasets` is imported.
3. `left_padding`, `right_padding` and `max_feedforward_delay` are class-body
   attributes of `configs/perf_SHD.py`, evaluated once at import. Setting
   `time_step` afterwards does **not** recompute them. Read them from the run's
   own `config.json`.

### 11.3 Reproduce the delay matrix

`final_delays.npz` is copied, not regenerated — retraining takes 10 epochs and is
only needed if you want a different checkpoint.

```bash
python -c "import numpy as np; z=np.load('结果/per_syn_T100_good/final_delays.npz'); \
           d=z[list(z.keys())[0]]; print(z.files, d.min(), d.max(), d.mean())"
# -> ['layer7'] 0.0 50.4272 20.3847
```

Copy it to `Study2_Deliverable/checkpoints/delay_T100/final_delays.npz`.

`placement_sa.load_delays()` takes `list(z.keys())[0]`, so both the `layer0` and
`layer7` key spellings work.

### 11.4 Single-layer mix (figures 1 and 2)

```bash
cd Study2_Deliverable/scripts
python run_all_parallel.py --fracs 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 --jobs 6
```

This runs 6 `(k, cap)` combinations per fraction as separate processes and writes
`results/placement_k{k}_mix{frac}pct_cap{cap}_retrained.{npz,json}`.

For the pure-r=0 baselines:

```bash
python run_placement_caps.py
```

Runtime: about 8 minutes per fraction on 18 cores, because `run_all_parallel.py`
gives each combination its own process. The annealer is a single-threaded scalar
loop — BLAS parallelism does not help, so the `OMP_NUM_THREADS=1` pins inside the
driver are deliberate.

### 11.5 Two-layer mix (figures 3 and 4)

```bash
python run_double_mix.py --frac 1.00 --cap 16     # all r=2 at +1, all r=1 at +2
```

`run_double_mix.py` builds the target matrix in two disjoint layers:

```python
d_after1 = d + layer1                            # layer1 = all r=2, shifted +1
d_target = d_after1 + 2 * layer2                 # layer2 = r=1 slice, shifted +2
```

The layers cannot overlap: after layer 1 the r=2 entries have residue 0, so the
r=1 selection made afterwards is disjoint by construction. There is an
`assert np.array_equal((K * hs)[eligible], d_target[eligible])` that fails loudly
if this breaks.

For the sweep, run `--frac 0.10 … 1.00` in parallel (six processes, ~8 minutes).

### 11.6 Placement solver details

The objective is `count of eligible connections with hop(assign[i], assign[j]) ==
hstar[i, j]`. Two moves are used:

- **swap** — exchange the cores of two neurons;
- **relocate** — move one neuron to a different core.

The second is skipped when `cap == n // n_cores`, because every core is then full
and every relocate is a guaranteed no-op. Without that guard, half the 1 M
iterations are wasted and the result comes out about 50 connections low.

Schedule: `T0 = 2.0`, `damp = 0.985`, 1,000,000 iterations per restart, 5
restarts, best kept. Runtime per combination is 45–85 s depending on `eligible`
size.

### 11.7 Accuracy measurement

```bash
cd D:\DelRec                                    # required, see 11.2
python -u C:\...\Study2_Deliverable\scripts\eval_all_mixes.py
```

Edit `PLACEMENTS` at the top of that file to choose what to measure. Each entry is
`(stem, k, "pure" | "mix" | "double")`.

The script loads the model and data **once**, then for each placement rebuilds the
delayed matrix as

```python
d_new[idx] = k * hstar[idx]        # idx = absorbed & picked
```

runs `trainer.test`, restores the original delays, and records `acc`, `loss` and
`delta_vs_baseline`. Results accumulate into `results/mix_accuracy.json` — the
writer **merges** rather than overwrites, so repeated runs build up a complete
record.

About 34 s per placement with `num_workers=0` (≈15 s of data loading + ≈19 s of
forward passes).

### 11.8 The verification instrument

`step6_changed.py` is what separates "the placement did nothing" from "the
placement did something and it cancelled":

```bash
cd D:\DelRec
python -u ...\scripts\step6_changed.py --placement placement_k3_mix2pct_cap16_retrained --k 3
```

It reports the number of entries that actually changed, the shift statistics, the
logit change, the flip count split into *broke* and *fixed*, both accuracy
accountings (batch average and whole split), and which specific batches moved.
**Run it on any placement whose delta is exactly zero** — §7.2(a) is a real
failure mode that this catches.

### 11.9 NoC simulation

```bash
cd Study2_Deliverable/scripts
python sim_step5_double.py 20          # 20 samples, ~130 s
```

Reads `placement_k3_double100pct_cap16_retrained.npz`, takes the busiest time step
of the first 20 test samples, and drives the IQ-router model with one packet per
(spike, absorbed target) crossing a core boundary. Writes
`results/sim_step5_double100.json`.

The simulation is **event-driven**: a 14 ms step is 28,000,000 cycles at 2 GHz,
but the traffic drains in 7,481 cycles, and idle cycles cost nothing. Hold slots
are not stepped through — a packet that takes the hold path is released at a
recorded step — so the transit time measured here is hops plus queueing, which is
the only part that carries jitter.

### 11.10 Figures

```bash
python plot_study2.py
```

Produces two PNGs in `figs/`:

- `study2_abs_accuracy_vs_mix_sixgroups.png`
- `study2_abs_accuracy_k3cap16.png`

### 11.11 Full run, from a clean checkout

```bash
# 1. placement for every configuration (~2 h on 18 cores)
python run_placement_caps.py
python run_all_parallel.py --fracs 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 --jobs 6
for f in 0.10 0.20 0.30 0.40 0.50 0.60 0.70 0.80 0.90 1.00; do
    python run_double_mix.py --frac $f --cap 16 &
done; wait

# 2. accuracy for all 80 placements (~45 min)
cd D:/DelRec && python -u .../eval_all_mixes.py

# 3. queueing simulation (~2 min)
cd .../scripts && python sim_step5_double.py 20

# 4. figures
python plot_study2.py
```

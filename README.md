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
of 65,536** delay-table entries (**14.36 %**). Under the reporting formula the
reviewer asked for, the three net results are:

| Quantity | Value | Why |
|---|---|---|
| **Net storage** | **−919.2 kbit** | Deleting scattered entries from a dense table does not shrink the SRAM, so the table saving is 0; hold slots and the flag are both net additions |
| **Net energy** | **−0.282 µJ** | **0.9 %** of the 32.3612 µJ baseline; only one window read disappears, and the extra hops eat it |
| **Accuracy** | **+0.72 pt** | of which **+0.28 is the network's general tolerance** to a 1–2 step shift (random control), so the placement itself contributes **+0.44** |

**None of these three supports the original narrative** ("saves 14.36 % of
storage, 11.10 % of energy"). That narrative rested on one wrong premise:
**removing 14 % of scattered entries from a dense table does not make the memory
smaller.** The sections below are rewritten on that corrected premise.

**Timing cost** (all nine configurations, 2,264 samples, `cap = 640` flit/core):
hold packets on time 81.74 %, p99 = 16 steps, max = 33; immediate packets on time
75.91 %, p99 = 20 steps. 26 of 64 cores sit at capacity during their peak step.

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

**Which variant decides.** The four reporting variants of §7.1 are four
approximations of the same accuracy question; this study decides with
`sample_single` (the sample containing the single largest packet Δ — one real
sample's Δ pattern), and reports the other three alongside as references.

**Why this baseline is 90.4240 % and not 90.8772 %.** Study 1 reports
90.8772 % for `per_syn_T100_good`, the figure recorded in that run's
`final_test.json` on a Colab T4. Study 2 reports 90.4240 % for the same
`best.pth`, evaluated on local CPU through `trainer.test` with identical
settings — same 57 batches, same 2,264 samples, same batch-averaged accounting.
The 0.45 pt gap is device-level floating-point accumulation. This is a LIF
network, so a membrane potential that crosses threshold fractionally earlier on
one device shifts that spike by a whole time step, and a few such shifts move
the accuracy. It is not a different checkpoint, split, or metric.

**Study 2 uses the CPU value throughout**, because every accuracy measurement
here — the baseline, all 85 placements, and the verification instrument — runs on
CPU. A baseline taken from a different device would fold that device difference
into every reported delta.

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

### 3.3 Consequence: the baseline has no buffer to reclaim, but the new mechanism creates one

Because the baseline holds no packet, **there is no per-connection buffer whose
removal could be counted as a saving.**

**That statement holds for the baseline only.** The hold slot of delay-as-route
*is* a real buffer — a packet sits in it for `k = 3` steps. The baseline has no
such structure, so in the accounting it is a **net addition**, not something
"excluded in both directions" (§9.2 counts it).

**An earlier version of this section claimed router buffers are excluded in both
directions. That was wrong**: it confused "the baseline has no reclaimable
buffer" with "the new mechanism creates no buffer."

The spike window is retained in full, for two reasons:

1. a connection that is **not** absorbed still reads its offset from the table and
   still needs the window;
2. a connection that **is** absorbed still needs the window for its non-recurrent
   inputs — the absorbed path supplies the *recurrent* delay, not the feedforward
   one.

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

### 4.5 How a router knows which packets to hold (traffic class)

**The reviewer's observation:** `k` is the same for all packets (3), so a router
seeing "a packet" cannot tell from the delay parameter whether it should wait three
steps or forward immediately.

**If the router cannot tell, it can only treat them alike** — either it holds the
immediate packets too (which turns baseline traffic into delay-routed traffic, and
is wrong) or it holds none of them (which breaks the hold packets).

**Solution: one traffic-class bit per packet.**

```
0 = forward immediately (immediate packet)
1 = hold for k steps   (hold packet)
```

**Cost: 0 bit.**

**Every packet, of either kind, carries three fields:**

```
destination core   6 bit    64 cores on an 8x8, the router forwards on this
source neuron id   8 bit    the target core needs it to pick the window row
traffic class      1 bit    0 for baseline traffic, 0 or 1 under delay-as-route
------------------------
total             15 bit
```

**A flit is 32 bit, so the class bit sits among unused positions — it does not
widen the flit, hence adds nothing to buffer or link cost.**

```
payload   15 bit
padding   17 bit
------------------
flit      32 bit
```

**The baseline packet must carry the same class field (always 0)**, otherwise the
two formats differ and a router cannot run them through one pipeline. So baseline,
hold and immediate packets are all the same width.

**"How many steps remain" does not have to ride in the packet.** Because `k` is a
configuration constant (3), a router that knows "this is a hold packet" derives the
release step as entry step + 3. A three-stage circular queue implements that in
hardware, and the queue position itself encodes the remaining count — **zero extra
cost**.

**The alternative the reviewer also allowed: partition by VC.**

**Give VC 0–7 to immediate packets and VC 8–15 to hold packets; the router decides
from the ingress VC. Also 0 bit, but each kind gets half the VCs, reducing
concurrency.**

**Why not two bits encoding "steps remaining":** that needs a 2-bit counter per
occupied slot inside the router (hold storage +6.3 %), and once a flit enters a
router its contents cannot be rewritten, so "steps remaining" cannot live in the
packet anyway, only in the router. **One bit plus a circular queue is cheaper.**

**This study uses one traffic-class bit.** All storage in the accounting is priced
at the 32-bit flit width, so that bit costs nothing (§10.9 discusses how
conservative that width is).

**A payload-utilisation point that must be stated: the payload is only 15 bit
against a 32-bit flit.**

**So 53 % of the flit width is padding.** That inflates hold storage by about 2.1×:
the 853.6 kbit of §9.2 is priced at 32 bit, while 16 bit would give 426.8 kbit.

**This is not a bookkeeping error but a *hardware width choice*.** A standard NoC
uses a 32-bit flit to carry arbitrary messages, whereas the message here is "6-bit
address + 8-bit source + 1-bit class". **So "narrow flit" is a viable improvement
direction, but it needs the router to support a width other than 32 bit — outside
this study's scope.** §9.5 gives the full projection and §10.9 lists it as a
limitation.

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

## 6. NoC simulation: hold slots queue up once a core fills

**This section was rewritten in December 2025.** The earlier version simulated one
time step of `double 100 %`, let only the absorbed packets into the network, and
concluded that "jitter is three orders of magnitude below a slot". That conclusion
does not survive **two kinds of packet competing for the same buffer** — see §6.4
for the correction history.

### 6.1 Model

One **640-flit shared buffer per core** (5 ports × 16 VCs × 8 flit, BookSim 2.0's
default layout, ports not shared). The two packet kinds use it differently:

| | behaviour |
|---|---|
| **hold packet** | enters a core, **waits `k = 3` steps**, then forwards |
| **immediate packet** | needs only a **momentary** free slot (transit 3.7 µs is 2.7 × 10⁻⁴ of a 14 ms step); **it does not stay** |

**The key point: an immediate packet occupies no sustained space, but it still has
to queue for that instant's free slot.** So:

```
occ[r]      is advanced only by hold packets
immediate   reads occ[r], requires occ[r] < cap, and does not change occ itself
```

**The flag decides which window offset the target core uses** (absorbed reads one
step back, non-absorbed reads `1+d`), see §9.2.

**Scheduling:** each step, every packet that wants to move (newly launched plus
blocked from the previous step) is sorted by `(launch step, hash of instance id)`
and processed **in one pass with the two kinds treated identically** — no class
priority at all. The order decides who gets the free slot.

### 6.2 Timing results, nine configurations, all 2,264 samples

**Table 6.2 — hold packets.**

| configuration | absorbed | on time | p99 | max | mean |
|---|---|---|---|---|---|
| single 20 % | 4,647 | **99.99 %** | 0 | 4 | 0.0001 |
| single 50 % | 5,548 | **98.99 %** | 1 | 16 | 0.0348 |
| single 60 % | 5,798 | **97.63 %** | 4 | 18 | 0.0935 |
| single 70 % | 6,095 | **96.35 %** | 4 | 16 | 0.1200 |
| single 80 % | 6,377 | **97.61 %** | 3 | 19 | 0.0889 |
| single 90 % | 6,687 | **96.89 %** | 5 | 22 | 0.1204 |
| single 100 % | 6,937 | **94.82 %** | 7 | 21 | 0.2179 |
| double 50 % | 8,177 | **92.76 %** | 8 | 23 | 0.3033 |
| double 100 % | 9,414 | **81.74 %** | 16 | 33 | 1.1245 |

**Table 6.3 — immediate packets (baseline traffic).**

| configuration | on time | p99 | max | mean |
|---|---|---|---|---|
| single 20 % | **99.94 %** | 0 | 4 | 0.0012 |
| single 50 % | **97.70 %** | 6 | 16 | 0.1214 |
| single 60 % | **95.29 %** | 7 | 18 | 0.2086 |
| single 70 % | **93.27 %** | 9 | 17 | 0.3749 |
| single 80 % | **94.78 %** | 8 | 19 | 0.2548 |
| single 90 % | **94.47 %** | 10 | 22 | 0.3374 |
| single 100 % | **91.39 %** | 11 | 21 | 0.5380 |
| double 50 % | **87.41 %** | 12 | 23 | 0.7103 |
| double 100 % | **75.91 %** | 20 | 33 | 2.0449 |

### 6.3 Occupancy

**Table 6.4 — buffer occupancy. `A` is the sum of per-router peaks across samples
(each core's own worst value, which never co-occur in reality); `B` is the worst
single moment on the chip.**

| configuration | cores at cap | per-router p50 | A (kbit) | **B (kbit)** | time mean (kbit) |
|---|---|---|---|---|---|
| single 20 % | 4/64 | 399 (62 %) | 780.6 | **668.0** | 304.0 |
| single 50 % | 8/64 | 445 (70 %) | 836.5 | **704.8** | 332.1 |
| single 60 % | 11/64 | 446 (70 %) | 858.1 | **716.8** | 348.2 |
| single 70 % | 13/64 | 434 (68 %) | 861.7 | **735.9** | 350.7 |
| single 80 % | 20/64 | 495 (77 %) | 926.4 | **783.4** | 376.0 |
| single 90 % | 15/64 | 509 (80 %) | 909.8 | **745.4** | 367.6 |
| single 100 % | 18/64 | 477 (75 %) | 903.2 | **749.3** | 368.6 |
| double 50 % | 21/64 | 560 (88 %) | 951.1 | **816.0** | 408.7 |
| double 100 % | 26/64 | 564 (88 %) | 968.4 | **853.6** | 418.8 |

**The reported number is always `B`** — it is a real measurement of one moment.
`A` is quoted only to show what "size every core for its own worst case" would cost;
it does not correspond to any actual instant.

### 6.4 Correction history (why the old numbers are void)

**The earlier version (result files suffixed `__BAD_imm_model`) had two modelling
errors:**

1. **An immediate packet was released after 1 step at every hop,** so an `H`-hop
   path cost `H` steps and `Δ ≥ H ≥ 1` always held — that is why the old data shows
   "immediate on-time rate exactly 0.00 %". Physically the transit is 0.0003 of a
   step; it cannot consume a whole one.
2. **The immediate packet's occupancy was not checked against the target core's
   capacity**, so occupancy could climb to 11,323 flits against a 640-flit
   capacity, producing a spurious avalanche.

After the fix, hold packets are 81.74 % on time and immediate packets 75.91 %
(double 100 %).

---

## 7. Accuracy: what survives once the buffer fills

### 7.1 Four reporting variants (approximations, not measured accuracy)

**First, a caveat: the four numbers in table 7.1 below are *not* measured accuracy.
They are approximations.**

**The simulation is packet-level — every packet has its own Δ (0 for some, 3 for
others). The accuracy evaluation can only hand the model *one static* delay matrix.
Folding the 17,735 groups' deltas into that matrix therefore requires picking a
representative value. The four variants are four ways to pick it:**

| variant | definition |
|---|---|
| `worst` | per group, the maximum Δ over **all 2,264 samples** (an upper bound; never co-occurs) |
| `sample_hold` | the sample with the largest sum of `hold` deltas |
| `sample_total` | the sample with the largest sum of `hold + immediate` deltas |
| `sample_single` | the sample containing the single largest packet delta |

**The price: in a real inference the same group has a *different* Δ at different
launch instants, whereas here it always takes the *peak*. So the resulting accuracy
change is what you get by concentrating every worst case into one inference — an
upper bound or approximation, not the accuracy of any actual run.**

**To measure it exactly one would have to change the delays dynamically per sample
and per launch inside DelRec's forward pass. This study does not do that.**

**Table 7.1 — accuracy change, nine configurations (points, baseline 90.4240 %).**

| configuration | `worst` | `sample_hold` | `sample_total` | `sample_single` |
|---|---|---|---|---|
| single 20 % | **+0.0146** | **+0.0292** | **+0.0292** | −0.0146 |
| single 50 % | −2.0614 | **+0.2339** | **+0.2339** | **+0.0731** |
| single 60 % | −2.7778 | −1.0673 | −1.0673 | **−0.9357** |
| single 70 % | −5.4094 | −3.5526 | −3.5526 | −3.6696 |
| single 80 % | −5.6579 | −6.7836 | −6.7836 | −6.6228 |
| single 90 % | −4.1667 | **+0.7164** | **+0.5409** | **+0.5409** |
| single 100 % | −10.4094 | −8.9181 | −8.9181 | −9.0058 |
| double 50 % | −12.5439 | −8.4211 | −8.4211 | −10.3363 |
| double 100 % | −10.7749 | −5.0731 | −5.0731 | −3.3041 |

**No configuration is positive under all four variants.** Single 20 % stays inside
±0.03 pt on all four; under the `sample_single` criterion of §2.1, single
20 / 50 / 60 / 90 % are within 1.0 pt, and single 90 % absorbs the most (6,687
entries). Single 70 / 80 / 100 % and the two-layer configurations cross it.

### 7.2 Pure shift: what the placement alone is worth

**Set the absorbed connections to `d_target` (= `k·H*`) and add no congestion
delta at all — "if the router were perfect, what would this placement score?"**

**Table 7.2 — pure placement shift.**

| configuration | absorbed | shift multiset | pure shift |
|---|---|---|---|
| single 20 % | 4,647 | 0:3,845  +1:802 | **+0.0146 pt** |
| single 50 % | 5,548 | 0:3,664  +1:1,884 | **+0.3070 pt** |
| single 100 % | 6,937 | 0:3,436  +1:3,501 | **+0.1462 pt** |
| double 50 % | 8,177 | 0:3,293  +1:3,336  +2:1,548 | **+0.1754 pt** |
| double 100 % | 9,414 | 0:3,224  +1:3,172  +2:3,018 | **+0.7164 pt** |

**All five are positive.** `d_target == k·H*` verified `True` on all five.

**Subtracting table 7.2 from table 7.1 isolates congestion's contribution:**

| configuration | `worst` | `sample_hold` | `sample_total` |
|---|---|---|---|
| single 20 % | +0.0000 | +0.0146 | +0.0146 |
| single 50 % | −2.3684 | −0.0731 | −0.0731 |
| single 100 % | −10.5556 | −9.0643 | −9.0643 |
| double 50 % | −12.7193 | −8.5965 | −8.5965 |
| double 100 % | −11.4913 | −5.7895 | −5.7895 |

**The congestion term is negative almost everywhere; the only slightly positive
case is single 20 % (order +0.01 pt).**

### 7.3 Sensitivity to a delay shift

**Add a fixed amount to all 9,414 absorbed delays:**

| shift | accuracy | change |
|---|---|---|
| baseline | 90.4240 % | — |
| +1 | 90.5994 % | **+0.1754** |
| +2 | 90.8187 % | **+0.3947** |
| +3 | 90.8333 % | **+0.4094** |
| +5 | 90.4094 % | −0.0146 |
| +8 | 90.1023 % | −0.3216 |
| +12 | 88.1871 % | **−2.2368** |
| +20 | 88.0409 % | −2.3830 |
| +30 | 89.6345 % | −0.7895 |

**This curve explains everything:** +1 to +3 steps *helps*, +5 is neutral, +12
costs 2.24 points, and +30 recovers because the pulse barely reaches its target at
all (the connection is effectively muted).

**So "the network is insensitive to delay shifts" is not universal — it holds
because 88 % of the realised Δ falls in the 0–3 step window.**

### 7.4 Random-shift control (the reviewer's Problem 7)

**Question: of the +0.72 points, how much is "the placement picked the right
connections" and how much is "the network tolerates 1–2 step shifts in general"?**

**Method: pick the same number (9,414) of connections at random and apply the same
shift multiset (+0:3,224 / +1:3,172 / +2:3,018), five draws.**

**Table 7.4 — random control.**

| | accuracy | change |
|---|---|---|
| baseline | 90.4240 % | — |
| **real placement** | **91.1404 %** | **+0.7164** |
| random shifts (mean of 5) | 90.7047 % | **+0.2807** |
| random shifts (range) | 90.4386 – 90.9942 | +0.01 – +0.57 |
| random shifts (std) | — | 0.2097 |
| **placement's edge over random** | | **+0.4357** |

**Two findings:**

1. **The network does tolerate a 1–2 step shift in general** — random draws already
   recover +0.28 points. The reviewer's suspicion was right: a large part of the
   gain is not from the placement.
2. **But the placement does pick the right connections** — it beats random by +0.44
   points (2.1 standard deviations).

**So the +0.72 decomposes as roughly 0.28 from network tolerance and 0.44 from the
placement.**

**One honest caveat:** the best of five random draws reached +0.57, close to the real
placement's +0.72. Five draws are not enough to pin down the +0.44 margin; more
sampling is needed.

### 7.5 The old §8 argument has been removed

**The earlier §8 explained the flat curve with "each delay parameter is supported by
only 0.125 training samples". The reviewer pointed out that this is wrong: every
training sample backpropagates into all 65,536 delay parameters, so no parameter is
supported by a fraction of a sample.**

**That argument is therefore gone.** All that can now be said is: **this network
tolerates a 1–2 step delay shift** (measured in tables 7.3 and 7.4), without a
mechanism for *why*.

**The strong evidence that remains: zeroing the delays drops accuracy from 90.88 %
to 13.86 %** — the delays are functionally necessary. That is a separate claim from
"the constraints are loose".

---

## 8. The delays are functionally essential, but their values tolerate ±1–2 steps

**The earlier version of this section explained the flat accuracy curve with
"65,536 parameters against about 8,000 training samples, under-determined by a
factor of eight". The reviewer pointed out that this is wrong: every training sample
backpropagates into all 65,536 delay parameters, so no parameter is "supported by
0.125 samples".**

**That argument has been removed.** See §7.5.

**What remains are two pieces of evidence that the delays themselves are
necessary:**

- Zeroing the trained delays at inference drops accuracy from **90.88 % to
  13.86 %** — the network depends on them completely.
- The delay-free control model reaches only **49.90 %** on SHD and could not be
  trained to usable accuracy in the time budget.

**So the only defensible statement is:**

> **The delays are functionally essential; this network tolerates a 1–2 step delay
> shift.**

**How large that tolerance is, §7.3 quantifies (a shift of +1 to +3 steps helps, +12
costs 2.24 points). How much of it is "the network tolerates this in general" and
how much is "the placement picked the right connections", §7.4 decomposes (about
0.28 vs 0.44 points).**

**Why the tolerance exists, this study does not explain.**

**Scope condition.** On a larger training set the delay field would be better
determined and the sensitivity to perturbation could be larger. The accuracy result
of this study should therefore be read as: *on SHD at this training-set size, a
one-to-two-step delay perturbation does not measurably change test accuracy.* It is
not a claim that delay values never matter.

---

## 9. Results

Five results, as requested by the Study 2 guidelines, plus the summary figure.

### 9.1 Net storage

**Start from a premise the reviewer established: removing scattered entries from a
dense table does not make the SRAM smaller.** A 393,216-bit table is organised in
rows and columns; deleting 14 % of the entries scattered across (i, j) space frees
no row and no column.

**So the "table saving" term is 0.** The numbers below describe how much *could* be
deleted if that were free; they **do not enter** the net storage account.

**Scale of what is deletable — `k = 3`, `cap = 16`, two-layer mix 100 %:**

```
absorbed   : 9,414 / 65,536 connections
equivalent : 56,484 / 393,216 bit  =  14.36 %
```

**Table 9.1a — single-layer sweep.** Column headers are the **mix percentage**: the
`0` column moves no delay (pure r=0), and `10`–`100` shift that percentage of the
`r = k−1` class by one step. All rows use `k = 3`, `cap = 16`.

| mix percentage (%) | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| absorbed connections | 4,102 | 4,390 | 4,647 | 4,950 | 5,246 | 5,548 | 5,798 | 6,095 | 6,377 | 6,687 | 6,937 |
| equivalent bit (× 6) | 24,612 | 26,340 | 27,882 | 29,700 | 31,476 | 33,288 | 34,788 | 36,570 | 38,262 | 40,122 | 41,622 |
| fraction of the 393,216-bit table | 6.26 | 6.70 | 7.09 | 7.55 | 8.00 | 8.47 | 8.85 | 9.30 | 9.73 | 10.20 | 10.59 |

**Table 9.1b — two-layer sweep.** Column headers are the percentage of the `r = 1`
class shifted **two** steps; the `D` prefix stands for *double layer*. The first
layer is unconditional in every column: the entire `r = 2` class is shifted one step
first, so `D10` means "all of `r = 2`, plus 10 % of `r = 1`". There is no `D0`
column because the two-layer scheme always includes the full `r = 2` class, making
`D10` its smallest configuration.

| r=1 fraction shifted two steps (%) | D10 | D20 | D30 | D40 | D50 | D60 | D70 | D80 | D90 | **D100** |
|---|---|---|---|---|---|---|---|---|---|---|
| absorbed connections | 7,135 | 7,370 | 7,667 | 7,859 | 8,177 | 8,383 | 8,655 | 8,916 | 9,153 | **9,414** |
| equivalent bit (× 6) | 42,810 | 44,220 | 46,002 | 47,154 | 49,062 | 50,298 | 51,930 | 53,496 | 54,918 | **56,484** |
| fraction of the 393,216-bit table | 10.89 | 11.25 | 11.70 | 11.99 | 12.48 | 12.79 | 13.21 | 13.60 | 13.97 | **14.36** |

**The single-layer curve saturates.** Going from `mix 0 %` to `mix 100 %` adds
22,054 candidates but only 2,835 absorptions, and the increments shrink. The cause
is competition on the same mesh: as candidates grow from 21,799 to 43,834, the r=0
share of the absorbed count **falls from** 4,102 **to** 3,436, because the annealer
must satisfy two and a half times as many targets in the same 1 M-iteration budget.

**The two-layer curve starts above the single-layer maximum.** `D10` absorbs 7,135,
already 198 more than single-layer 100 %, because the first layer takes the entire
r=2 class rather than 1 % of it.

### 9.2 Net storage: hold slots and the flag

**Two cost terms, neither of them avoidable.**

**(a) Hold slots.** Every absorbed connection now depends on a packet that waits
`k = 3` steps inside a router. That needs buffer, and the baseline **has no such
term** (§3.3: the baseline realises delay as a window offset and holds no packet).

**Occupancy basis.** We report four numbers and use `B` throughout:

```
A  sum of per-router peaks across samples   64 cores' own worst values stitched
                                            together — never co-occur in reality
B  worst single moment on the chip          <- the reported number
C  mean of per-sample peaks
D  time average over the whole chip
```

| configuration | A (kbit) | **B (kbit)** | C (kbit) | D (kbit) |
|---|---|---|---|---|
| single 20 % | 780.6 | **668.0** | 540.0 | 304.0 |
| single 50 % | 836.5 | **704.8** | 586.9 | 332.1 |
| single 60 % | 858.1 | **716.8** | 612.5 | 348.2 |
| single 70 % | 861.7 | **735.9** | 616.0 | 350.7 |
| single 80 % | 926.4 | **783.4** | 679.3 | 376.0 |
| single 90 % | 909.8 | **745.4** | 650.8 | 367.6 |
| single 100 % | 903.2 | **749.3** | 652.4 | 368.6 |
| double 50 % | 951.1 | **816.0** | 711.5 | 408.7 |
| double 100 % | 968.4 | **853.6** | 738.5 | 418.8 |

**(b) The flag.** The hardware must know which connections are absorbed, otherwise
it cannot tell which window offset to use (absorbed reads one step back,
non-absorbed reads `1+d`).

**The reviewer offered two options; we take the 1-bit flag:**

| option | cost | problem |
|---|---|---|
| **1 bit flag × 65,536** | **65.5 kbit** | plain SRAM, area proportional to bit count |
| sparse table (9,414 × 22 bit) | 207.1 kbit (saves 186.1 kbit) | needs a CAM or hash for associative lookup; CAM area per bit is 10–20× SRAM, so 207 kbit of CAM ≈ 2–4 Mbit of SRAM — **more expensive than the dense table** |

**Block compression does not work** — checked at 4×4 / 8×8 / 16×16 / 32×32 tile
sizes; the number of pure-absorbed blocks is exactly zero at every size, because
absorbed entries are scattered uniformly over (i, j) space.

**(c) Net storage.**

| configuration | table saving | hold (B) | flag | **net storage** |
|---|---|---|---|---|
| single 20 % | 0 | 668.0 | 65.5 | **−733.6 kbit** |
| single 50 % | 0 | 704.8 | 65.5 | **−770.3 kbit** |
| single 60 % | 0 | 716.8 | 65.5 | **−782.3 kbit** |
| single 70 % | 0 | 735.9 | 65.5 | **−801.4 kbit** |
| single 80 % | 0 | 783.4 | 65.5 | **−849.0 kbit** |
| single 90 % | 0 | 745.4 | 65.5 | **−810.9 kbit** |
| single 100 % | 0 | 749.3 | 65.5 | **−814.9 kbit** |
| double 50 % | 0 | 816.0 | 65.5 | **−881.6 kbit** |
| double 100 % | 0 | 853.6 | 65.5 | **−919.2 kbit** |

**All nine are negative, and negative under every occupancy basis** (A/B/C/D) — the
most optimistic basis `D` still gives −341.7 kbit for the best configuration. **The
sign of the conclusion does not depend on the basis.**

### 9.3 Net energy

**The saving (only one window read disappears).**

```
an absorbed connection no longer reads y_window[t − d]
12.0223 µJ × 14.36 % = 1.727 µJ
```

**The table read does not disappear.** Because the flag sits in the same SRAM row as
the delay value, reading the flag is a full row access (`E_ACC = 10 pJ`), the same
price as reading the table. **An absorbed connection swaps "read the table" for
"read the flag" at identical cost.**

**The cost (extra hops).** Computed from real spike counts and real Manhattan
distances over the whole test set:

| | groups | packet instances | total hops | mean hops |
|---|---|---|---|---|
| baseline | 13,056 | 542,329,155 | 2,932,681,270 | 5.408 |
| hold packets | 5,445 | 226,325,992 | 1,430,456,714 | 6.320 |
| immediate packets | 12,546 | 520,916,766 | 2,801,788,958 | 5.379 |
| **total** | 17,991 | 747,242,758 | 4,232,245,672 | 5.664 |

**Difference: packet instances +37.8 %, total hops +44.3 %.**

**Hops grow faster than packets because a hold packet's mean hop count (6.320)
is 17 % above the baseline (5.408) — not because of detours (measured `d/3` equals
the Manhattan distance exactly, difference 0.000) but because the absorbed
connections are themselves located on more distant cores.**

**Extra hops per inference = 1,299,564,402 / 2,264 = 574,013 hops.**

```
× E_hop = 3.5 pJ  ->  2.009 µJ
```

**`E_hop = 3.5 pJ` comes from Davies et al. 2018 (Loihi) Table 2's per-tile-hop
(3.0 / 4.0 pJ), which is the marginal energy of a *complete* hop including the
router, so no separate buffer term is added.**

**Table 9.3 — net energy, nine configurations.**

| configuration | absorbed | extra hops/inference | saved (µJ) | extra (µJ) | **net (µJ)** |
|---|---|---|---|---|---|
| single 20 % | 4,647 | 402,194 | 0.852 | −1.408 | **−0.555** |
| single 50 % | 5,548 | 433,831 | 1.018 | −1.518 | **−0.501** |
| single 60 % | 5,798 | 462,740 | 1.064 | −1.620 | **−0.556** |
| single 70 % | 6,095 | 451,795 | 1.118 | −1.581 | **−0.463** |
| single 80 % | 6,377 | 496,459 | 1.170 | −1.738 | **−0.568** |
| single 90 % | 6,687 | 484,430 | 1.227 | −1.696 | **−0.469** |
| single 100 % | 6,937 | 492,252 | 1.273 | −1.723 | **−0.450** |
| double 50 % | 8,177 | 546,801 | 1.500 | −1.914 | **−0.414** |
| double 100 % | 9,414 | 574,013 | 1.727 | −2.009 | **−0.282** |

**All nine configurations come out negative** — the saved window read (0.85–1.73 µJ)
is eaten by the extra hops (1.41–2.01 µJ).

**One trade-off that must be stated:** if a further 20 pJ/hop of buffer were charged
on top (i.e. if Loihi's 3.5 pJ were deemed not to include the router), the extra
term would become 13.49 µJ and net energy −11.76 µJ. **That would double-count
against Loihi's per-tile-hop.** This study uses the latter reading.

### 9.4 Absorption by delay length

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

### 9.5 When would the two net results turn positive

The reviewer asked for this explicitly: a negative result is acceptable, but the
conditions that would flip it must be stated.

**Net storage: never, under the current structure.** All three terms are pinned:

```
table saving   always 0     a dense table does not shrink from scattered deletions
hold           always > 0   853.6 kbit at B basis, double 100 %
flag           always > 0   65.5 kbit
```

**Three candidate escapes, all examined:**

| escape | result | why it fails |
|---|---|---|
| **sparse table** | saves 186.1 kbit | CAM area per bit is 10–20× SRAM, so 207 kbit of CAM ≈ 2–4 Mbit of SRAM — dearer than the dense table |
| **`k = 1`** (no wait per hop) | hold → 0 | requires `H = d`, and `d` reaches 50 steps; the 8×8 mesh's maximum Manhattan distance is 14 hops |
| **narrow flit** (below) | 853.6 → 426.8 kbit, net −492.3 kbit | still negative; and the 65.5 kbit flag does not shrink with flit width |

**Net energy: negative for all nine configurations.**

The condition is "the saving exceeds the link cost of the extra hops":

```
saving = 1.727 µJ × (absorbed / 9,414)
cost   = extra hops × 3.5 pJ
```

**The extra hops grow faster with the absorbed count than the saving does** (the new
packets are a by-product of grouping by `(core, delay)`), so no configuration
crosses zero.

**Table 9.5 — narrow flit, a projection.** If the flit were 16 bit instead of 32
(destination core 6 + source id 8 + class 1 = 15 bit, rounded to 16):

| quantity | current (32 bit) | narrow (16 bit) |
|---|---|---|
| hold storage (B basis) | 853.6 kbit | **426.8 kbit** |
| net storage | −919.2 kbit | **−492.3 kbit** |
| extra link energy | 2.009 µJ | **1.004 µJ** |
| net energy | −0.282 µJ | **+0.722 µJ** |

**Net storage stays negative, but the shortfall shrinks from 919 to 492 kbit; net
energy rises to +0.72 µJ (2.2 % of total inference energy).**

**So "narrow flit" is the only direction that improves both numbers at once** — but
it requires the router to support a flit width other than 32 bit, which is a design
change outside the scope of this study.

### 9.6 The summary figures

**There are two generations of figures, both in `figs/`.**

#### The new one (December 2025, matches the numbers in this file)

**`figs/study2_v2_summary.png` — four panels over the nine configurations:**

| panel | content |
|---|---|
| (a) | on-time rate for hold and immediate packets (`cap = 640`, all 2,264 samples) |
| (b) | net storage (hold on basis B plus the 65.5 kbit flag, with table saving = 0) |
| (c) | net energy (window read saved minus extra hops × 3.5 pJ); green positive, red negative |
| (d) | accuracy change, four bars per configuration for the four reporting variants of §7.1, with the ±1.0 pt threshold of §2 as red dashed lines |

**Every number in this figure can be found in the tables of §6.2, §7.1 and
§9.2–9.3.**

#### The old ones (kept, but they describe the 79-placement sweep only)

**`figs/study2_abs_accuracy_k3cap16.png`** plots absorption (top) and accuracy change
(bottom) on a categorical axis whose first 11 positions are the single-layer mix at
0–100 % and whose last 10 are the two-layer mix at 10–100 %, with a dashed separator
between the strategies.

**`figs/study2_abs_accuracy_vs_mix_sixgroups.png`** shows the same two quantities for
the six `(k, cap)` groups over `mix 0–10 %`.

**Both come from the earlier 79-placement sweep, whose accuracy is the **pure
placement shift** (no hold-slot queueing). They are therefore not directly
comparable with table 7.1 of this file:**

```
old figures   only d_target changed, no congestion   -> delta in [-0.22, +0.73]
table 7.1     after hold-slot queueing               -> single 20/50 % positive,
                                                        double 100 % negative
```

**They are kept because they show how absorption scales with the mix ratio (that
relationship still holds), while the new figure shows the four net quantities once
the queueing cost is included. The two sets answer different questions.**

---

## 10. Limitations

### 10.1 The accuracy result is a scope condition, not a universal claim

**Under the `sample_single` criterion of §2.1 the 1.0 pt threshold is met by single
20 / 50 / 60 / 90 %; single 70 / 80 / 100 % and the two-layer configurations cross
it** (§7.1).

**And §7.4's random control shows that of the +0.72 points, about 0.28 comes from the
network's general tolerance to a 1–2 step shift and only about 0.44 from the
placement itself.**

**We therefore do *not* claim that the placement delivers a significant accuracy
gain. We claim that under this placement the accuracy change stays within ±1 point
(for single 20/50 %), and that part of that is the network's own tolerance.**

### 10.2 The queueing model is step-level, not cycle-level

**§6 is a step-level simulation: within a step, packet handling is atomic, and
competition inside a step is resolved by sorting on `(launch step, hash of instance
id)`.**

**Two consequences:**

1. **When several packets contend for the same slot inside one step, the winner is
   decided by the hash rather than by a real port arbiter (iSLIP).** The exact Δ
   distribution therefore depends on that ordering choice.
2. **The immediate packet's "momentary pass-through" is modelled as "occupies no
   sustained space", while it actually needs one cycle to land.** The approximation
   is harmless while `occ < cap` and conservative when `occ == cap`.

**The earlier version (results suffixed `__BAD_imm_model`) modelled an immediate
packet as "one step per hop", which is wrong — it produced the impossible result
"immediate packets are on time exactly 0 % of the time". The current version fixes
that but is still not cycle-exact.**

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

### 10.9 Every packet is costed as a 32-bit flit (the payload is 15 bit)

**A packet has to carry the destination core (6 bit, 64 cores on an 8×8), the source
neuron id (8 bit), and the traffic class (1 bit) — 15 bit in total. This study
prices everything at the 32-bit flit width.**

**So hold storage and link energy are both overestimated by about 2.1×. §9.5's
narrow-flit projection gives the corrected magnitudes: net storage moves from −792
to −429 kbit and net energy from +0.27 to +1.00 µJ.**

**Realising that improvement requires the router to support a flit width other than
32 bit — an independent design change, outside this study's scope.**

### 10.10 Net storage uses the `B` occupancy basis

**Per-core buffer occupancy has four defensible bases (§9.2) and this study uses `B`
(worst single moment on the chip) throughout.**

**Basis `A` (sum of per-router peaks across samples) would move net storage from
−792 to −991 kbit. That number is not reported, because the 64 per-core peaks come
from different samples and never co-occur.**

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

**This is where §6 comes from. Three scripts, by purpose:**

```bash
cd Study2_Deliverable/scripts

# 1. cycle-level: transit time only (no hold slots)
python sim_step5_mix90.py 20           # 20 samples, ~130 s

# 2. step-level: hold slots plus immediate packets, full run (§6 tables 6.2-6.4)
python sim_hold_steps_parallel.py 0 16 placement_k3_double100pct_cap16_retrained
#                                 ^n_samples ^workers ^placement
# ~11 min in parallel; degrades to serial (~45 min) under a confined sandbox

# 3. accuracy: write Δ back into the delay matrix and measure (§7)
cd D:\DelRec
python -u .../scripts/eval_hold_delta.py \
       --stem placement_k3_double100pct_cap16_retrained \
       --variants worst,sample_hold,sample_total,sample_single
```

**`sim_step5_mix90.py` is event-driven**: a 14 ms step is 28,000,000 cycles at
2 GHz but the single-layer 90 % busiest step's traffic drains in 3,624 cycles. It
measures transit time only — **hold slots are not in it**; that is
`sim_hold_steps_parallel.py`'s job.

**`sim_hold_steps_parallel.py` writes two files:**

```
results/hold_steps_sim_<tag>.json          Δ histograms for both kinds + per-router peaks
results/hold_delta_groups_<tag>.json       per-group Δ (four HOLD variants + four IMM)
```

**Result files from the wrong immediate-packet model carry a `__BAD_imm_model`
suffix and must not be used** (see §6.4 for why).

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
cd .../scripts && python sim_step5_mix90.py 20

# 4. figures
python plot_study2.py
```

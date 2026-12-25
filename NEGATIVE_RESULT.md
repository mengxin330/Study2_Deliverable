# Delay as a Network Resource: a Negative Result

**One page. For the proposal.**

## What was tried

A recurrent SNN carries one synaptic delay per connection. With 256 hidden
neurons that is a 256 × 256 table, 6 bit per entry, **393,216 bit**. The
proposal's question was whether those entries could be **removed** by realising
the delay on the network-on-chip: a router holds a packet for `k` time steps, so
a path of `H` hops supplies `k·H` steps of delay. A connection counts as
"absorbed" — its table entry deleted — when `k·H_ij = d_ij`.

On an 8×8 mesh with `k = 3`, a sim-annealed placement absorbs **9,414 of 65,536**
entries, 14.36 % of the table.

## The three net results

| quantity | value | what it means |
|---|---|---|
| **Net storage** | **−919.2 kbit** | 853.6 kbit of hold slots (peak, one moment on the chip) plus a 65.5 kbit flag, against zero table saving |
| **Net energy** | **−0.282 µJ** | 0.9 % of the 32.3612 µJ inference energy — smaller than the uncertainty of the energy model |
| **Accuracy** | **+0.72 pt**, of which **0.44** is the placement | the rest, 0.28 pt, is the network's own tolerance to a 1–2 step shift |

A negative storage result and an essentially zero energy result close this
version of the study.

**Correction.** An earlier version of these numbers was computed from a spike
export produced with the old, unusable T=100 checkpoint. After re-exporting the
spikes from the healthy checkpoint, the net energy changed from **+0.266 µJ** to
**−0.282 µJ**; the conclusion is unchanged.

## Why it came out negative

**1. Deleting scattered entries does not shrink a dense table.** The 393,216-bit
table is organised in rows and columns; removing 14 % of the entries scattered
over (i, j) space frees no row and no column. So the saving term is exactly zero.
A sparse table with indices would need a CAM, whose area per bit is 10–20× SRAM,
so it costs more than the table it replaces.

**2. The baseline's delay is already cheap — it is an offset into a 1-bit window.**
The baseline does not store delayed spikes. A pulse is written into the window
immediately and the delay is applied when the window is *read*, as an offset.
That means the delayed state costs one bit per connection per time step, not one
buffer entry per connection. Router hold slots are therefore an *addition* to the
storage, never a substitution.

**3. Holding a packet creates more packets.** With one packet per
(spike, target core, delay), the packet count rises 37.8 % (542.3 M → 747.2 M) and
the total hop count 44.3 %. The extra hops — 574,013 per inference — cost 2.009 µJ
of link energy, which cancels the 1.727 µJ the scheme saves by not reading the
window.

**4. The flag is needed either way.** The hardware must know which connections
are absorbed, which costs 65.5 kbit on top of everything above.

## What the negative result establishes

It sharpens the question. Storage can only be saved from two places:

**(a) a baseline that stores each delayed spike** — a Loihi ring buffer or an SCDQ
queue. Against such a baseline a hold slot *replaces* a buffer instead of adding
one. That comparison is not made here, because the baseline studied is the window
model.

**(b) a delay that the placement sets.** If the delay of connection (i, j) is
`D[core(i), core(j)]` — a 64 × 64 core-pair table instead of 256 × 256 per-synapse
entries — then the target core computes the delay from the source address in the
packet. No per-synapse table and **no packet holding at all**; the spike window
stays. That is 24,576 bit against 393,216, a 94 % reduction, and the open question
is only its accuracy cost. This is the direction the next study takes.

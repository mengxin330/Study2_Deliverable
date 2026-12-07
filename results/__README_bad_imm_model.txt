Files whose names end with __BAD_imm_model were produced with a wrong model of
immediate (baseline) packets.

The bug: an immediate packet was released after max(hold,1)=1 step at EVERY hop,
so an H-hop path cost H steps.  Physical transit is 3.7 us against a 14 ms step
(2.7e-4 of a step), so the packet should cross the whole path inside one step
unless the buffer is full.

Consequence: delta_imm came out at 5-6 steps with an on-time rate of exactly 0 %,
and that delta was applied to the 86 % of connections that are NOT absorbed,
dragging every accuracy number down.

What is still valid in these files:
  - the hold-packet side (hold groups, hold deltas) is modelled correctly
  - hold_storage.json and pure_placement_shift.json are unaffected

See _handoff/08_2025-12进展.md for the full account and the fix.

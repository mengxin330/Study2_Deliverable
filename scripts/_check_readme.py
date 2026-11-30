"""Check that every Markdown table has a caption line above it."""
import pathlib

P = pathlib.Path(__file__).resolve().parent.parent / "README_SECTIONS.md"
lines = P.read_text(encoding="utf-8").splitlines()
FENCE = "`" * 3

n = 0
bad = []
for i, l in enumerate(lines):
    if not l.startswith("|"):
        continue
    if i + 1 >= len(lines):
        continue
    nxt = lines[i + 1]
    if not (nxt.startswith("|") and set(nxt.replace("|", "").replace(" ", "")) <= {"-"}
            and nxt.count("-") > 3):
        continue
    n += 1
    j = i - 1
    while j >= 0 and not lines[j].strip():
        j -= 1
    prev = lines[j].strip() if j >= 0 else ""
    ok = bool(prev) and not prev.startswith("|") and not prev.startswith(FENCE)
    print(f"  [{'OK  ' if ok else 'MISS'}] table {n:>2}  L{i+1:>4}  {prev[:86]}")
    if not ok:
        bad.append((i + 1, l))

print(f"\n  total {n} tables, {len(bad)} without a caption")
for ln, hdr in bad:
    print(f"    L{ln}: {hdr[:90]}")

print("\n=== placeholder dashes ===")
for i, l in enumerate(lines, 1):
    if "| — |" in l:
        print(f"  L{i}: {l[:110]}")

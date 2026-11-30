"""Sum elevation gain of hikes in hikes.txt for a given year.

Usage: python hike_gain.py [year] [path]   (defaults: 2026, hikes.txt)
"""
import sys

year = sys.argv[1] if len(sys.argv) > 1 else "2026"
path = sys.argv[2] if len(sys.argv) > 2 else "hikes.txt"

n, total = 0, 0
seen = set()
with open(path) as f:
    for line in f:
        fields = [" ".join(s.split()) for s in line.split("\t")]
        if len(fields) < 6 or not fields[1].endswith("/" + year):
            continue
        # Exact repeats only: same-day entries can be distinct (e.g. treadmill distance + vert logged separately)
        key = tuple(fields[:6])
        if key in seen:
            continue
        seen.add(key)
        total += int(fields[5].removesuffix(" ft").replace(",", ""))
        n += 1

print(f"{year}: {n} hikes, {total:,} ft gain")

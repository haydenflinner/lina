"""Matching algorithms for the valid day 1–3 timing inputs."""
import sys


def shed(data):
    counts = {}
    for line in data.strip().split("\n"):
        key = line.strip()
        counts[key] = counts.get(key, 0) + 1
    ranks = sorted(counts.values())
    common = rare = 1
    for key, count in counts.items():
        value = int(key)
        if count >= ranks[-3]:
            common *= value
        if count <= ranks[2]:
            rare *= value
    return common, rare


def waypoints(data):
    previous = distance = length = 0
    last = 6
    for color in data.strip():
        pos = "roygbv".index(color)
        delta = pos - previous
        distance += delta if delta > 0 else delta + 6
        previous = pos
        length += 1
        if 0 < pos < last:
            last = pos
    return distance, length * 6 - (6 - last)


def forest(data):
    rows = data.strip().splitlines()
    width, height = len(rows[0]), len(rows)
    occupied = [c == "#" for row in rows for c in row]
    trees = [i for i, tree in enumerate(occupied) if tree]
    aligned = total = 0
    for a in trees:
        x, y = a % width, a // width
        for b in trees:
            if b <= a:
                continue
            dx = b % width - x
            if dx <= 0:
                continue
            dy = b // width - y
            if dy > x or y + dy + dx >= height:
                continue
            offset = dx * width - dy
            if occupied[a + offset] and occupied[b + offset]:
                total += 1
                if dy == 0:
                    aligned += 1
    return aligned, total


if __name__ == "__main__":
    solve = (shed, waypoints, forest)[int(sys.argv[1]) - 1]
    if "--ready" in sys.argv:
        print("READY", flush=True)
    for answer in solve(sys.stdin.read()):
        print(answer, flush=True)

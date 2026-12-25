import sys


def waypoints(data: str) -> tuple[int, int]:
    previous = 0
    distance = 0
    length = 0
    last = 6
    for color in data.strip():
        if color == "r":
            pos = 0
        elif color == "o":
            pos = 1
        elif color == "y":
            pos = 2
        elif color == "g":
            pos = 3
        elif color == "b":
            pos = 4
        elif color == "v":
            pos = 5
        else:
            raise ValueError("Unknown waypoint")
        delta = pos - previous
        distance += delta if delta > 0 else delta + 6
        previous = pos
        length += 1
        if 0 < pos < last:
            last = pos
    return distance, length * 6 - (6 - last)


first, second = waypoints(sys.stdin.read())
print(first)
print(second)

import unittest

from correlate import merge


def trace():
    return {
        "metadata": {"pid": 1, "clock": {"recorder_init_uptime_raw_ns": 10500}},
        "traceEvents": [
            {"pid": 1, "tid": 3, "ph": "M", "ts": 0},
            {"pid": 1, "tid": 3, "ph": "X", "ts": 0.125, "dur": 5.0},
            {"pid": 1, "tid": 3, "ph": "s", "ts": 0.25, "id": 1},
            {"pid": 1, "tid": 2, "ph": "f", "ts": 1.25, "id": 1},
        ],
    }


class TestParent(unittest.TestCase):
    def test_align_with_overlapping_spawn(self):
        doc = merge(trace(), 1000, 11000, 20000)
        events = doc["traceEvents"]
        self.assertEqual([e["ts"] for e in events[:4]], [0, 9.625, 9.75, 10.75])
        self.assertEqual(events[1]["dur"], 5.0)
        self.assertEqual([e["dur"] for e in events[5::2]], [19, 10, 9.5])
        self.assertEqual({e["tid"] for e in events[4:]}, {4, 5, 6})

    def test_reject_wrong_clock(self):
        with self.assertRaises(ValueError):
            merge(trace(), 1000, 1500, 9999)

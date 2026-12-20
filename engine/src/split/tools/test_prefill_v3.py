"""CPU-only oracle checks for the SM75 prefill experiments."""
from collections import Counter, defaultdict
from itertools import accumulate
import random
import unittest
import struct


def tiled_jobs(ids, topk, rng):
    tiles = [ids[i:i+256] for i in range(0, len(ids), 256)]
    starts, total = [], Counter()
    for tile in tiles:
        hist = Counter(tile)
        starts.append({e: total[e] for e in hist})
        total.update(hist)
    jobs = {(e, j): [None] * min(64, n - 64*j)
            for e, n in total.items() for j in range((n+63)//64)}
    order = list(range(len(tiles)))
    rng.shuffle(order)
    for t in order:
        before = Counter()
        for w in range(0, len(tiles[t]), 32):
            peers = Counter()
            for lane, e in enumerate(tiles[t][w:w+32]):
                p = t*256 + w + lane
                slot = starts[t][e] + before[e] + peers[e]
                jobs[e, slot//64][slot % 64] = (p//topk, p, p, p)
                peers[e] += 1
            before.update(peers)
    return jobs


def ranges(n):
    q, r = divmod((n+31)//32, 256)
    edges = [min(n, 32*(i*q + min(i, r))) for i in range(257)]
    return list(zip(edges, edges[1:]))


def parallel_select(scores, cards):
    # Radix threshold and remaining tie budget, before ownership filtering.
    prefix, left = 0, 512
    for shift in (24, 16, 8, 0):
        counts = Counter((x >> shift) & 255 for x in scores if x >> (shift+8) == prefix)
        for bucket in sorted(counts, reverse=True):
            if left <= counts[bucket]:
                prefix = prefix*256 + bucket
                break
            left -= counts[bucket]
    spans = ranges(len(scores))
    ties = [scores[a:b].count(prefix) for a, b in spans]
    budgets = [max(0, left-k) for k in accumulate(ties, initial=0)]
    result = [[] for _ in range(cards)]
    for (a, b), keep in zip(spans, budgets):
        for i in range(a, b):
            if scores[i] > prefix or (scores[i] == prefix and keep > 0):
                result[i % cards].append(i // cards)
            keep -= scores[i] == prefix
    return result


class TestPrefillV3(unittest.TestCase):
    def test_q4_smem(self):
        q, kv, probs, stats = 16*264*2, 32*264*2, 16*40*2, 3*16*4
        score = 16*260*4
        self.assertLessEqual(score, kv)
        self.assertEqual(q+kv+probs+stats, 26816)
        self.assertEqual(q+kv+probs+stats+score, 43456)
        self.assertEqual([head*8+r for head in range(2) for r in range(16) if r < 8],
                         list(range(16)))

    def test_q8_unpack(self):
        data = bytes(range(256))
        scales = [0.5, -0.75, 0, 2**-14, 0.125, 1, 0.25, 3]
        scalar = b"".join(struct.pack("<e", scales[i//32]*x)
                          for i, x in enumerate(struct.unpack("256b", data)))
        vector = bytearray()
        for i, words in enumerate(struct.iter_unpack("<II", data)):
            for word in words:
                for shift in (0, 16):
                    pair = [(word >> (shift+k)) & 255 for k in (0, 8)]
                    vector.extend(struct.pack("<ee", *(scales[i//4]*((x ^ 128)-128) for x in pair)))
        self.assertEqual(vector, scalar)

    def test_route_order(self):
        rng = random.Random(75)
        for experts, topk in [(256, 8), (512, 10)]:
            for n in [0, 1, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025, 4096*topk]:
                for ids in [[experts-1]*n, [rng.randrange(experts) for _ in range(n)],
                            [i % 3 if i % 7 else experts-1 for i in range(n)]]:
                    serial = defaultdict(list)
                    for p, e in enumerate(ids):
                        serial[e].append((p//topk, p, p, p))
                    expected = {(e, j//64): rows[j:j+64] for e, rows in serial.items()
                                for j in range(0, len(rows), 64)}
                    self.assertEqual(tiled_jobs(ids, topk, rng), expected)

    def test_grid(self):
        stride = 524288 // 4
        for end in [1, 2047, 2048, 2051, 2052, 2303, 2304, 2308, 32767, 32768, 524287, 524288]:
            for rows in [1, 8, 16, 17, 256, 4096]:
                start = max(0, end-rows)
                visible = min(stride, end//4)
                blocks = (visible+63)//64 if visible > 512 else 0
                needed = max(((p+1)//4-1)//64+1 if (p+1)//4 > 512 else 0 for p in range(start, end))
                self.assertEqual(blocks, needed)
                self.assertLessEqual(blocks*64, stride)
                for r in range(0, end-start, 16):
                    ctl_pos = start + (r//16)*16
                    self.assertEqual(ctl_pos, start+r)

    def test_ties(self):
        rng = random.Random(512)
        for n in [8192, 8193, 8223, 8224, 12345, 32768, 131072]:
            for scores in [[0]*n, [rng.randrange(12)*0x01010101 for _ in range(n)],
                           [0x3f800001 if i % 163 == 0 else 0x3f800000 for i in range(n)]]:
                picks = sorted(sorted(range(n), key=lambda i: -scores[i])[:512])
                for cards in (2, 3, 4):
                    expected = [[j//cards for j in picks if j % cards == c] for c in range(cards)]
                    self.assertEqual(parallel_select(scores, cards), expected)


if __name__ == "__main__":
    unittest.main()

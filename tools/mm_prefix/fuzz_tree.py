"""Independent exact prefix oracle over synthetic pages and forced sentinel collisions."""

import random, os
import test_prefix as p

os.environ["KM_MM_PREFIX"] = "1"
p.core = p.tree(256)
rng = random.Random(523)
seen = []
assert not p.key([(130, 211, 1)], edit=256).media
anchor = (130, 211, 1)
for i in range(250):
    total = rng.choice([2048, 2560, 4096])
    edits = rng.choice([None, None, None, 2012, 350, 1210])
    user = rng.choice(["1", "1", "2"])
    images = [anchor]
    for start in (512, 895, 1536, 1751):
        if rng.random() > 0.27:
            images.append((start, rng.choice([1, 2, 73, 199]), rng.choice([1, 2, 3])))
    k = p.key(images, user, length=total, edit=edits, collision=True)
    assert k.media
    oracle = [3] * total
    for start, count, color in images:
        oracle[start : start + count] = [(color, start, count)] * count
    if edits is not None:
        oracle[edits] = 5
    blocks = [tuple(oracle[j : j + 256]) for j in range(0, total, 256)]
    expected = 0
    for tenant, prior in seen:
        if tenant != user:
            continue
        count = 0
        for a, b in zip(blocks, prior):
            if a != b:
                break
            count += 256
        expected = max(expected, count)
    assert p.match(k) == expected, (i, p.match(k), expected)
    assert p.put(k) == expected
    assert p.match(k) == total
    seen.append((user, blocks))
print(
    "250 synthetic inserts, splits, appends, reordered, removed and colliding items: OK"
)

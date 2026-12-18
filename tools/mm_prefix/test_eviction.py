"""Isolated CPU eviction of only one user's nodes in the actual unified tree."""

from types import SimpleNamespace
import os
import test_prefix as p
from sglang.srt.managers.scheduler_components.portal_kv import inspect, owner

os.environ["KM_MM_PREFIX"] = "1"
p.core = p.tree(256)
p.cache.tree_core = p.core
p.cache.is_write_back = False
fake = SimpleNamespace(
    tree_cache=p.cache,
    enable_hierarchical_cache=False,
    token_to_kv_pool_allocator=SimpleNamespace(
        size_full=65536,
        full_available_size=lambda: 65536 - p.core.full_evictable_size(),
    ),
)
a = p.key([p.a, p.b])
b = p.key([p.a, p.b, p.c])
c = p.key([p.a, p.b, p.c], user="2")
for key in [a, b, c]:
    p.put(key)
u = owner("1" * 64)
v = owner("2" * 64)
stats, nodes, blocked = inspect(fake, u)
assert (
    not blocked
    and stats["users"][u]["resident"] == 2560
    and stats["users"][v]["resident"] == 2048
)
freed = 0
for node in reversed(nodes):
    assert p.core._is_device_leaf(node)
    result = p.core.evict_device_leaf(node.id, False)
    assert not result.host_frees and not result.cache_actions
    while result.device_frees:
        component, values = result.device_frees.popitem()
        assert component == p.ComponentType.FULL
        freed += sum(t.numel() for t in values)
        del values
assert freed == 2560
stats2, nodes2, _ = inspect(fake, u)
assert not nodes2 and p.match(a) == p.match(b) == 0 and p.match(c) == 2048
assert stats2["users"][v] == stats["users"][v]
assert p.put(a) == 0 and p.match(a) == 2048
print(
    "real unified tree per-account eviction 2560 removed, other account 2048 retained, reinsert OK"
)

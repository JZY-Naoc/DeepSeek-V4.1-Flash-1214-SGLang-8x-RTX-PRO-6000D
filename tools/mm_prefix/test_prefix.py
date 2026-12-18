"""CPU validation against actual SGLang request and unified Python radix tree."""

import runpy, os
from types import SimpleNamespace
from array import array
import torch
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.multimodal.modality import Modality
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.managers.scheduler_components.portal_kv import owner
from sglang.test.tree_slots import tree_slots_of, slot_of
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore


def tree(page):
    typ = ComponentType.FULL
    options = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=page,
        tree_slots=tree_slots_of((typ,)),
    )
    return UnifiedTreeCore(
        options,
        {
            typ: FullComponent(
                SimpleNamespace(enable_session_radix_cache=False),
                options,
                slot_of(options, typ),
            )
        },
    )


def insert(tree, params):
    step = tree.begin_insert(params)
    while step.result is None:
        step = tree.resume_insert()
    tree.end_insert()
    return step.result


os.environ["KM_MM_PREFIX"] = "1"
page = 256
core = tree(page)
cache = SimpleNamespace(
    tree_core=core,
    page_size=page,
    linker=None,
    enable_hierarchical_cache=False,
    window_reprefill_tail_tokens=lambda req: 0,
)


def key(images, user="1", length=2048, edit=None, collision=False):
    ids = array("q", [3]) * length
    items = []
    for start, n, color in images:
        it = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.full((8,), float(color)),
            offsets=[(start, start + n - 1)],
        )
        it.set_pad_value()
        if collision:
            original = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.full((8,), 1.0),
                offsets=it.offsets,
            )
            original.set_pad_value()
            it.pad_value = original.pad_value
            it.pad_values = original.pad_values
        ids[start : start + n] = array("q", it.padding_sequence(n))
        items.append(it)
    if edit is not None:
        ids[edit] = 5
    req = Req(
        rid="r",
        origin_input_text=None,
        origin_input_ids=list(ids),
        sampling_params=SamplingParams(),
        cache_salt=user * 64,
    )
    req.extend_image_inputs(MultimodalInputs(mm_items=items))
    if hasattr(req, "enable_page_media"):
        req.enable_page_media(cache)
    result = _req_radix_key(cache, req, ids)
    assert owner(result.cache_salt) == owner(user * 64)
    return result


def put(k):
    return insert(core, InsertParams(key=k, value=torch.arange(len(k)))).prefix_len


def match(k):
    return core.match_prefix(MatchPrefixParams(key=k)).device_prefix_len


a = (260, 520, 1)
b = (1120, 1, 2)
c = (1700, 65, 3)
old = key([a, b])
assert put(old) == 0
assert match(old) == 2048
new = key([a, b, c])
print("append shared tokens", match(new), flush=True)
assert match(new) == 1536
assert put(new) == 1536
assert match(old) == match(new) == 2048
assert match(key([a, (1120, 1, 4)])) == 1024
assert match(key([a, b, c], user="2")) == 0
assert match(key([a, b], edit=800)) == 768
assert match(key([(260, 520, 3), b], collision=True)) == 0
assert match(key([a, b, c], length=2049)) == 2048
assert match(key([a, b, c], length=2048, edit=255)) == 0
print(
    "tree split, distinct branches, same media, account, changed media, long cross-page media OK"
)

# Repeated slicing must retain even the part of an image that began on an earlier page.
for bi in [False, True]:
    for position in [0, 1, 254, 255, 256, 257, 511, 512, 513, 1040, 1500]:
        for size in [1, 2, 270, 520]:
            one = key([(position, size, 1)], length=2305)
            two = key([(position, size, 2)], length=2305, collision=True)
            one.is_bigram = two.is_bigram = bi
            # Force the same namespace here to exercise non-anchor collision checks.
            two.cache_salt = one.cache_salt
            expected = max(0, position - int(bi)) // page * page
            assert one.match(two, page) == expected
            for k in range(0, 2048, page):
                assert one[k:].child_key(page) == one.child_key_at(k, page)
                assert one[k:].match_at(two, k, page) == two[k:].match(one[k:], page)
                if k == expected:
                    assert one[k:].child_key(page) != two.child_key_at(k, page)
                if k < expected:
                    assert one[k:].child_key(page) == two.child_key_at(k, page)
print("44 collision / page-boundary cases and both logical modes OK")
assert match(key([(260, 520, 2), (1120, 1, 1)])) == 0
assert match(key([a, (1120, 1, 3)], collision=True)) == 1024
cache.tree_core.enable_hicache = True
fallback = key([a, b])
assert not fallback.media and fallback.cache_salt != old.cache_salt
cache.tree_core.enable_hicache = False
os.environ["KM_MM_PREFIX"] = "0"
assert key([a, b]).cache_salt == fallback.cache_salt
print("storage and disabled mode fail closed OK")

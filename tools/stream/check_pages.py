"""Verify non-contiguous visibility and page selection against the Torch reference."""
import torch
from sglang.srt.km_fusion import dispatch
from sglang.srt.layers.attention.dsv4.v41_indexer.compact import select_indices, selected_pages


def check():
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.manual_seed(1941)
    cases = 0
    for width in (32768, 262144, 1048576):
        for m in (5, 15, 25, 40):
            req = torch.arange(m, dtype=torch.int32, device="cuda")
            mapping = torch.randint(0, 2**25, (m, width), dtype=torch.int32, device="cuda")
            for consumer in (False, True):
                cols = 16384 if consumer else width
                for i in range(5):
                    lens = torch.randint(0, width, (m,), device="cuda", dtype=torch.int64)
                    lens[:5] = lens.new_tensor([0, 1, 511, 512, width])
                    scores = torch.rand(m, cols, device="cuda")
                    if i % 2:
                        scores.random_(0, 64)
                    blocks = None
                    if consumer:
                        blocks = torch.randint(-1, width//8, (m, 2048), device="cuda", dtype=torch.int32)
                        pos = blocks.long()[:, :, None] * 8 + torch.arange(8, device="cuda")
                        pos = pos.reshape(m, -1)
                        scores.masked_fill_((pos < 0) | (pos >= lens[:, None]), -torch.inf)
                    else:
                        scores.masked_fill_(torch.arange(cols, device="cuda")[None, :] >= lens[:, None], -torch.inf)
                    ref, indices = select_indices(scores, lens, 512, width, blocks, 2048)
                    expected = selected_pages(indices, lens, width, req, mapping)
                    result = torch.full_like(expected, -41)
                    test = dispatch(scores, lens, req, mapping, result, blocks, width, 512, 2048)
                    assert test is not None and torch.equal(ref, test)
                    assert torch.equal(result, expected), (i, m, width, consumer)
                    cases += 1
    print("Sparse page selections verified", cases)


if __name__ == "__main__":
    check()

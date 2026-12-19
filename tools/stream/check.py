"""Compare the streaming selection to torch.topk on an idle SM120 GPU."""
import torch
from sglang.srt.km_topk import stream, maximum8, groups_for
from sglang.kernels.ops.attention.dsv4.candidate_blocks import select_candidate_block_ids


def check():
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.manual_seed(219)
    comparisons = 0
    for rows, groups in groups_for().items():
        for width in (126975, 126976, 126977, 131072, 262144, 870400, 1048576, 1048841):
            for case in range(6):
                scores = torch.randn(rows, width, device="cuda").bfloat16().float()
                lengths = torch.full((rows,), width, device="cuda", dtype=torch.int64)
                if case == 0:
                    scores.zero_()
                elif case == 1:
                    scores.random_(0, 8)
                elif case == 2:
                    scores.fill_(-4)
                    scores[:, 1:512] = 9
                    scores[:, 713] = 7
                    scores[:, 1024:1031] = 7
                elif case == 3:
                    lengths[:5] = lengths.new_tensor([0, 1, 511, 512, width-7])
                elif case == 4:
                    lengths[::2] = 13183
                scores.masked_fill_(torch.arange(width, device="cuda")[None, :] >= lengths[:, None], -torch.inf)
                expected = scores.topk(512, dim=1, sorted=False).indices.sort(dim=1).values
                assert torch.equal(stream(scores, lengths, groups), expected), (rows, width, case)
                refs = select_candidate_block_ids(scores, lengths[:, None], 2048, 8)
                assert torch.equal(maximum8(scores, lengths, 2048), refs), (rows, width, case)
                comparisons += expected.numel()
    print("Selected positions verified", comparisons)


if __name__ == "__main__":
    check()

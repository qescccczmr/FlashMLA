"""SM100f BF16 flat-cache regression tests, including graph replay."""
import pytest
import torch

from flash_mla import flash_mla_sparse_fwd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell SM100f",
)


def inputs(rows, width):
    torch.manual_seed(123)
    q = torch.randn(rows, 96, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(2304, 1, 576, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(2304, (rows, 1, width), device="cuda", dtype=torch.int32)
    ids[:, :, 9::37] = -1
    lengths = torch.tensor([width, 0, 1, 63, 64, 65, 255, 256, 257],
                           device="cuda", dtype=torch.int32).repeat(rows)[:rows].clamp_max(width)
    return q, kv, ids, lengths


def run(q, kv, ids, lengths):
    return flash_mla_sparse_fwd(q, kv, ids, 576 ** -0.5, topk_length=lengths)


def check(args, result):
    q, kv, ids, lengths = args
    out, peak, lse = result
    assert out.shape == (*q.shape[:2], 512)
    for i, n in enumerate(lengths.tolist()):
        idx = ids[i, 0, :n]
        x = kv[idx[idx >= 0].long(), 0].float()
        if not x.numel():
            assert torch.all(out[i] == 0) and torch.isposinf(lse[i]).all()
            continue
        score = q[i].float() @ x.T * (576 ** -0.5)
        expected = score.softmax(-1) @ x[:, :512]
        torch.testing.assert_close(out[i].float(), expected, atol=0.012, rtol=0.02)
        torch.testing.assert_close(peak[i], score.amax(-1), atol=0.002, rtol=0.002)
        torch.testing.assert_close(lse[i], score.logsumexp(-1), atol=0.002, rtol=0.002)


@pytest.mark.parametrize("rows,width", [(1, 64), (8, 2048), (16, 512),
                                         (32, 256), (33, 576), (64, 2048)])
def test_shape(rows, width):
    args = inputs(rows, width)
    check(args, run(*args))


def test_graph_replay():
    args = inputs(8, 2048)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run(*args)
    for n in (0, 1, 65, 256, 2048):
        args[-1].fill_(n)
        graph.replay()
        check(args, result)


def test_rope_only_scores():
    q, kv, ids, lengths = inputs(1, 512)
    q[..., :512].zero_()
    args = q, kv, ids, lengths
    check(args, run(*args))

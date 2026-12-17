"""SM100f H96/D576 forward and paged decode. Build flash_mla.cuda first."""
import pytest
import torch

from flash_mla import flash_mla_sparse_fwd, flash_mla_with_kvcache, get_mla_metadata

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell SM100f",
)
SCALE = 192 ** -0.5


def inputs(rows, width):
    torch.manual_seed(123)
    q = torch.randn(rows, 96, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(2304, 1, 576, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(2304, (rows, 1, width), device="cuda", dtype=torch.int32)
    ids[:, :, 9::37] = -1
    ids[:, :, 31::127] = len(kv)  # invalid upper boundary
    lengths = torch.tensor([width, 0, 1, 63, 64, 65, 255, 256, 257],
                           device="cuda", dtype=torch.int32).repeat(rows)[:rows].clamp_max(width)
    return q, kv, ids, lengths


def run(q, kv, ids, lengths):
    return flash_mla_sparse_fwd(q, kv, ids, SCALE, topk_length=lengths)


def check(args, result):
    q, kv, ids, lengths = args
    out, peak, lse = result
    assert out.shape == (*q.shape[:2], 512) and out.dtype == torch.bfloat16
    assert lse.shape == q.shape[:2] and lse.dtype == torch.float32
    counts = [ids.size(-1)] * len(q) if lengths is None else lengths.tolist()
    for i, n in enumerate(counts):
        idx = ids[i, 0, :max(0, n)]
        x = kv[idx[(idx >= 0) & (idx < len(kv))].long(), 0].float()
        if not x.numel():
            assert torch.all(out[i] == 0) and torch.isposinf(lse[i]).all()
            if peak is not None:
                assert torch.isneginf(peak[i]).all()
            continue
        score = q[i].float() @ x.T * SCALE
        expected = score.softmax(-1) @ x[:, :512]
        torch.testing.assert_close(out[i].float(), expected, atol=0.015, rtol=0.02)
        if peak is not None:
            torch.testing.assert_close(peak[i], score.amax(-1), atol=0.002, rtol=0.002)
        torch.testing.assert_close(lse[i], score.logsumexp(-1), atol=0.002, rtol=0.002)


@pytest.mark.parametrize("rows,width", [(1, 64), (8, 2048), (9, 512), (16, 512),
                                         (17, 256), (32, 256), (33, 576), (64, 2048)])
def test_shape(rows, width):
    args = inputs(rows, width)
    check(args, run(*args))


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph, result


def test_graph_replay():
    args = inputs(8, 2048)
    graph, result = capture(lambda: run(*args))
    for n in (0, 1, 65, 256, 2048, 0, 257):
        args[-1].fill_(n)
        graph.replay()
        check(args, result)


@pytest.mark.parametrize("feature", [0, 255, 256, 319, 320, 511, 512, 575])
def test_fold_boundaries(feature):
    q, kv, ids, lengths = inputs(1, 512)
    q.zero_()
    q[:, :, feature] = 16
    args = q, kv, ids, None
    check(args, run(*args))


@pytest.mark.parametrize("rows", [1, 33])
def test_holes_poison_and_empty_rows(rows):
    q, kv, ids, lengths = inputs(rows, 2048)
    kv[0] = float("nan")
    lengths.fill_(129)
    ids.fill_(0)  # a valid ID after the live prefix must never be gathered
    ids[..., :129] = -1
    ids[0, 0, 128] = 1  # first live token in a non-initial tile
    check((q, kv, ids, lengths), run(q, kv, ids, lengths))


def pack(kv, page=64, gap=1):
    """Construct independent V3.2 records. Poison all inter-page padding."""
    n = len(kv)
    storage = torch.full((n // page, page + gap, 1, 656), 255,
                         device=kv.device, dtype=torch.uint8)
    cache = storage[:, :page]
    # Distinct, non-power-of-two scales detect group swaps and exponent truncation.
    scale = torch.tensor([0.011, 0.016, 0.021, 0.027], device=kv.device)
    scale = scale[None, :] * (1 + (torch.arange(n, device=kv.device) % 7)[:, None] / 8)
    latent = kv[:, 0, :512].float().reshape(n, 4, 128)
    f8 = (latent / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    cache[..., :512].copy_(f8.view(torch.uint8).reshape(n // page, page, 1, 512))
    cache[..., 512:528].copy_(scale.view(torch.uint8).reshape(n // page, page, 1, 16))
    cache[..., 528:].copy_(kv[..., 512:].view(torch.uint8).reshape(n // page, page, 1, 128))
    ref = kv.clone()
    ref[:, 0, :512] = (f8.float() * scale[..., None]).reshape(n, 512).bfloat16()
    return cache, ref


def decode(q, cache, ids, lengths, meta):
    b, sq = ids.shape[:2]
    o, lse = flash_mla_with_kvcache(
        q.view(b, sq, 96, 576), cache, None, None, 512, meta,
        softmax_scale=SCALE, is_fp8_kvcache=True, indices=ids, topk_length=lengths,
    )
    assert lse.shape == (b, 96, sq)
    assert meta.tile_scheduler_metadata is None and meta.num_splits is None
    return o.flatten(0, 1), None, lse.transpose(1, 2).flatten(0, 1)


@pytest.mark.parametrize("b,sq,gap,mode", [(1, 1, 0, "full"), (4, 2, 1, "request"),
                                           (8, 2, 1, "row"), (33, 1, 1, "row")])
def test_paged_fp8(b, sq, gap, mode):
    q, kv, ids, lengths = inputs(b * sq, 2048)
    cache, ref = pack(kv, gap=gap)
    ids[:, 0, :6] = torch.tensor([0, 63, 64, 65, len(kv)-1, 64], device=q.device)
    if mode == "full":
        lens = expect_lengths = None
    elif mode == "request":
        lens = lengths[:b]
        expect_lengths = lens.repeat_interleave(sq)
    else:
        lens = lengths.view(b, sq)
        expect_lengths = lengths
    result = decode(q, cache, ids.view(b, sq, -1), lens, get_mla_metadata()[0])
    check((q, ref, ids, expect_lengths), result)


def test_paged_graph_replay():
    q, kv, ids, lengths = inputs(8, 2048)
    cache, ref = pack(kv)
    meta, _ = get_mla_metadata()
    graph, result = capture(lambda: decode(q, cache, ids.view(4, 2, -1), lengths.view(4, 2), meta))
    for n in (2048, 0, 256, 1, 513):
        lengths.copy_((torch.arange(8, device=q.device) * 63 + n).clamp_max(2048))
        lengths[0] = n
        ids[0, 0, 0] = n % 97
        graph.replay()
        check((q, ref, ids, lengths), result)


def test_invalid_inputs():
    q, kv, ids, lengths = inputs(2, 128)
    with pytest.raises(RuntimeError, match="divisible by 64"):
        run(q, kv, ids[..., :65].contiguous(), lengths)
    cache, _ = pack(kv)
    with pytest.raises(RuntimeError, match="topk_length"):
        decode(q, cache, ids.view(1, 2, -1), lengths, get_mla_metadata()[0])


def test_other_device():
    device = 1
    if torch.cuda.device_count() <= device or torch.cuda.get_device_capability(device)[0] != 10:
        pytest.skip("needs a second SM100f GPU")
    with torch.cuda.device(device):
        args = inputs(2, 128)
    with torch.cuda.device(0):
        check(args, run(*args))
        assert torch.cuda.current_device() == 0


def test_paged_rope_and_empty_partitions():
    q, kv, ids, lengths = inputs(1, 2048)
    q[..., :512] = 0
    cache, ref = pack(kv)
    # Exercise the public FP8 dtype and poison a valid record past the prefix.
    cache[0, 0].fill_(255)
    ids.fill_(0)
    ids[..., :129] = -1
    ids[0, 0, 64] = 63
    ids[0, 0, 128] = 64
    lengths.fill_(129)
    result = decode(q, cache.view(torch.float8_e4m3fn), ids, lengths, get_mla_metadata()[0])
    check((q, ref, ids, lengths), result)


def test_legacy_h128_d512():
    # Exercise the pre-existing small-TopK template with no H96 features.
    q, kv, ids, lengths = inputs(2, 64)
    q = torch.randn(2, 128, 512, device=q.device, dtype=q.dtype)
    kv = kv[..., :512].contiguous()
    ids.clamp_max_(len(kv) - 1)
    lengths.fill_(64)
    check((q, kv, ids, lengths), run(q, kv, ids, lengths))

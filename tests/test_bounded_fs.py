"""Unit tests for BoundedFileSystemTierManager (LRU eviction, pinning, lookup invalidation)."""
from __future__ import annotations

import os
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import TransferJob
from vllm_exl3.bounded_fs import BoundedFileSystemTierManager, register_tier


def _make_spec(block_size: int):
    return SimpleNamespace(
        blocks_per_chunk=1,
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        config=SimpleNamespace(
            groups=[SimpleNamespace(tokens_per_block=448, layer_names=["layer.0"])],
            parallel=SimpleNamespace(
                tp_size=2,
                pp_size=1,
                pcp_size=1,
                dcp_size=1,
                rank=0,
                is_parallelism_agnostic=True,
            ),
            model=SimpleNamespace(name="test_model", dtype="float16"),
            cache=SimpleNamespace(tokens_per_hash=448),
            canonical_layout=False,
            replicated_layout=False,
            kv_cache_layout=None,
        ),
        kv_bytes_per_chunk=block_size,
    )


def _key(i: int, group_idx: int = 0) -> OffloadKey:
    return make_offload_key(i.to_bytes(16, "big"), group_idx)


def _wait_jobs(mgr, expected: int, timeout: float = 5.0):
    done = []
    deadline = time.monotonic() + timeout
    while len(done) < expected and time.monotonic() < deadline:
        done.extend(mgr.get_finished_jobs())
        if len(done) < expected:
            time.sleep(0.005)
    assert len(done) == expected, f"Expected {expected} jobs, got {len(done)}"
    return done


def _resolve_lookup(mgr, key: OffloadKey, req: ReqContext, timeout: float = 5.0) -> LookupResult:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = mgr.lookup(key, req)
        if res is not LookupResult.RETRY:
            return res
        mgr.on_schedule_end(SimpleNamespace())
        time.sleep(0.005)
    raise TimeoutError(f"lookup did not resolve for {key}")


def _count_bin_files(root: str) -> int:
    total = 0
    for _, _, files in os.walk(root):
        total += sum(1 for f in files if f.endswith(".bin"))
    return total


def test_bounded_fs_lru_eviction_and_reload():
    block_size = 4096 * 4  # 16 KiB aligned for O_DIRECT
    num_primary = 16
    buf = np.zeros((num_primary, block_size), dtype=np.uint8)
    for i in range(num_primary):
        buf[i, :] = (i + 1) & 0xFF
    view = memoryview(buf)

    with tempfile.TemporaryDirectory() as tmp:
        mgr = BoundedFileSystemTierManager(
            offloading_spec=_make_spec(block_size),
            primary_kv_view=view,
            tier_type="bounded_fs",
            root_dir=tmp,
            n_read_threads=2,
            n_write_threads=2,
            max_bytes=4 * block_size,  # cap at 4 blocks
        )
        try:
            req = ReqContext(req_id="req-1")
            # Store blocks 0, 1, 2, 3 (fills cap to 4).
            for i in range(4):
                mgr.submit_store(
                    TransferJob(
                        job_id=i,
                        keys=(_key(i),),
                        chunk_ids=np.array([i], dtype=np.int64),
                        is_promotion=False,
                        req_context=req,
                    )
                )
            res = _wait_jobs(mgr, 4)
            assert all(r.success for r in res)
            assert _count_bin_files(tmp) == 4

            # Touch block 0 and block 1, then touch 0 again so LRU order is [2, 3, 1, 0].
            assert _resolve_lookup(mgr, _key(0), req) is LookupResult.HIT
            assert _resolve_lookup(mgr, _key(1), req) is LookupResult.HIT
            assert _resolve_lookup(mgr, _key(0), req) is LookupResult.HIT

            # Store blocks 4 and 5 -> should evict 2 and 3, keeping [1, 0, 4, 5].
            mgr.submit_store(
                TransferJob(
                    job_id=10,
                    keys=(_key(4), _key(5)),
                    chunk_ids=np.array([4, 5], dtype=np.int64),
                    is_promotion=False,
                    req_context=req,
                )
            )
            res = _wait_jobs(mgr, 1)
            assert res[0].success
            assert _count_bin_files(tmp) == 4
            assert len(mgr._stored) == 4
            assert mgr._evicted_blocks == 2

            # Evicted key 2 must be a MISS even for a new request; key 1 & 0 remain HIT.
            req2 = ReqContext(req_id="req-2")
            assert _resolve_lookup(mgr, _key(2), req2) is LookupResult.MISS
            assert _resolve_lookup(mgr, _key(3), req2) is LookupResult.MISS
            assert _resolve_lookup(mgr, _key(1), req2) is LookupResult.HIT
            assert _resolve_lookup(mgr, _key(0), req2) is LookupResult.HIT
            assert _resolve_lookup(mgr, _key(5), req2) is LookupResult.HIT

            # Also verify mark_miss invalidated a previously-RESOLVED HIT for the same req:
            # Resolve key 4 on req (cached as HIT), then touch 0, 5, 1 so 4 is strictly LRU,
            # then store 6 & 7 so 4 and 0 are evicted.
            assert _resolve_lookup(mgr, _key(4), req) is LookupResult.HIT
            assert _resolve_lookup(mgr, _key(0), req2) is LookupResult.HIT
            assert _resolve_lookup(mgr, _key(5), req2) is LookupResult.HIT
            assert _resolve_lookup(mgr, _key(1), req2) is LookupResult.HIT
            mgr.submit_store(
                TransferJob(
                    job_id=11,
                    keys=(_key(6), _key(7)),
                    chunk_ids=np.array([6, 7], dtype=np.int64),
                    is_promotion=False,
                    req_context=req2,
                )
            )
            res = _wait_jobs(mgr, 1)
            assert res[0].success
            assert _count_bin_files(tmp) == 4
            assert _key(4) not in mgr._stored and _key(0) not in mgr._stored
            assert _resolve_lookup(mgr, _key(4), req) is LookupResult.MISS

            # Reload surviving blocks 5 and 7 into primary slots 10 and 11 and verify byte-exact data.
            buf[10, :] = 0
            buf[11, :] = 0
            mgr.submit_load(
                TransferJob(
                    job_id=20,
                    keys=(_key(5), _key(7)),
                    chunk_ids=np.array([10, 11], dtype=np.int64),
                    is_promotion=True,
                    req_context=req2,
                )
            )
            res = _wait_jobs(mgr, 1)
            assert res[0].success
            assert np.all(buf[10] == 6)
            assert np.all(buf[11] == 8)

            # Pinning test: oldest surviving block is 0. Pin it as in-flight load, store block 8.
            # Block 0 must remain; next-oldest unpinned (6) must be evicted instead.
            oldest = next(iter(mgr._stored))
            mgr._inflight_load[oldest] = 1
            mgr.submit_store(
                TransferJob(
                    job_id=30,
                    keys=(_key(8),),
                    chunk_ids=np.array([8], dtype=np.int64),
                    is_promotion=False,
                    req_context=req2,
                )
            )
            res = _wait_jobs(mgr, 1)
            assert res[0].success
            mgr._inflight_load.pop(oldest, None)
            assert oldest in mgr._stored
            assert _count_bin_files(tmp) == 4
        finally:
            mgr.shutdown()


def test_bounded_fs_active_prefix_protection():
    """Active conversations hitting in GPU/RAM (no NVMe lookup) keep their root blocks protected."""
    block_size = 4096 * 4
    buf = np.zeros((16, block_size), dtype=np.uint8)
    for i in range(16):
        buf[i, :] = (i + 1) & 0xFF
    view = memoryview(buf)

    with tempfile.TemporaryDirectory() as tmp:
        mgr = BoundedFileSystemTierManager(
            offloading_spec=_make_spec(block_size),
            primary_kv_view=view,
            tier_type="bounded_fs",
            root_dir=tmp,
            n_read_threads=2,
            n_write_threads=2,
            max_bytes=4 * block_size,
        )
        try:
            # Conversation A stores blocks 0 (root) and 1 (tail) first.
            req_a1 = ReqContext(req_id="req-a1")
            req_a1.set_offload_key_position(_key(0), 448)
            req_a1.set_offload_key_position(_key(1), 896)
            mgr.submit_store(
                TransferJob(0, (_key(0), _key(1)), np.array([0, 1], dtype=np.int64), False, req_a1)
            )
            assert all(r.success for r in _wait_jobs(mgr, 1))
            mgr.on_request_finished(req_a1)

            # Dead conversation B stores blocks 2 and 3 afterward (so B is newer than A initially).
            req_b = ReqContext(req_id="req-b")
            req_b.set_offload_key_position(_key(2), 448)
            req_b.set_offload_key_position(_key(3), 896)
            mgr.submit_store(
                TransferJob(1, (_key(2), _key(3)), np.array([2, 3], dtype=np.int64), False, req_b)
            )
            assert all(r.success for r in _wait_jobs(mgr, 1))
            mgr.on_request_finished(req_b)

            # Conversation A runs a warm turn (hits GPU/RAM, no NVMe lookup or store) and finishes.
            req_a2 = ReqContext(req_id="req-a2")
            req_a2.set_offload_key_position(_key(0), 448)
            req_a2.set_offload_key_position(_key(1), 896)
            mgr.on_request_finished(req_a2)

            # New conversation C stores blocks 4 and 5 -> dead B (2, 3) must be evicted, A (0, 1) kept!
            req_c = ReqContext(req_id="req-c")
            req_c.set_offload_key_position(_key(4), 448)
            req_c.set_offload_key_position(_key(5), 896)
            mgr.submit_store(
                TransferJob(2, (_key(4), _key(5)), np.array([4, 5], dtype=np.int64), False, req_c)
            )
            assert all(r.success for r in _wait_jobs(mgr, 1))
            assert _key(0) in mgr._stored and _key(1) in mgr._stored
            assert _key(2) not in mgr._stored and _key(3) not in mgr._stored

            # One more block (6) forces evicting 1 block from A: tail (1) must go before root (0)!
            req_d = ReqContext(req_id="req-d")
            req_d.set_offload_key_position(_key(6), 448)
            mgr.submit_store(
                TransferJob(3, (_key(6),), np.array([6], dtype=np.int64), False, req_d)
            )
            assert all(r.success for r in _wait_jobs(mgr, 1))
            assert _key(0) in mgr._stored and _key(1) not in mgr._stored
            assert _count_bin_files(tmp) == 4
        finally:
            mgr.shutdown()


def test_register_tier():
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

    register_tier()
    cls = SecondaryTierFactory.get_tier_class({"type": "bounded_fs"})
    assert cls is BoundedFileSystemTierManager


if __name__ == "__main__":
    test_register_tier()
    test_bounded_fs_lru_eviction_and_reload()
    test_bounded_fs_active_prefix_protection()
    print("ALL BOUNDED_FS TESTS PASSED")

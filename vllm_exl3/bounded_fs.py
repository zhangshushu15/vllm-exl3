"""LRU-bounded filesystem secondary tier for vLLM's TieringOffloadingSpec.

vLLM's built-in FileSystemTierManager never deletes block files, so four servers sharing /nvme2 (869 GiB) filled the
disk to ENOSPC ~2.5 hours into a 72-task Terminal-Bench pass. This subclass enforces a per-server byte budget with LRU
eviction, keeps in-flight load/store blocks pinned, and invalidates evicted keys in FsAsyncLookupManager.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
import contextlib
import os
from typing import TYPE_CHECKING

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext
from vllm.v1.kv_offload.tiering.base import JobId, JobResult, TransferJob
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec
    from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector

logger = init_logger(__name__)


class BoundedFileSystemTierManager(FileSystemTierManager):
    """FileSystemTierManager with a strict per-server byte cap and LRU eviction."""

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        root_dir: str,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: "BackpressureDetector | None" = None,
        max_gib: float = 160.0,
        max_bytes: int | None = None,
    ):
        super().__init__(
            offloading_spec=offloading_spec,
            primary_kv_view=primary_kv_view,
            tier_type=tier_type,
            root_dir=root_dir,
            n_read_threads=n_read_threads,
            n_write_threads=n_write_threads,
            enable_kv_events=enable_kv_events,
            locality=locality,
            backpressure_detector=backpressure_detector,
        )
        cap = int(max_bytes) if max_bytes is not None else int(max_gib * (1 << 30))
        if cap < self._block_size:
            raise ValueError(
                f"BoundedFileSystemTierManager: max_bytes ({cap}) < block_size ({self._block_size})"
            )
        self._max_bytes = cap
        self._max_blocks = cap // self._block_size
        # Ordered LRU -> MRU of blocks known to exist on disk.
        self._stored: OrderedDict[OffloadKey, str] = OrderedDict()
        # Refcounts of keys currently being written or read on worker threads.
        self._inflight_store: dict[OffloadKey, int] = {}
        self._inflight_load: dict[OffloadKey, int] = {}
        # Mirror job keys because super().get_finished_jobs() pops _store_jobs/_load_job_keys.
        self._tracked_stores: dict[JobId, list[OffloadKey]] = {}
        self._tracked_loads: dict[JobId, list[OffloadKey]] = {}
        # Track last touched prefix length per active request so repeated stores are O(1).
        self._touched_req_len: dict[str, int] = {}
        self._evicted_blocks = 0
        self._next_evict_log = 1000
        logger.warning(
            "exl3 bounded_fs: root=%s, block_size=%d bytes (%.2f MiB), cap=%.2f GiB (%d blocks)",
            root_dir,
            self._block_size,
            self._block_size / (1 << 20),
            self._max_bytes / (1 << 30),
            self._max_blocks,
        )

    def _touch_request_keys(self, req_context: ReqContext | None, force: bool = False) -> None:
        """Refresh all on-disk prefix blocks of an active request to MRU (tail first, root newest).

        Active long conversations hit in GPU/RAM without calling secondary lookup(); touching their
        prefix keys here keeps dead finished tasks at the LRU head and ensures any partial eviction
        trims from the tail rather than invalidating block 0 of an active prefix chain.
        """
        if req_context is None:
            return
        positions = getattr(req_context, "_offload_key_positions", None)
        if not positions:
            return
        req_id = req_context.req_id
        n = len(positions)
        if not force and self._touched_req_len.get(req_id, 0) >= n:
            return
        self._touched_req_len[req_id] = n
        stored = self._stored
        # Sort by descending end-token position so root blocks (smallest position) end up newest.
        for k, _ in sorted(positions.items(), key=lambda kv: kv[1], reverse=True):
            if k in stored:
                stored.move_to_end(k)

    def _evict_for(self, n_incoming: int) -> None:
        """Evict oldest unpinned blocks so resident + in-flight + incoming <= _max_blocks."""
        budget_for_stored = max(0, self._max_blocks - len(self._inflight_store) - n_incoming)
        need = len(self._stored) - budget_for_stored
        if need <= 0:
            return

        evicted_keys: list[OffloadKey] = []
        evicted_paths: list[str] = []
        for key, path in self._stored.items():
            if len(evicted_keys) >= need:
                break
            if key in self._inflight_load or key in self._inflight_store:
                continue
            evicted_keys.append(key)
            evicted_paths.append(path)

        if not evicted_keys:
            return

        for key, path in zip(evicted_keys, evicted_paths):
            del self._stored[key]
            with contextlib.suppress(FileNotFoundError, OSError):
                os.unlink(path)

        # Invalidate any RESOLVED lookup verdicts after unlinking so future lookups
        # see the missing file and don't issue doomed loads.
        self._lookup_manager.mark_miss(evicted_keys)

        self._evicted_blocks += len(evicted_keys)
        if self._evicted_blocks >= self._next_evict_log:
            logger.info(
                "exl3 bounded_fs: evicted %d blocks total (resident=%d/%d, %.2f GiB)",
                self._evicted_blocks,
                len(self._stored),
                self._max_blocks,
                (len(self._stored) * self._block_size) / (1 << 30),
            )
            while self._next_evict_log <= self._evicted_blocks:
                self._next_evict_log += 1000

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if key in self._stored:
            self._stored.move_to_end(key)
        return super().lookup(key, req_context)

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        self._touch_request_keys(job_metadata.req_context, force=False)
        keys = list(job_metadata.keys)
        unique_keys = list(dict.fromkeys(keys))
        n_new = sum(1 for k in unique_keys if k not in self._stored and k not in self._inflight_store)
        if n_new > 0:
            self._evict_for(n_new)
        for k in keys:
            if k in self._stored:
                self._stored.move_to_end(k)
            self._inflight_store[k] = self._inflight_store.get(k, 0) + 1
        self._tracked_stores[job_metadata.job_id] = keys
        super().submit_store(job_metadata)

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._touch_request_keys(req_context, force=True)
        self._touched_req_len.pop(req_context.req_id, None)
        super().on_request_finished(req_context)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        for k in keys:
            if k in self._stored:
                self._stored.move_to_end(k)
            self._inflight_load[k] = self._inflight_load.get(k, 0) + 1
        self._tracked_loads[job_metadata.job_id] = keys
        super().submit_load(job_metadata)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = list(super().get_finished_jobs())
        for res in results:
            store_keys = self._tracked_stores.pop(res.job_id, None)
            if store_keys is not None:
                for k in store_keys:
                    cnt = self._inflight_store.get(k, 0) - 1
                    if cnt <= 0:
                        self._inflight_store.pop(k, None)
                    else:
                        self._inflight_store[k] = cnt
                if res.success:
                    for k in store_keys:
                        self._stored[k] = self.file_mapper.get_file_name(k)
                        self._stored.move_to_end(k)
                else:
                    # A partial batch store may have written earlier files before raising.
                    for k in store_keys:
                        p = self.file_mapper.get_file_name(k)
                        if os.path.exists(p):
                            self._stored[k] = p
                            self._stored.move_to_end(k)

            load_keys = self._tracked_loads.pop(res.job_id, None)
            if load_keys is not None:
                for k in load_keys:
                    cnt = self._inflight_load.get(k, 0) - 1
                    if cnt <= 0:
                        self._inflight_load.pop(k, None)
                    else:
                        self._inflight_load[k] = cnt
                if not res.success:
                    n_ok = len(res.successful_keys) if res.successful_keys else 0
                    for k in load_keys[n_ok:]:
                        self._stored.pop(k, None)
        return results


def register_tier() -> None:
    """Register 'bounded_fs' with vLLM's SecondaryTierFactory (idempotent)."""
    try:
        from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
    except ImportError:
        logger.debug("exl3 bounded_fs: SecondaryTierFactory unavailable in this vLLM build; skipping tier registration")
        return

    if "bounded_fs" not in SecondaryTierFactory._registry:
        SecondaryTierFactory.register_tier(
            "bounded_fs",
            "vllm_exl3.bounded_fs",
            "BoundedFileSystemTierManager",
        )

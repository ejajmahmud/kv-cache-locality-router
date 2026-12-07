"""Prefix-hash and consistent-hash inference router with bounded-load balancing."""
import bisect
import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

TokenType = Union[int, str]


def hash_prefix_blocks(
    tokens: Sequence[TokenType],
    block_size: int = 16,
    include_partial_tail: bool = False,
) -> List[str]:
    """Compute chained SHA-256 prefix block hashes for a token sequence."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    hashes: List[str] = []
    prev_digest = "kv-root-v1"
    total = len(tokens)
    limit = total if include_partial_tail else (total // block_size) * block_size
    for start in range(0, limit, block_size):
        chunk = tokens[start : start + block_size]
        if len(chunk) < block_size and not include_partial_tail:
            break
        payload = prev_digest + "|" + "\x1f".join(str(t) for t in chunk)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        hashes.append(digest)
        prev_digest = digest
    return hashes


@dataclass
class WorkerState:
    """Live capacity and warm KV prefix residency state for an inference worker."""

    worker_id: str
    max_inflight: int = 16
    capacity_blocks: int = 4096
    weight: int = 1
    healthy: bool = True
    inflight: int = 0
    latency_ema_ms: float = 50.0
    routed_count: int = 0
    shed_count: int = 0
    warm_blocks: "OrderedDict[str, int]" = field(default_factory=OrderedDict)

    @property
    def load_ratio(self) -> float:
        if self.max_inflight <= 0:
            return 1.0
        return self.inflight / float(self.max_inflight)

    def touch_blocks(self, block_hashes: Sequence[str], seq_no: int) -> None:
        """Record or refresh warm KV block hashes with LRU eviction."""
        for bh in block_hashes:
            if bh in self.warm_blocks:
                self.warm_blocks.move_to_end(bh)
            self.warm_blocks[bh] = seq_no
        while len(self.warm_blocks) > self.capacity_blocks:
            self.warm_blocks.popitem(last=False)

    def longest_prefix_match(self, block_hashes: Sequence[str]) -> int:
        """Return contiguous prefix block count cached on this worker."""
        matched = 0
        for bh in block_hashes:
            if bh in self.warm_blocks:
                matched += 1
            else:
                break
        return matched


@dataclass
class RoutingRequest:
    """Incoming inference request carrying prefix tokens and scheduling hints."""

    request_id: str
    prefix_tokens: Sequence[TokenType]
    priority: int = 1
    allow_shed: bool = True
    estimated_new_tokens: int = 128


@dataclass
class RoutingDecision:
    """Result of routing a request across the worker pool."""

    request_id: str
    selected_worker: Optional[str]
    matched_blocks: int
    total_blocks: int
    matched_prefix_tokens: int
    prefix_hit_ratio: float
    routing_reason: str
    shed: bool
    candidate_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class RouterMetrics:
    """Aggregate router performance and overload shedding statistics."""

    total_requests: int
    routed_requests: int
    shed_requests: int
    warm_hits: int
    spillover_routes: int
    avg_prefix_hit_ratio: float
    worker_inflight: Dict[str, int]
    worker_warm_blocks: Dict[str, int]


class ConsistentHashRing:
    """Virtual-node SHA-256 consistent hash ring for deterministic worker ordering."""

    def __init__(self, vnodes_per_weight: int = 64) -> None:
        if vnodes_per_weight <= 0:
            raise ValueError("vnodes_per_weight must be positive")
        self.vnodes_per_weight = vnodes_per_weight
        self._positions: List[int] = []
        self._ring_workers: List[str] = []
        self._weights: Dict[str, int] = {}

    def add_worker(self, worker_id: str, weight: int = 1) -> None:
        if worker_id in self._weights:
            self.remove_worker(worker_id)
        self._weights[worker_id] = max(1, weight)
        self._rebuild()

    def remove_worker(self, worker_id: str) -> None:
        if worker_id in self._weights:
            del self._weights[worker_id]
            self._rebuild()

    def _rebuild(self) -> None:
        entries: List[Tuple[int, str]] = []
        for worker_id, weight in sorted(self._weights.items()):
            count = self.vnodes_per_weight * weight
            for idx in range(count):
                key = f"{worker_id}#vn{idx}".encode("utf-8")
                pos = int(hashlib.sha256(key).hexdigest()[:16], 16)
                entries.append((pos, worker_id))
        entries.sort(key=lambda item: item[0])
        self._positions = [e[0] for e in entries]
        self._ring_workers = [e[1] for e in entries]

    def preference_list(self, key: str, limit: Optional[int] = None) -> List[str]:
        """Return unique workers ordered clockwise from hash(key)."""
        if not self._positions:
            return []
        target_pos = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
        idx = bisect.bisect_left(self._positions, target_pos)
        total = len(self._positions)
        seen = set()
        ordered: List[str] = []
        target_count = limit if limit is not None else len(self._weights)
        for offset in range(total):
            wid = self._ring_workers[(idx + offset) % total]
            if wid not in seen:
                seen.add(wid)
                ordered.append(wid)
                if len(ordered) >= target_count:
                    break
        return ordered


class KVCacheLocalityRouter:
    """Routes multi-turn LLM requests via KV prefix affinity and bounded loads."""

    def __init__(
        self,
        block_size: int = 16,
        load_factor_bound: float = 1.25,
        locality_weight: float = 0.65,
        load_weight: float = 0.25,
        latency_weight: float = 0.10,
        min_priority_to_bypass_shed: int = 10,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if load_factor_bound < 1.0:
            raise ValueError("load_factor_bound must be >= 1.0")
        self.block_size = block_size
        self.load_factor_bound = load_factor_bound
        self.locality_weight = locality_weight
        self.load_weight = load_weight
        self.latency_weight = latency_weight
        self.min_priority_to_bypass_shed = min_priority_to_bypass_shed

        self.workers: Dict[str, WorkerState] = {}
        self.ring = ConsistentHashRing()
        self._seq_no = 0
        self._active_requests: Dict[str, str] = {}
        self._total_requests = 0
        self._routed_requests = 0
        self._shed_requests = 0
        self._warm_hits = 0
        self._spillover_routes = 0
        self._hit_ratio_sum = 0.0

    def register_worker(
        self,
        worker_id: str,
        max_inflight: int = 16,
        capacity_blocks: int = 4096,
        weight: int = 1,
        healthy: bool = True,
    ) -> WorkerState:
        state = WorkerState(
            worker_id=worker_id,
            max_inflight=max_inflight,
            capacity_blocks=capacity_blocks,
            weight=max(1, weight),
            healthy=healthy,
        )
        self.workers[worker_id] = state
        if healthy:
            self.ring.add_worker(worker_id, weight=state.weight)
        return state

    def set_worker_health(self, worker_id: str, healthy: bool) -> None:
        if worker_id not in self.workers:
            raise KeyError(f"Unknown worker: {worker_id}")
        worker = self.workers[worker_id]
        worker.healthy = healthy
        if healthy:
            self.ring.add_worker(worker_id, weight=worker.weight)
        else:
            self.ring.remove_worker(worker_id)

    def warm_prefix(self, worker_id: str, prefix_tokens: Sequence[TokenType]) -> int:
        if worker_id not in self.workers:
            raise KeyError(f"Unknown worker: {worker_id}")
        self._seq_no += 1
        blocks = hash_prefix_blocks(prefix_tokens, block_size=self.block_size)
        self.workers[worker_id].touch_blocks(blocks, self._seq_no)
        return len(blocks)

    def evict_worker_cache(self, worker_id: str) -> None:
        if worker_id not in self.workers:
            raise KeyError(f"Unknown worker: {worker_id}")
        self.workers[worker_id].warm_blocks.clear()

    def _bounded_cap(self, healthy_workers: Sequence[WorkerState]) -> int:
        total_inflight = sum(w.inflight for w in healthy_workers) + 1
        avg_load = total_inflight / float(len(healthy_workers))
        return max(1, int(math.ceil(avg_load * self.load_factor_bound)))

    def _score_worker(
        self,
        worker: WorkerState,
        matched_blocks: int,
        total_blocks: int,
        ring_rank: int,
        pool_size: int,
        max_latency: float,
    ) -> float:
        hit_ratio = (matched_blocks / float(total_blocks)) if total_blocks > 0 else 0.0
        ring_bonus = ((pool_size - ring_rank) / float(max(1, pool_size))) * 0.15
        locality_score = hit_ratio if total_blocks > 0 and matched_blocks > 0 else ring_bonus
        load_headroom = max(0.0, 1.0 - worker.load_ratio)
        lat_norm = 1.0 - min(1.0, worker.latency_ema_ms / max(1.0, max_latency))
        return (
            self.locality_weight * locality_score
            + self.load_weight * load_headroom
            + self.latency_weight * lat_norm
        )

    def route(self, request: RoutingRequest) -> RoutingDecision:
        """Select optimal healthy worker or shed gracefully if pool is saturated."""
        self._total_requests += 1
        self._seq_no += 1
        block_hashes = hash_prefix_blocks(request.prefix_tokens, block_size=self.block_size)
        total_blocks = len(block_hashes)
        healthy = [w for w in self.workers.values() if w.healthy]

        if not healthy:
            self._shed_requests += 1
            return RoutingDecision(
                request_id=request.request_id,
                selected_worker=None,
                matched_blocks=0,
                total_blocks=total_blocks,
                matched_prefix_tokens=0,
                prefix_hit_ratio=0.0,
                routing_reason="no_healthy_workers",
                shed=True,
            )

        ring_key = block_hashes[0] if block_hashes else request.request_id
        ring_order = self.ring.preference_list(ring_key)
        ring_rank_map = {wid: idx for idx, wid in enumerate(ring_order)}
        pool_size = len(healthy)
        max_latency = max((w.latency_ema_ms for w in healthy), default=100.0)
        bounded_cap = self._bounded_cap(healthy)

        scores: Dict[str, float] = {}
        matches: Dict[str, int] = {}
        for w in healthy:
            m = w.longest_prefix_match(block_hashes)
            matches[w.worker_id] = m
            scores[w.worker_id] = round(
                self._score_worker(
                    w,
                    matched_blocks=m,
                    total_blocks=total_blocks,
                    ring_rank=ring_rank_map.get(w.worker_id, pool_size - 1),
                    pool_size=pool_size,
                    max_latency=max_latency,
                ),
                6,
            )

        ranked = sorted(
            healthy,
            key=lambda w: (-scores[w.worker_id], w.inflight, ring_rank_map.get(w.worker_id, 9999), w.worker_id),
        )

        # Pick first candidate under both hard max_inflight and bounded-load ceiling
        eligible_bounded = [w for w in ranked if w.inflight < w.max_inflight and w.inflight < bounded_cap]
        eligible_hard = [w for w in ranked if w.inflight < w.max_inflight]

        chosen: Optional[WorkerState] = None
        reason = "consistent_hash"
        top_affinity = ranked[0]

        if eligible_bounded:
            chosen = eligible_bounded[0]
            if chosen.worker_id != top_affinity.worker_id and matches[top_affinity.worker_id] > 0:
                reason = "bounded_load_spillover"
                self._spillover_routes += 1
            elif matches[chosen.worker_id] > 0:
                reason = "warm_prefix_hit"
        elif eligible_hard:
            # All workers are near/above bounded ceiling, pick least loaded under hard limit
            chosen = min(eligible_hard, key=lambda w: (w.load_ratio, -scores[w.worker_id], w.worker_id))
            reason = "bounded_load_spillover"
            self._spillover_routes += 1

        if chosen is None:
            if request.allow_shed and request.priority < self.min_priority_to_bypass_shed:
                self._shed_requests += 1
                return RoutingDecision(
                    request_id=request.request_id,
                    selected_worker=None,
                    matched_blocks=0,
                    total_blocks=total_blocks,
                    matched_prefix_tokens=0,
                    prefix_hit_ratio=0.0,
                    routing_reason="shed_overloaded",
                    shed=True,
                    candidate_scores=scores,
                )
            # High-priority bypass: assign least-loaded healthy worker even above max_inflight
            chosen = min(healthy, key=lambda w: (w.load_ratio, w.inflight, w.worker_id))
            reason = "priority_overload_bypass"

        chosen.inflight += 1
        chosen.routed_count += 1
        self._routed_requests += 1
        self._active_requests[request.request_id] = chosen.worker_id

        matched_cnt = matches[chosen.worker_id]
        if matched_cnt > 0:
            self._warm_hits += 1
        hit_ratio = (matched_cnt / float(total_blocks)) if total_blocks > 0 else 0.0
        self._hit_ratio_sum += hit_ratio

        if block_hashes:
            chosen.touch_blocks(block_hashes, self._seq_no)

        return RoutingDecision(
            request_id=request.request_id,
            selected_worker=chosen.worker_id,
            matched_blocks=matched_cnt,
            total_blocks=total_blocks,
            matched_prefix_tokens=matched_cnt * self.block_size,
            prefix_hit_ratio=round(hit_ratio, 4),
            routing_reason=reason,
            shed=False,
            candidate_scores=scores,
        )

    def release(
        self,
        worker_id: Optional[str],
        request_id: str,
        latency_ms: Optional[float] = None,
        cache_prefix_tokens: Optional[Sequence[TokenType]] = None,
    ) -> None:
        """Release an inflight slot after request completion and update cache/EMA."""
        resolved_wid = worker_id or self._active_requests.pop(request_id, None)
        if resolved_wid is None or resolved_wid not in self.workers:
            return
        self._active_requests.pop(request_id, None)
        worker = self.workers[resolved_wid]
        if worker.inflight > 0:
            worker.inflight -= 1
        if latency_ms is not None and latency_ms >= 0.0:
            worker.latency_ema_ms = 0.8 * worker.latency_ema_ms + 0.2 * latency_ms
        if cache_prefix_tokens:
            self._seq_no += 1
            blocks = hash_prefix_blocks(cache_prefix_tokens, block_size=self.block_size)
            worker.touch_blocks(blocks, self._seq_no)

    def metrics(self) -> RouterMetrics:
        avg_hit = (
            self._hit_ratio_sum / float(self._routed_requests)
            if self._routed_requests > 0
            else 0.0
        )
        return RouterMetrics(
            total_requests=self._total_requests,
            routed_requests=self._routed_requests,
            shed_requests=self._shed_requests,
            warm_hits=self._warm_hits,
            spillover_routes=self._spillover_routes,
            avg_prefix_hit_ratio=round(avg_hit, 4),
            worker_inflight={wid: w.inflight for wid, w in self.workers.items()},
            worker_warm_blocks={wid: len(w.warm_blocks) for wid, w in self.workers.items()},
        )

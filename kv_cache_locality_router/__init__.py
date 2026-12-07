"""KV Cache Locality Router: prefix-affinity and bounded-load LLM routing."""
from .core import (
    ConsistentHashRing,
    KVCacheLocalityRouter,
    RouterMetrics,
    RoutingDecision,
    RoutingRequest,
    WorkerState,
    hash_prefix_blocks,
)

__version__ = "0.1.0"
__all__ = [
    "ConsistentHashRing",
    "KVCacheLocalityRouter",
    "RouterMetrics",
    "RoutingDecision",
    "RoutingRequest",
    "WorkerState",
    "hash_prefix_blocks",
]

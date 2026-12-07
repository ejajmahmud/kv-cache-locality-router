"""CLI for KV Cache Locality Router."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import KVCacheLocalityRouter, RoutingRequest


def run_demo(workers: int = 3, max_inflight: int = 2, block_size: int = 4) -> dict:
    router = KVCacheLocalityRouter(block_size=block_size, load_factor_bound=1.25)
    for idx in range(workers):
        router.register_worker(f"worker-{idx}", max_inflight=max_inflight, capacity_blocks=64)

    sys_prompt = ["sys", "role", "rules", "tools", "schema", "v1", "json", "mode"]
    decisions = []
    # Turn 1 + Turn 2 hit same affinity worker
    d1 = router.route(RoutingRequest("req-1", sys_prompt + ["u1", "a", "b", "c"]))
    decisions.append(asdict(d1))
    router.release(d1.selected_worker, "req-1", latency_ms=35.0)

    d2 = router.route(RoutingRequest("req-2", sys_prompt + ["u1", "a", "b", "c", "u2", "d", "e", "f"]))
    decisions.append(asdict(d2))

    # Saturate remaining slots to demonstrate spillover and overload shedding
    extra_ids = []
    for k in range(workers * max_inflight + 1):
        dk = router.route(RoutingRequest(f"burst-{k}", sys_prompt + [f"q{k}", "x", "y", "z"]))
        decisions.append(asdict(dk))
        if not dk.shed:
            extra_ids.append((dk.selected_worker, f"burst-{k}"))
    for wid, rid in extra_ids:
        router.release(wid, rid, latency_ms=48.0)
    router.release(d2.selected_worker, "req-2", latency_ms=40.0)

    return {"decisions": decisions, "metrics": asdict(router.metrics())}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="KV Cache Locality Router simulation CLI")
    parser.add_argument("--workers", type=int, default=3, help="Number of inference workers")
    parser.add_argument("--max-inflight", type=int, default=2, help="Per-worker max inflight cap")
    parser.add_argument("--block-size", type=int, default=4, help="Tokens per KV prefix block")
    args = parser.parse_args(argv)
    payload = run_demo(workers=args.workers, max_inflight=args.max_inflight, block_size=args.block_size)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

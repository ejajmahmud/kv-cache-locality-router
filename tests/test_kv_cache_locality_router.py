import contextlib
import io
import json
import unittest
from kv_cache_locality_router import (
    ConsistentHashRing,
    KVCacheLocalityRouter,
    RoutingRequest,
    hash_prefix_blocks,
)
from kv_cache_locality_router.cli import main


class TestKVCacheLocalityRouter(unittest.TestCase):
    def test_prefix_block_hashing_is_chained_and_deterministic(self):
        t1 = ["a", "b", "c", "d", "e", "f", "g", "h"]
        t2 = ["a", "b", "c", "d", "x", "f", "g", "h"]
        h1 = hash_prefix_blocks(t1, block_size=4)
        h2 = hash_prefix_blocks(t2, block_size=4)
        self.assertEqual(len(h1), 2)
        self.assertEqual(h1[0], h2[0])
        self.assertNotEqual(h1[1], h2[1])

    def test_multi_turn_routes_to_warm_worker(self):
        router = KVCacheLocalityRouter(block_size=4)
        router.register_worker("w0", max_inflight=4)
        router.register_worker("w1", max_inflight=4)
        router.register_worker("w2", max_inflight=4)

        prefix = ["sys", "inst", "1", "2", "user", "hi", "there", "friend"]
        d1 = router.route(RoutingRequest("r1", prefix))
        self.assertFalse(d1.shed)
        router.release(d1.selected_worker, "r1", latency_ms=30.0)

        d2 = router.route(RoutingRequest("r2", prefix + ["turn2", "x", "y", "z"]))
        self.assertEqual(d2.selected_worker, d1.selected_worker)
        self.assertEqual(d2.matched_blocks, 2)
        self.assertEqual(d2.routing_reason, "warm_prefix_hit")
        self.assertGreater(d2.prefix_hit_ratio, 0.5)

    def test_bounded_load_spillover_protects_hot_worker(self):
        router = KVCacheLocalityRouter(block_size=4, load_factor_bound=1.25)
        router.register_worker("w0", max_inflight=4)
        router.register_worker("w1", max_inflight=4)
        prefix = ["p0", "p1", "p2", "p3"]
        router.warm_prefix("w0", prefix)

        d1 = router.route(RoutingRequest("r1", prefix))
        d2 = router.route(RoutingRequest("r2", prefix))
        d3 = router.route(RoutingRequest("r3", prefix))
        self.assertEqual(d1.selected_worker, "w0")
        self.assertIn("w1", {d2.selected_worker, d3.selected_worker})

    def test_graceful_overload_shedding_and_priority_bypass(self):
        router = KVCacheLocalityRouter(block_size=4, min_priority_to_bypass_shed=10)
        router.register_worker("w0", max_inflight=1)
        router.register_worker("w1", max_inflight=1)

        r1 = router.route(RoutingRequest("r1", ["a", "b", "c", "d"]))
        r2 = router.route(RoutingRequest("r2", ["e", "f", "g", "h"]))
        self.assertFalse(r1.shed)
        self.assertFalse(r2.shed)

        shed_dec = router.route(RoutingRequest("r3", ["i", "j", "k", "l"], priority=1, allow_shed=True))
        self.assertTrue(shed_dec.shed)
        self.assertIsNone(shed_dec.selected_worker)
        self.assertEqual(shed_dec.routing_reason, "shed_overloaded")

        crit_dec = router.route(RoutingRequest("r4", ["i", "j", "k", "l"], priority=10))
        self.assertFalse(crit_dec.shed)
        self.assertEqual(crit_dec.routing_reason, "priority_overload_bypass")

    def test_unhealthy_worker_excluded_and_ring_consistent(self):
        ring = ConsistentHashRing(vnodes_per_weight=16)
        ring.add_worker("a")
        ring.add_worker("b")
        pref = ring.preference_list("key-123")
        self.assertEqual(len(pref), 2)

        router = KVCacheLocalityRouter(block_size=4)
        router.register_worker("w0", max_inflight=2)
        router.register_worker("w1", max_inflight=2)
        router.warm_prefix("w0", ["s", "y", "s", "1"])
        router.set_worker_health("w0", False)
        dec = router.route(RoutingRequest("r1", ["s", "y", "s", "1"]))
        self.assertEqual(dec.selected_worker, "w1")

    def test_cli_outputs_valid_json_metrics(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--workers", "3", "--max-inflight", "2", "--block-size", "4"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("decisions", data)
        self.assertGreaterEqual(data["metrics"]["shed_requests"], 1)
        self.assertGreaterEqual(data["metrics"]["warm_hits"], 1)

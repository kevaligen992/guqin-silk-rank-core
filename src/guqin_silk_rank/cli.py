"""Command-line interface for guqin silk-string ranking demo, benchmarks, fault replay, and server."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from typing import Sequence

from guqin_silk_rank.acoustic_diff.service import AcousticReconciler
from guqin_silk_rank.luthier_store.contracts import IdempotencyConflictError, OptimisticLockError
from guqin_silk_rank.overtone_fold.service import merge_feature_moments, reduce_shifted_series
from guqin_silk_rank.paulownia_in.service import PaulowniaIngestService
from guqin_silk_rank.tension_norm.service import TensionFeatureScaler
from guqin_silk_rank.timbre_rank.contracts import CraftVersionConflictError, RankerWeights
from guqin_silk_rank.timbre_rank.service import TimbreRankerService
from guqin_silk_rank.warp_shield.service import SoundboardWarpShield

from .http_api import create_http_server, serialize_run_report
from .pipeline import DEFAULT_CRAFT_VERSION, GuqinSilkPipeline, build_synthetic_workshop_candidates


def run_demo_command() -> dict[str, object]:
    """Run an end-to-end demonstration including five-state batch-invariance audit."""
    candidates = build_synthetic_workshop_candidates(12, DEFAULT_CRAFT_VERSION, seed=1420, include_edge_cases=True)
    with GuqinSilkPipeline(db_path=":memory:") as pipe:
        report = pipe.run_batch("demo_batch_001", candidates, DEFAULT_CRAFT_VERSION, micro_batch_size=4)
        parity = pipe.run_five_state_audit(candidates, DEFAULT_CRAFT_VERSION, micro_batch_size=4)
        return {
            "mode": "demo",
            "batch_summary": serialize_run_report(report),
            "five_state_parity": {
                "all_passed": parity.all_passed,
                "reference_digest": parity.reference_digest,
                "max_weight_residual": str(parity.max_weight_residual_overall),
                "max_score_residual": str(parity.max_score_residual_overall),
                "modes": [
                    {
                        "mode": m.mode_name,
                        "digest_match": m.fold_digest == parity.reference_digest,
                        "exact_rank_match": m.exact_rank_match,
                        "max_weight_residual": str(m.max_weight_residual),
                        "max_score_residual": str(m.max_score_residual),
                    }
                    for m in parity.modes
                ],
            },
        }


def run_bench_command(instruments: int, batch_size: int) -> dict[str, object]:
    """Run O(N) scaling benchmark reporting throughput, P95 latency, and tracemalloc peak KB."""
    ingest, scaler, shield = PaulowniaIngestService(), TensionFeatureScaler(), SoundboardWarpShield()
    half = max(20, instruments // 2)
    scales = (half, max(half + 10, instruments))

    def _build(n_inst: int):
        ing = ingest.ingest(build_synthetic_workshop_candidates(n_inst, DEFAULT_CRAFT_VERSION, 1420), expected_craft_version=DEFAULT_CRAFT_VERSION)
        prof = scaler.fit(ing.active_records, DEFAULT_CRAFT_VERSION)
        return shield.adjudicate(scaler.transform(ing.active_records, prof)).items

    bench = AcousticReconciler().run_scaling_benchmark(_build, scales, DEFAULT_CRAFT_VERSION, batch_size)
    primary = bench.points[-1]
    return {
        "mode": "bench",
        "instruments": primary.instruments,
        "candidates": primary.candidates,
        "batch_size": primary.batch_size,
        "elapsed_ms": primary.elapsed_ms,
        "throughput_cps": primary.throughput_cps,
        "p95_ms": primary.p95_ms,
        "peak_kb": primary.peak_kb,
        "linear_scaling_ratio": bench.linear_scaling_ratio,
        "within_linear_envelope": bench.within_linear_envelope,
        "probes": [
            {"instruments": p.instruments, "candidates": p.candidates, "elapsed_ms": p.elapsed_ms, "throughput_cps": p.throughput_cps, "p95_ms": p.p95_ms, "peak_kb": p.peak_kb}
            for p in bench.points
        ],
    }


def run_fault_replay_command() -> dict[str, object]:
    """Replay workshop failure drills: large-offset folding, version switch, idempotency, lock."""
    base = Decimal("1000000000")
    series = [(base + Decimal(str(i)) * Decimal("0.001"), Decimal("1")) for i in range(1, 21)]
    full_m = reduce_shifted_series("offset_tension", series)
    merged_m = merge_feature_moments(reduce_shifted_series("offset_tension", series[:7]), reduce_shifted_series("offset_tension", series[7:]))
    offset_err = abs(full_m.variance() - merged_m.variance())

    cands = build_synthetic_workshop_candidates(4, "tang_v2026_04", seed=7)
    ing = PaulowniaIngestService().ingest(cands, expected_craft_version="tang_v2026_04")
    scaler = TensionFeatureScaler()
    sh = SoundboardWarpShield().adjudicate(scaler.transform(ing.active_records, scaler.fit(ing.active_records, "tang_v2026_04")))

    ranker = TimbreRankerService("tang_v2026_04")
    ranker.accumulate_micro_batch(sh.items[:4], RankerWeights.initial("tang_v2026_04"))
    conflict_blocked = False
    try:
        ranker.accumulate_micro_batch(sh.items[:2], RankerWeights.initial("song_v2026_05"))
    except CraftVersionConflictError:
        conflict_blocked = True
    discarded = ranker.switch_craft_version("song_v2026_05")
    zeroed = ranker.accumulator_snapshot().accumulated_weight == Decimal("0")

    with GuqinSilkPipeline(db_path=":memory:") as pipe:
        r1 = pipe.run_batch("fault_batch_a", cands, "tang_v2026_04", micro_batch_size=4)
        r1_retry = pipe.run_batch("fault_batch_a", cands, "tang_v2026_04", micro_batch_size=4)
        idemp_blocked = lock_blocked = False
        try:
            pipe.run_batch("fault_batch_a", cands[:4], "tang_v2026_04", micro_batch_size=2, payload_digest="tampered")
        except IdempotencyConflictError:
            idemp_blocked = True
        try:
            pipe.store.save_checkpoint(RankerWeights.initial("tang_v2026_04"), expected_revision=0, fold_digest="stale")
        except OptimisticLockError:
            lock_blocked = True
        retract = pipe.retract_bench(r1.ranked[0].bench_id, "tang_v2026_04", "moisture_sensor_drift_retract", rollback_to_revision=0)

    passed = all([offset_err <= Decimal("1e-24"), conflict_blocked, discarded == 1 and zeroed, r1_retry.replayed, idemp_blocked, lock_blocked, retract.rolled_back_to_revision == 0])
    return {
        "mode": "fault-replay",
        "all_drills_passed": passed,
        "drills": {
            "large_offset_variance_residual": str(offset_err),
            "craft_version_conflict_blocked": conflict_blocked,
            "craft_switch_discarded_micro_batches": discarded,
            "craft_switch_buffer_zeroed": zeroed,
            "idempotent_replay_detected": r1_retry.replayed,
            "idempotency_digest_conflict_blocked": idemp_blocked,
            "optimistic_lock_conflict_blocked": lock_blocked,
            "late_bench_rollback_revision": retract.rolled_back_to_revision,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for guqin_silk_rank."""
    parser = argparse.ArgumentParser(prog="python3 -m guqin_silk_rank", description="Guqin silk-string tension ranker CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end silk-string ranking and five-state parity demo")
    bp = sub.add_parser("bench", help="Run O(N) throughput, P95, and tracemalloc benchmark")
    bp.add_argument("--instruments", type=int, default=400, help="Target instrument count")
    bp.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")
    sub.add_parser("fault-replay", help="Replay numerical, version-switch, and ledger fault drills")
    sp = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API")
    sp.add_argument("--host", default="127.0.0.1", help="Bind host")
    sp.add_argument("--port", type=int, default=8080, help="Bind port")
    sp.add_argument("--db", default=":memory:", help="SQLite WAL ledger file path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.command == "demo":
        print(json.dumps(run_demo_command(), indent=2, ensure_ascii=False))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench_command(args.instruments, args.batch_size), indent=2, ensure_ascii=False))
        return 0
    if args.command == "fault-replay":
        res = run_fault_replay_command()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["all_drills_passed"] else 1
    if args.command == "serve":
        srv = create_http_server(args.host, args.port, args.db)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            srv.pipeline.close()
        return 0
    return 1

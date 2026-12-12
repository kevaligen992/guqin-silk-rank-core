"""Ranking residual reconciler, five-state batch-invariance verifier, and scaling bench."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Callable, Sequence

from guqin_silk_rank.overtone_fold.service import OvertoneFolderService
from guqin_silk_rank.timbre_rank.contracts import RankedSilkCandidate, RankerHyperParams, RankerWeights
from guqin_silk_rank.timbre_rank.service import TimbreRankerService
from guqin_silk_rank.warp_shield.contracts import ShieldedCandidate

from .contracts import (
    FiveStateParityReport,
    ModeOutcome,
    RankingDiffReport,
    ScalingBenchmarkReport,
    ScalingProbePoint,
)


def compute_percentile_ms(samples_ms: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile latency in milliseconds."""
    if not samples_ms:
        return 0.0
    ordered = sorted(samples_ms)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


class AcousticReconciler:
    """Verify ranking invariance, score residuals, five-state equivalence, and O(N) speed."""

    def reconcile_rankings(
        self,
        reference: Sequence[RankedSilkCandidate],
        candidate: Sequence[RankedSilkCandidate],
        score_tolerance: Decimal = Decimal("1e-12"),
    ) -> RankingDiffReport:
        """Compare pre/post or cross-topology rankings for rank identity and residual drift."""
        ref_map = {(r.instrument_id, r.string_slot, r.candidate_gauge_id, r.bench_id, r.lacquer_epoch_ms): r for r in reference}
        cand_map = {(r.instrument_id, r.string_slot, r.candidate_gauge_id, r.bench_id, r.lacquer_epoch_ms): r for r in candidate}
        if set(ref_map) != set(cand_map):
            msg = f"key_set_mismatch:missing={len(set(ref_map) - set(cand_map))},extra={len(set(cand_map) - set(ref_map))}"
            return RankingDiffReport(False, 0, len(ref_map), 0.0, 0.0, Decimal("Infinity"), (msg,), score_tolerance)

        max_res = max((abs(ref_map[k].score - cand_map[k].score) for k in ref_map), default=Decimal("0"))
        ref_groups: dict[tuple[str, int], list[RankedSilkCandidate]] = {}
        cand_groups: dict[tuple[str, int], list[RankedSilkCandidate]] = {}
        for item in reference:
            ref_groups.setdefault((item.instrument_id, item.string_slot), []).append(item)
        for item in candidate:
            cand_groups.setdefault((item.instrument_id, item.string_slot), []).append(item)

        top1 = concordant = pairs = 0
        mismatches: list[str] = []
        bench_swaps: list[str] = []
        for gkey in sorted(ref_groups):
            rl = sorted(ref_groups[gkey], key=lambda x: x.rank)
            cl = sorted(cand_groups[gkey], key=lambda x: x.rank)
            r_ids = [(x.candidate_gauge_id, x.bench_id, x.lacquer_epoch_ms) for x in rl]
            c_ids = [(x.candidate_gauge_id, x.bench_id, x.lacquer_epoch_ms) for x in cl]
            r_gauges = [g for g, _, _ in r_ids]
            c_gauges = [g for g, _, _ in c_ids]
            top1 += int(bool(r_ids and c_ids and r_ids[0] == c_ids[0]))
            if r_ids != c_ids:
                if r_gauges == c_gauges:
                    bench_swaps.append(f"{gkey[0]}#slot{gkey[1]}")
                    mismatches.append(f"{gkey[0]}#slot{gkey[1]}:same_gauge_bench_swap:{r_ids}!={c_ids}")
                else:
                    mismatches.append(f"{gkey[0]}#slot{gkey[1]}:{r_gauges}!={c_gauges}")
            cpos = {(x.candidate_gauge_id, x.bench_id, x.lacquer_epoch_ms): i for i, x in enumerate(cl)}
            for i in range(len(rl)):
                for j in range(i + 1, len(rl)):
                    pairs += 1
                    ki = (rl[i].candidate_gauge_id, rl[i].bench_id, rl[i].lacquer_epoch_ms)
                    kj = (rl[j].candidate_gauge_id, rl[j].bench_id, rl[j].lacquer_epoch_ms)
                    concordant += int(cpos[ki] < cpos[kj])

        gcnt = len(ref_groups)
        return RankingDiffReport(
            len(mismatches) == 0,
            gcnt,
            len(ref_map),
            round(top1 / gcnt, 6) if gcnt else 1.0,
            round(concordant / pairs, 6) if pairs else 1.0,
            max_res,
            tuple(mismatches),
            score_tolerance,
            same_gauge_bench_swaps=tuple(bench_swaps),
        )

    def _run_topology(
        self,
        items: Sequence[ShieldedCandidate],
        init_w: RankerWeights,
        chunks: Sequence[Sequence[ShieldedCandidate]],
        by_bench: bool,
        fold_bs: int,
        hp: RankerHyperParams,
    ) -> tuple[str, RankerWeights, tuple[RankedSilkCandidate, ...]]:
        folder = OvertoneFolderService()
        folded = (
            folder.fold_by_bench(items, init_w.craft_version)
            if by_bench
            else folder.fold_micro_batches(items, max(1, fold_bs), init_w.craft_version)
        )
        ranker = TimbreRankerService(init_w.craft_version, hyperparams=hp)
        for chunk in chunks:
            ranker.accumulate_micro_batch(chunk, init_w)
        step = ranker.apply_accumulated_step(init_w, folded_state=folded)
        return folded.digest_sha256, step.weights_after, ranker.score_and_rank(items, step.weights_after)

    def verify_five_state_parity(
        self,
        items: Sequence[ShieldedCandidate],
        initial_weights: RankerWeights,
        micro_batch_size: int = 3,
        shuffle_seed: int = 1420,
        tolerance: Decimal = Decimal("1e-15"),
        hyperparams: RankerHyperParams | None = None,
    ) -> FiveStateParityReport:
        """Prove identical fold digest, weights, and rankings across 5 execution modes."""
        hp = hyperparams or RankerHyperParams()
        ordered = sorted(items, key=lambda x: x.vector.canonical_key)
        shuffled = list(ordered)
        random.Random(shuffle_seed).shuffle(shuffled)
        by_bench: dict[str, list[ShieldedCandidate]] = {}
        for item in shuffled:
            by_bench.setdefault(item.vector.bench_id, []).append(item)
        bench_chunks = [tuple(by_bench[bid]) for bid in sorted(by_bench)]

        mb = max(1, micro_batch_size)
        specs = (
            ("full_batch", ordered, [ordered], False, max(1, len(ordered))),
            ("single_item", ordered, [[it] for it in ordered], False, 1),
            ("micro_batch", ordered, [ordered[i : i + mb] for i in range(0, len(ordered), mb)], False, mb),
            ("shuffled_order", shuffled, [shuffled[i : i + mb] for i in range(0, len(shuffled), mb)], False, mb),
            ("bench_sharded", shuffled, bench_chunks, True, mb),
        )
        ref_d, ref_w, ref_r = self._run_topology(ordered, initial_weights, [ordered], False, max(1, len(ordered)), hp)
        outcomes: list[ModeOutcome] = []
        max_w = max_s = Decimal("0")
        all_ok = True
        for name, m_items, chunks, use_bench, fbs in specs:
            dig, wts, rnk = self._run_topology(m_items, initial_weights, chunks, use_bench, fbs, hp)
            w_res = max([abs(wts.bias - ref_w.bias)] + [abs(a - b) for a, b in zip(wts.weights, ref_w.weights)])
            diff = self.reconcile_rankings(ref_r, rnk, score_tolerance=tolerance)
            max_w = max(max_w, w_res)
            max_s = max(max_s, diff.max_abs_score_residual)
            if not (dig == ref_d and w_res <= tolerance and diff.passed):
                all_ok = False
            outcomes.append(ModeOutcome(name, dig, wts.revision, w_res, diff.max_abs_score_residual, diff.exact_rank_match, diff.top1_agreement_rate))
        return FiveStateParityReport(all_ok, ref_d, tuple(outcomes), max_w, max_s)

    def run_scaling_benchmark(
        self,
        workload_builder: Callable[[int], Sequence[ShieldedCandidate]],
        instrument_counts: Sequence[int],
        craft_version: str,
        batch_size: int = 16,
    ) -> ScalingBenchmarkReport:
        """Measure O(N) throughput, per-batch P95 latency, and tracemalloc peak memory."""
        points: list[ScalingProbePoint] = []
        folder = OvertoneFolderService()
        init_w = RankerWeights.initial(craft_version)
        for n_inst in instrument_counts:
            shielded = list(workload_builder(n_inst))
            chunks = [shielded[i : i + batch_size] for i in range(0, len(shielded), batch_size)]
            tracemalloc.start()
            t0 = time.perf_counter()
            lats: list[float] = []
            ranker = TimbreRankerService(craft_version)
            for idx, chunk in enumerate(chunks):
                c0 = time.perf_counter()
                folder.fold_shard(f"chunk_{idx}", chunk, craft_version)
                ranker.accumulate_micro_batch(chunk, init_w)
                lats.append((time.perf_counter() - c0) * 1000.0)
            step = ranker.apply_accumulated_step(init_w)
            ranker.score_and_rank(shielded, step.weights_after)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            cps = (len(shielded) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            points.append(ScalingProbePoint(n_inst, len(shielded), batch_size, round(elapsed_ms, 3), round(cps, 2), compute_percentile_ms(lats, 95.0), round(peak_bytes / 1024.0, 2)))

        ratio = 1.0
        within = True
        if len(points) >= 2 and points[0].elapsed_ms > 0 and points[0].candidates > 0:
            ratio = round((points[-1].elapsed_ms / points[0].elapsed_ms) / max(points[-1].candidates / points[0].candidates, 1e-9), 3)
            within = ratio <= 2.2
        return ScalingBenchmarkReport(tuple(points), ratio, within)

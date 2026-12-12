"""End-to-end orchestration pipeline connecting all seven guqin silk-string subsystems."""

from __future__ import annotations

import hashlib
import json
import random
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from guqin_silk_rank.acoustic_diff.contracts import FiveStateParityReport, RankingDiffReport, ReconciliationAdjudication
from guqin_silk_rank.acoustic_diff.service import AcousticReconciler
from guqin_silk_rank.luthier_store.contracts import CraftRuleRecord, LedgerSnapshot, RetractionResult
from guqin_silk_rank.luthier_store.service import LuthierLedgerStore
from guqin_silk_rank.overtone_fold.service import OvertoneFolderService
from guqin_silk_rank.paulownia_in.contracts import LacquerWindowSpec, SoundboardCandidate
from guqin_silk_rank.paulownia_in.service import PaulowniaIngestService, load_gauge_catalog, parse_candidate_record
from guqin_silk_rank.tension_norm.service import TensionFeatureScaler
from guqin_silk_rank.timbre_rank.contracts import RankedSilkCandidate, RankerHyperParams, RankerWeights
from guqin_silk_rank.timbre_rank.service import TimbreRankerService
from guqin_silk_rank.warp_shield.contracts import CavityPhysicalBounds
from guqin_silk_rank.warp_shield.service import SoundboardWarpShield, load_cavity_bounds

DEFAULT_CRAFT_VERSION = "tang_v2026_04"


def default_config_dir() -> Path:
    """Resolve repository config directory relative to the package installation."""
    return Path(__file__).resolve().parents[2] / "config"


def compute_payload_digest(raw_records: Sequence[dict[str, Any]], craft_version: str) -> str:
    """Compute order-insensitive SHA-256 digest for idempotent batch deduplication."""
    canonical = sorted(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for r in raw_records)
    body = json.dumps({"craft_version": craft_version, "records": canonical}, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def compute_ranked_list_digest(ranked: Sequence[RankedSilkCandidate]) -> str:
    """Compute a stable digest of the ranked identity order (gauge, bench, epoch, rank)."""
    canonical = [
        [r.instrument_id, r.string_slot, r.candidate_gauge_id, r.bench_id, r.lacquer_epoch_ms, r.rank]
        for r in ranked
    ]
    body = json.dumps(canonical, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def build_synthetic_workshop_candidates(
    num_instruments: int,
    craft_version: str = DEFAULT_CRAFT_VERSION,
    seed: int = 1420,
    include_edge_cases: bool = False,
) -> list[SoundboardCandidate]:
    """Generate deterministic guqin soundboard and silk-string candidate telemetry."""
    rng = random.Random(seed)
    benches = ("suzhou_east", "yangzhou_north", "hangzhou_west", "nanjing_south")
    gauges = (
        ("tai_gu_1", 1, 108, 142.0, 36.4),
        ("zhong_he_1", 1, 120, 148.5, 39.2),
        ("qing_shang_2", 2, 96, 155.0, 34.1),
        ("jin_hui_3", 3, 84, 164.0, 32.0),
    )
    base_ms = 1_760_000_000_000
    records: list[SoundboardCandidate] = []
    for idx in range(num_instruments):
        inst_id, bench_id = f"qin_{idx:04d}", benches[idx % len(benches)]
        heritage = include_edge_cases and (idx % 11 == 0)
        thickness = round(11.5 + rng.uniform(-2.0, 3.8), 3)
        camber = round(8.2 + rng.uniform(-2.2, 2.5), 3)
        cavity_cc = round(2650.0 + rng.uniform(-350.0, 480.0), 2)
        humidity = round(50.0 + rng.uniform(-12.0, 14.0), 2)
        for g_idx, (gid, slot, strands, twist, nom_t) in enumerate(gauges):
            tension = round(nom_t + rng.uniform(-2.5, 2.5), 3)
            q_val = round(235.0 + rng.uniform(0.0, 55.0), 2) if heritage else round(82.0 + rng.uniform(-18.0, 34.0), 2)
            sustain = round(11.8 + rng.uniform(0.0, 2.2), 2) if heritage else round(5.4 + rng.uniform(-1.1, 2.1), 2)
            rel = round(0.45 + 0.002 * q_val + 0.03 * sustain - 0.004 * abs(tension - nom_t) - 0.002 * abs(humidity - 52.0), 4)
            records.append(
                SoundboardCandidate(
                    inst_id, bench_id, craft_version, slot, gid, base_ms + (idx * 10 + g_idx) * 1000,
                    thickness, camber, cavity_cc, float(strands), twist, tension, humidity, q_val, sustain,
                    round(rng.uniform(0.4, 3.8), 3),
                    "century_cedar" if heritage else "standard_paulownia",
                    115 if heritage else 14, False, False, rel,
                )
            )
    if include_edge_cases and num_instruments >= 2:
        records.append(
            SoundboardCandidate(
                "", "suzhou_east", craft_version, 0, "", base_ms + 500,
                -999.0, -999.0, None, None, None, -999.0, -999.0, -999.0, -999.0, is_padding=True,
            )
        )
        records.append(
            SoundboardCandidate(
                "qin_crack_01", "yangzhou_north", craft_version, 1, "tai_gu_1", base_ms + 600,
                12.0, 8.0, 2600.0, 108.0, 142.0, 36.0, 52.0, 95.0, 5.5,
                pickup_accel_g=88.5, panel_crack_flag=True, target_relevance=0.1,
            )
        )
    return records


@dataclass(frozen=True)
class PipelineRunReport:
    """Complete structured output from a guqin silk-string ranking batch execution."""

    batch_id: str
    craft_version: str
    replayed: bool
    fold_digest: str
    active_count: int
    masked_count: int
    quarantined_count: int
    heritage_preserved_count: int
    weights_before_revision: int
    weights_after_revision: int
    ranked: tuple[RankedSilkCandidate, ...]
    reconciliation: RankingDiffReport
    weights: RankerWeights
    craft_registered: bool = True
    craft_active: bool = True
    official_weight_committed: bool = True
    baseline_rank_digest: str = ""
    baseline_revision: int = 0
    baseline_changed: bool = False
    prior_reconciliation_usable: bool = True


class GuqinSilkPipeline:
    """Coordinates ingestion, scaling, shielding, folding, ranking, ledger, and reconciliation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_dir: str | Path | None = None,
        hyperparams: RankerHyperParams | None = None,
    ) -> None:
        cfg_root = Path(config_dir) if config_dir is not None else default_config_dir()
        gauges_file, bounds_file = cfg_root / "string_gauges.json", cfg_root / "cavity_bounds.json"
        self._gauge_catalog = load_gauge_catalog(gauges_file) if gauges_file.is_file() else {}
        self._bounds = load_cavity_bounds(bounds_file) if bounds_file.is_file() else CavityPhysicalBounds.default()
        self._ingest = PaulowniaIngestService(self._gauge_catalog)
        self._scaler = TensionFeatureScaler()
        self._shield = SoundboardWarpShield(self._bounds)
        self._folder = OvertoneFolderService()
        self._reconciler = AcousticReconciler()
        self._hyperparams = hyperparams or RankerHyperParams()
        self._store = LuthierLedgerStore(db_path)
        self._lock = threading.RLock()
        self._store.register_craft_rule(DEFAULT_CRAFT_VERSION, "Tang-style paulownia silk baseline", self._bounds.bounds_version, True)

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "GuqinSilkPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def store(self) -> LuthierLedgerStore:
        return self._store

    def register_rule(self, craft_version: str, description: str, bounds_version: str | None = None, active: bool = True) -> CraftRuleRecord:
        with self._lock:
            return self._store.register_craft_rule(craft_version, description, bounds_version or self._bounds.bounds_version, active)

    def retract_bench(self, bench_id: str, craft_version: str, reason: str, rollback_to_revision: int | None = None) -> RetractionResult:
        with self._lock:
            return self._store.retract_bench_shard(bench_id, craft_version, reason, rollback_to_revision)

    def adjudicate_reconciliation(self, batch_id: str) -> ReconciliationAdjudication:
        """Adjudicate whether a recorded reconciliation still authorizes a craft version change."""
        with self._lock:
            rec = self._store.get_reconciliation_record(batch_id)
            if rec is None:
                raise KeyError(f"No reconciliation recorded for batch '{batch_id}'")
            baseline = self._store.get_craft_baseline(rec.craft_version)
            cur_digest = baseline.baseline_digest if baseline is not None else ""
            cur_rev = baseline.baseline_revision if baseline is not None else 0
            if not rec.passed:
                usable, reason = False, "reconciliation_failed"
            elif cur_digest != rec.baseline_digest:
                usable, reason = False, "baseline_ranking_changed"
            else:
                usable, reason = True, "baseline_current"
            return ReconciliationAdjudication(
                rec.batch_id, rec.craft_version, usable, rec.passed,
                rec.baseline_digest, rec.baseline_revision, cur_digest, cur_rev, reason,
            )

    def store_snapshot(self, limit: int = 25) -> LedgerSnapshot:
        return self._store.snapshot(limit=limit)

    def run_batch(
        self,
        batch_id: str,
        candidates: Sequence[SoundboardCandidate],
        craft_version: str = DEFAULT_CRAFT_VERSION,
        micro_batch_size: int = 4,
        window: LacquerWindowSpec | None = None,
        payload_digest: str | None = None,
        expected_revision: int | None = None,
    ) -> PipelineRunReport:
        """Execute full seven-stage ranking workflow with idempotent ledger commit."""
        ingested = self._ingest.ingest(candidates, window=window, expected_craft_version=craft_version)
        profile = self._scaler.fit(ingested.active_records, craft_version=craft_version)
        shielded = self._shield.adjudicate(self._scaler.transform(ingested.active_records, profile))
        folded = self._folder.fold_micro_batches(shielded.items, max(1, micro_batch_size), craft_version)

        ckpt = self._store.get_latest_checkpoint(craft_version)
        curr_w = ckpt.weights if ckpt is not None else RankerWeights.initial(craft_version)
        exp_rev = curr_w.revision if expected_revision is None else expected_revision
        digest = payload_digest or hashlib.sha256(f"{batch_id}|{craft_version}|{folded.digest_sha256}|{len(candidates)}".encode()).hexdigest()
        benches = sorted(ingested.stats.bench_counts)
        primary_bench = benches[0] if len(benches) == 1 else (",".join(benches) if benches else "none")

        mb_sz = max(1, micro_batch_size)
        ranker = TimbreRankerService(craft_version, hyperparams=self._hyperparams)
        for i in range(0, len(shielded.items), mb_sz):
            ranker.accumulate_micro_batch(shielded.items[i : i + mb_sz], curr_w)
        step = ranker.apply_accumulated_step(curr_w, folded_state=folded)

        ref_ranker = TimbreRankerService(craft_version, hyperparams=self._hyperparams)
        ref_ranker.accumulate_micro_batch(shielded.items, curr_w)
        ref_step = ref_ranker.apply_accumulated_step(curr_w, folded_state=folded)
        ranked_mb = ranker.score_and_rank(shielded.items, step.weights_after)
        diff = self._reconciler.reconcile_rankings(ref_ranker.score_and_rank(shielded.items, ref_step.weights_after), ranked_mb)
        rank_digest = compute_ranked_list_digest(ranked_mb)

        with self._lock:
            rule = self._store.get_craft_rule(craft_version)
            craft_registered = rule is not None
            craft_active = bool(rule.active) if rule is not None else False
            official = craft_registered and craft_active
            prev_baseline = self._store.get_craft_baseline(craft_version)

            will_step = official and step.weights_after.revision > curr_w.revision
            receipt_revision = step.weights_after.revision if will_step else curr_w.revision
            commit = self._store.commit_batch_receipt(
                batch_id, craft_version, primary_bench, digest, ingested.stats.total_received,
                folded.total_weight, folded.digest_sha256, receipt_revision,
            )
            final_w = curr_w
            weight_committed = False
            baseline_changed = False
            if commit.replayed:
                reloaded = self._store.get_latest_checkpoint(craft_version)
                final_w = reloaded.weights if reloaded is not None else curr_w
                cur_baseline = self._store.get_craft_baseline(craft_version)
                baseline_digest = cur_baseline.baseline_digest if cur_baseline is not None else ""
                baseline_revision = cur_baseline.baseline_revision if cur_baseline is not None else 0
                stored_rec = self._store.get_reconciliation_record(batch_id)
                usable = (
                    bool(stored_rec.passed) and stored_rec.baseline_digest == baseline_digest
                    if stored_rec is not None
                    else bool(diff.passed)
                )
                prior_usable = usable
            else:
                if will_step:
                    self._store.save_checkpoint(step.weights_after, exp_rev, folded.digest_sha256)
                    final_w = step.weights_after
                    weight_committed = True
                if official and ranked_mb:
                    baseline_changed = prev_baseline is not None and prev_baseline.baseline_digest != rank_digest
                    self._store.upsert_craft_baseline(craft_version, rank_digest, final_w.revision, batch_id)
                    baseline_digest, baseline_revision = rank_digest, final_w.revision
                else:
                    baseline_digest = prev_baseline.baseline_digest if prev_baseline is not None else ""
                    baseline_revision = prev_baseline.baseline_revision if prev_baseline is not None else 0
                prior_usable = True
                if prev_baseline is not None:
                    prior_rec = self._store.get_reconciliation_record(prev_baseline.source_batch_id)
                    if prior_rec is not None:
                        prior_usable = bool(prior_rec.passed) and prior_rec.baseline_digest == baseline_digest
                usable = bool(diff.passed)
                self._store.record_reconciliation(
                    batch_id, craft_version, baseline_digest, baseline_revision,
                    diff.passed, diff.exact_rank_match, diff.max_abs_score_residual,
                )
            diff = replace(
                diff,
                baseline_digest=baseline_digest,
                baseline_revision=baseline_revision,
                usable_for_version_change=usable,
            )

        return PipelineRunReport(
            batch_id, craft_version, commit.replayed, folded.digest_sha256,
            ingested.stats.active_count, ingested.stats.total_received - ingested.stats.active_count,
            shielded.summary.quarantined_count, shielded.summary.heritage_preserved_count,
            curr_w.revision, final_w.revision, ranked_mb, diff, final_w,
            craft_registered=craft_registered,
            craft_active=craft_active,
            official_weight_committed=weight_committed,
            baseline_rank_digest=baseline_digest,
            baseline_revision=baseline_revision,
            baseline_changed=baseline_changed,
            prior_reconciliation_usable=prior_usable,
        )

    def run_five_state_audit(
        self, candidates: Sequence[SoundboardCandidate], craft_version: str = DEFAULT_CRAFT_VERSION, micro_batch_size: int = 3
    ) -> FiveStateParityReport:
        """Prepare shielded candidates and run five-state invariance parity check."""
        ing = self._ingest.ingest(candidates, expected_craft_version=craft_version)
        prof = self._scaler.fit(ing.active_records, craft_version)
        shielded = self._shield.adjudicate(self._scaler.transform(ing.active_records, prof))
        return self._reconciler.verify_five_state_parity(
            shielded.items, RankerWeights.initial(craft_version), micro_batch_size, hyperparams=self._hyperparams
        )

    def run_raw_payload(self, payload: dict[str, Any]) -> PipelineRunReport:
        """Parse an HTTP/JSON batch request and execute the ranking pipeline."""
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("Missing required field 'batch_id'")
        craft_version = str(payload.get("craft_version", DEFAULT_CRAFT_VERSION)).strip() or DEFAULT_CRAFT_VERSION
        raw_records = payload.get("candidates")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("Field 'candidates' must be a non-empty JSON list")
        mb_size = int(payload.get("micro_batch_size", 4))
        if mb_size <= 0:
            raise ValueError("Field 'micro_batch_size' must be positive")
        win_raw = payload.get("window")
        window = None
        if win_raw is not None:
            if not isinstance(win_raw, dict):
                raise ValueError("Field 'window' must be a JSON object")
            window = LacquerWindowSpec(int(win_raw["start_ms"]), int(win_raw["end_ms"]))
        exp_rev = None if payload.get("expected_revision") is None else int(payload["expected_revision"])
        parsed = [parse_candidate_record(item) for item in raw_records]
        return self.run_batch(batch_id, parsed, craft_version, mb_size, window, compute_payload_digest(raw_records, craft_version), exp_rev)

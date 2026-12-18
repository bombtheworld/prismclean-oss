#!/usr/bin/env python3
"""Command-line interface for PrismClean OSS."""

from __future__ import annotations

import argparse
import math
import os
import sys

from prismclean.adapters.audio import AudioVocalAdapter
from prismclean.core.model import PrismCleanNet
from prismclean.core.pipeline import PrismCleanPipeline
from prismclean.core.speaker import list_speaker_backends
from prismclean.exporters import (
    F5TTSExporter,
    RVCExporter,
    SeedVCExporter,
    VALID_PROMOTED_STEREO_POLICIES,
    list_exporters,
    regenerate_f5_metadata,
)
from prismclean.report import write_html_report
from prismclean.studio import run_studio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prismclean",
        description="PrismClean: Lightweight Voice Training Data Quality Gate & Non-Destructive Auto-Cutter.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- clean ---
    p_clean = sub.add_parser("clean", help="Audit, quarantine, trim, and normalize a vocal/speech dataset.")
    p_clean.add_argument("input", help="Input audio file or folder of raw recordings")
    p_clean.add_argument("--out", "-o", required=True, help="Output directory for cleaned dataset & report")
    p_clean.add_argument("--sr", type=int, default=44100, help="Target sample rate in Hz (default: 44100)")
    p_clean.add_argument("--rms", type=float, default=-18.5, help="Target RMS loudness in dBFS (default: -18.5)")
    p_clean.add_argument("--peak-ceiling", type=float, default=-1.5, help="Soft-limiter ceiling in dBFS (default: -1.5)")
    p_clean.add_argument("--min-quality", type=float, default=48.0, help="Minimum PrismCleanNet quality score 0..100")
    p_clean.add_argument("--min-slice", type=float, default=2.5, help="Minimum slice duration in seconds (default: 2.5)")
    p_clean.add_argument("--max-slice", type=float, default=8.5, help="Maximum slice duration in seconds (default: 8.5)")
    p_clean.add_argument("--no-trim", action="store_true", help="Disable frame-level head/tail trimming")
    p_clean.add_argument("--trim-pad", type=float, default=0.06, help="Safety collar in seconds around trimmed edges (default: 0.06)")
    p_clean.add_argument("--max-clip-rate", type=float, default=0.0025, help="Hard guardrail max clip fraction (default: 0.0025)")
    p_clean.add_argument("--max-low-mid-ratio", type=float, default=0.48, help="Hard guardrail max 120-300Hz share (default: 0.48)")
    p_clean.add_argument("--max-side-mid", type=float, default=0.58, help="Hard guardrail max stereo Side/Mid ratio (default: 0.58)")
    p_clean.add_argument("--min-rms", type=float, default=-34.0, help="Hard guardrail minimum slice RMS dBFS (default: -34.0)")
    p_clean.add_argument("--max-spectral-flatness", type=float, default=0.35, help="Hard guardrail max spectral flatness 0..1 (default: 0.35)")
    p_clean.add_argument("--epochs", type=int, default=260, help="PrismCleanNet training epochs (default: 260)")
    p_clean.add_argument("--seed", type=int, default=42, help="Random seed for reproducible scoring (default: 42)")

    # Optional pluggable speaker/timbre consistency filter
    p_clean.add_argument(
        "--speaker-filter",
        action="store_true",
        help="Enable optional speaker/timbre consistency outlier filter (defaults to zero-dep 'mfcc' backend).",
    )
    p_clean.add_argument(
        "--speaker-backend",
        choices=["none", *list_speaker_backends()],
        default=None,
        help="Speaker/timbre embedding backend: none, mfcc (zero-dep proxy), resemblyzer, or speechbrain.",
    )
    p_clean.add_argument(
        "--speaker-min-sim",
        type=float,
        default=None,
        help="Minimum cosine similarity in [-1, 1] (defaults to backend-specific calibrated value).",
    )
    p_clean.add_argument(
        "--speaker-ref",
        default=None,
        help="Optional trusted reference audio file for the target speaker (recommended for mixed datasets).",
    )
    p_clean.add_argument(
        "--speaker-model-dir",
        default=None,
        help="Local pretrained model/weights path for optional neural speaker backends (no implicit downloads).",
    )
    p_clean.add_argument(
        "--speaker-min-ref-slices",
        type=int,
        default=3,
        help="Minimum acoustically clean slices required to estimate a dataset speaker centroid (default: 3).",
    )

    # --- export ---
    p_exp = sub.add_parser("export", help="Export a PrismClean run to a verified downstream training framework format.")
    p_exp.add_argument("manifest", nargs="?", default=None, help="Path to manifest.json or PrismClean run directory")
    p_exp.add_argument("--format", "-f", required=True, choices=list_exporters(), help="Target framework format")
    p_exp.add_argument("--out", "-o", default=None, help="Output directory for exported dataset")
    p_exp.add_argument("--sr", type=int, default=None, help="Target sample rate override (must match framework profile)")
    p_exp.add_argument("--min-duration", type=float, default=None, help="Minimum final clip duration in seconds")
    p_exp.add_argument("--max-duration", type=float, default=None, help="Maximum final clip duration in seconds")
    p_exp.add_argument(
        "--promoted-stereo",
        choices=list(VALID_PROMOTED_STEREO_POLICIES),
        default="refuse_unsafe",
        help="Downmix policy for quarantined stereo clips promoted to keep in Studio (default: refuse_unsafe).",
    )
    p_exp.add_argument(
        "--no-overrides",
        action="store_true",
        help="Ignore review_overrides.json and export raw manifest decisions only.",
    )
    p_exp.add_argument(
        "--clean-target",
        action="store_true",
        help="Atomically replace an existing non-empty target audio directory.",
    )
    p_exp.add_argument(
        "--transcripts",
        default=None,
        help="[f5-tts] Path to slice-level transcript mapping (.json, .tsv, or .csv).",
    )
    p_exp.add_argument(
        "--emit-template",
        action="store_true",
        help="[f5-tts] Write a non-runnable transcript template TSV instead of metadata.csv.",
    )
    p_exp.add_argument(
        "--allow-duplicate-transcripts",
        action="store_true",
        help="[f5-tts] Permit identical transcript text across multiple slices from the same source file.",
    )
    p_exp.add_argument(
        "--relocate",
        default=None,
        help="[f5-tts] Rewrite absolute audio_file paths in <dir>/metadata.csv after moving a dataset.",
    )

    # --- studio ---
    p_studio = sub.add_parser("studio", help="Launch slim zero-dependency local Web Audit UI for a PrismClean run.")
    p_studio.add_argument("run_dir", help="PrismClean run directory (containing manifest.json) or manifest.json path")
    p_studio.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    p_studio.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765)")
    p_studio.add_argument(
        "--source-root",
        action="append",
        default=None,
        help="Trusted directory allowlist for Before source audio streaming (repeatable).",
    )

    return parser


def _resolve_and_validate_speaker_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str | None:
    if args.speaker_filter and args.speaker_backend == "none":
        parser.error("Contradictory flags: --speaker-filter cannot be combined with --speaker-backend none")

    backend: str | None = args.speaker_backend
    if backend == "none":
        backend = None
    if args.speaker_filter and backend is None:
        backend = "mfcc"

    if args.speaker_min_ref_slices < 2:
        parser.error("--speaker-min-ref-slices must be >= 2")

    if backend is None:
        if args.speaker_min_sim is not None or args.speaker_ref is not None or args.speaker_model_dir is not None:
            parser.error(
                "--speaker-min-sim, --speaker-ref, and --speaker-model-dir require --speaker-filter or --speaker-backend"
            )
    else:
        if args.speaker_min_sim is not None:
            if not math.isfinite(args.speaker_min_sim) or not (-1.0 <= args.speaker_min_sim <= 1.0):
                parser.error("--speaker-min-sim must be a finite number in [-1.0, 1.0]")

    return backend


def _validate_clean_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str | None:
    for flag, val in (
        ("--rms", args.rms),
        ("--peak-ceiling", args.peak_ceiling),
        ("--min-quality", args.min_quality),
        ("--min-slice", args.min_slice),
        ("--max-slice", args.max_slice),
        ("--trim-pad", args.trim_pad),
        ("--max-clip-rate", args.max_clip_rate),
        ("--max-low-mid-ratio", args.max_low_mid_ratio),
        ("--max-side-mid", args.max_side_mid),
        ("--min-rms", args.min_rms),
        ("--max-spectral-flatness", args.max_spectral_flatness),
    ):
        if not math.isfinite(val):
            parser.error(f"{flag} must be a finite number")
    if args.sr <= 0:
        parser.error("--sr must be a positive integer")
    if args.min_slice <= 0:
        parser.error("--min-slice must be > 0")
    if args.max_slice <= 0 or args.max_slice < args.min_slice:
        parser.error("--max-slice must be > 0 and >= --min-slice")
    if args.trim_pad < 0:
        parser.error("--trim-pad must be >= 0")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    if not (0.0 <= args.min_quality <= 100.0):
        parser.error("--min-quality must be between 0 and 100")
    if not (0.0 <= args.max_clip_rate <= 1.0):
        parser.error("--max-clip-rate must be between 0 and 1")
    if not (0.0 <= args.max_low_mid_ratio <= 1.0):
        parser.error("--max-low-mid-ratio must be between 0 and 1")
    if args.max_side_mid < 0:
        parser.error("--max-side-mid must be >= 0")
    if not (0.0 <= args.max_spectral_flatness <= 1.0):
        parser.error("--max-spectral-flatness must be between 0 and 1")

    return _resolve_and_validate_speaker_args(parser, args)


def _validate_and_run_export(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    for flag, val in (("--min-duration", args.min_duration), ("--max-duration", args.max_duration)):
        if val is not None and not math.isfinite(val):
            parser.error(f"{flag} must be a finite number")
    if args.sr is not None and args.sr <= 0:
        parser.error("--sr must be a positive integer")

    f5_only = any([args.transcripts, args.emit_template, args.allow_duplicate_transcripts, args.relocate])
    if f5_only and args.format != "f5-tts":
        parser.error("--transcripts, --emit-template, --allow-duplicate-transcripts, and --relocate apply only to --format f5-tts")

    if args.relocate:
        res = regenerate_f5_metadata(args.relocate)
        print("=== PrismClean F5-TTS Metadata Relocated ===")
        print(f"Dataset Dir  : {res['dataset_dir']}")
        print(f"Metadata CSV : {res['metadata_csv']}")
        print(f"Updated Rows : {res['updated_rows']}")
        return 0

    if not args.manifest or not args.out:
        parser.error("manifest and --out/-o are required (unless using --relocate with --format f5-tts)")

    if args.format == "seed-vc":
        kwargs = {
            "use_overrides": not args.no_overrides,
            "promoted_stereo_policy": args.promoted_stereo,
            "clean_target": args.clean_target,
        }
        if args.sr is not None:
            kwargs["target_sr"] = args.sr
        if args.min_duration is not None:
            kwargs["min_duration_sec"] = args.min_duration
        if args.max_duration is not None:
            kwargs["max_duration_sec"] = args.max_duration
        exporter = SeedVCExporter(**kwargs)
        receipt = exporter.export(args.manifest, args.out)
    elif args.format == "rvc":
        if args.max_duration is not None:
            parser.error("--max-duration is not used by --format rvc")
        kwargs = {
            "use_overrides": not args.no_overrides,
            "promoted_stereo_policy": args.promoted_stereo,
            "clean_target": args.clean_target,
        }
        if args.sr is not None:
            kwargs["target_sr"] = args.sr
        if args.min_duration is not None:
            kwargs["min_duration_sec"] = args.min_duration
        exporter = RVCExporter(**kwargs)
        receipt = exporter.export(args.manifest, args.out)
    elif args.format == "f5-tts":
        kwargs = {
            "transcripts_path": args.transcripts,
            "emit_template": args.emit_template,
            "allow_duplicate_transcripts": args.allow_duplicate_transcripts,
            "use_overrides": not args.no_overrides,
            "promoted_stereo_policy": args.promoted_stereo,
            "clean_target": args.clean_target,
        }
        if args.sr is not None:
            kwargs["target_sr"] = args.sr
        if args.min_duration is not None:
            kwargs["min_duration_sec"] = args.min_duration
        if args.max_duration is not None:
            kwargs["max_duration_sec"] = args.max_duration
        exporter = F5TTSExporter(**kwargs)
        receipt = exporter.export(args.manifest, args.out)
    else:
        parser.error(f"Unsupported format: {args.format}")

    print(f"=== PrismClean Export Complete ({receipt['framework']}) ===")
    if receipt.get("mode") == "template_only":
        print(f"Template TSV : {receipt['template_path']} (NON-RUNNABLE; fill 'text' column first)")
        print(f"Slices       : {receipt['slice_count']}")
    else:
        c = receipt["counts"]
        print(
            f"Exported     : {c['exported']} / {c['total_manifest_records']} "
            f"(quarantined={c['excluded_quarantined']}, skipped_duration={c['skipped_duration']})"
        )
        print(f"Sample Rate  : {receipt['target_sr']} Hz")
        print(f"Duration     : {receipt['total_exported_duration_sec']:.2f}s")
        print(f"Receipt      : {os.path.join(os.path.abspath(args.out), 'export_receipt.json')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "clean":
        speaker_backend = _validate_clean_args(parser, args)
        adapter = AudioVocalAdapter(
            target_sr=args.sr,
            min_slice_sec=args.min_slice,
            max_slice_sec=args.max_slice,
            target_rms_db=args.rms,
            peak_ceiling_db=args.peak_ceiling,
            trim_subslice_edges=not args.no_trim,
            trim_pad_sec=args.trim_pad,
            max_clip_rate=args.max_clip_rate,
            max_low_mid_ratio=args.max_low_mid_ratio,
            max_side_mid_ratio=args.max_side_mid,
            min_rms_db=args.min_rms,
            max_spectral_flatness=args.max_spectral_flatness,
            speaker_backend=speaker_backend,
            speaker_min_sim=args.speaker_min_sim,
            speaker_ref_path=args.speaker_ref,
            speaker_model_dir=args.speaker_model_dir,
            speaker_min_ref_slices=args.speaker_min_ref_slices,
        )
        model = PrismCleanNet(epochs=args.epochs, seed=args.seed)
        pipeline = PrismCleanPipeline(adapter=adapter, model=model, min_quality=args.min_quality)
        summary = pipeline.run(args.input, args.out)
        report_path = write_html_report(summary, os.path.join(args.out, "report.html"))

        print(f"=== PrismClean Complete ({summary.domain}) ===")
        print(f"Total slices : {summary.total_records} | Kept: {summary.clean_count} | Quarantined: {summary.quarantine_count}")
        print(f"Loss         : {summary.model_loss_start:.4f} -> {summary.model_loss_end:.4f}")
        print(f"Kept quality : {summary.kept_mean_quality:.1f} / 100")
        if "speaker_filter" in summary.extra:
            sf = summary.extra["speaker_filter"]
            print(
                f"Speaker Gate : {sf['backend']} ({sf['status']}, outliers={sf['outlier_count']}, "
                f"min_sim={sf['min_sim']})"
            )
        print(f"Manifest     : {os.path.join(args.out, 'manifest.json')}")
        print(f"HTML Report  : {report_path}")
        return 0

    if args.command == "export":
        return _validate_and_run_export(parser, args)

    if args.command == "studio":
        if not (0 <= args.port <= 65535):
            parser.error("--port must be between 0 and 65535")
        run_studio(
            args.run_dir,
            host=args.host,
            port=args.port,
            allowed_source_roots=args.source_root,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

"""Generate the Phase 6 technical PDF report at reports/freight_rate_prediction_report.pdf.

Uses only Matplotlib (PdfPages) and Pillow/NumPy/JSON from the official
requirements.txt stack, embedding existing validated charts and metrics
without inventing numbers or exposing local machine paths.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt

plt.rcParams["text.parse_math"] = False

from src.config import OUTPUTS_DIR, PROJECT_ROOT, REPORTS_DIR

# Palette matching official scorer chart
TEAL = "#064A56"
SLATE = "#2C3E50"
MUTED = "#556870"
LIGHT_BG = "#F3F7F8"
BORDER = "#CBD7DA"
ACCENT = "#D95F02"
GREEN = "#1E7D4E"

PAGE_W = 8.5
PAGE_H = 11.0


def _new_page(page_num: int, total_pages: int, section_tag: str) -> plt.Figure:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=150)
    fig.patch.set_facecolor("white")
    # Footer across bottom
    fig.text(
        0.06,
        0.025,
        f"Freight Rate Prediction — Spotter ML Engineer Assessment  |  {section_tag}",
        fontsize=7.8,
        color=MUTED,
    )
    fig.text(
        0.94,
        0.025,
        f"Page {page_num} of {total_pages}",
        fontsize=7.8,
        color=MUTED,
        ha="right",
    )
    line = patches.ConnectionPatch(
        (0.06, 0.042),
        (0.94, 0.042),
        "figure fraction",
        "figure fraction",
        color=BORDER,
        linewidth=0.8,
    )
    fig.add_artist(line)
    return fig


def _add_page_header(fig: plt.Figure, title: str, subtitle: str) -> float:
    fig.text(0.06, 0.945, title, fontsize=14.0, fontweight="bold", color=TEAL)
    fig.text(0.06, 0.923, subtitle, fontsize=9.2, color=MUTED)
    rule = patches.ConnectionPatch(
        (0.06, 0.913),
        (0.94, 0.913),
        "figure fraction",
        "figure fraction",
        color=TEAL,
        linewidth=1.5,
    )
    fig.add_artist(rule)
    return 0.892


def _add_section_heading(fig: plt.Figure, y: float, text: str) -> float:
    fig.text(0.06, y, text, fontsize=11.2, fontweight="bold", color=SLATE)
    return y - 0.020


def _add_bullets(
    fig: plt.Figure,
    y: float,
    items: list[str],
    *,
    fontsize: float = 8.6,
    line_h: float = 0.0175,
    x: float = 0.065,
) -> float:
    for item in items:
        fig.text(x, y, item, fontsize=fontsize, color="#1F2933", va="top")
        n_lines = item.count("\n") + 1
        y -= line_h * n_lines + 0.0055
    return y


def _add_callout_box(
    fig: plt.Figure,
    x: float,
    y_top: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    facecolor: str = LIGHT_BG,
    edgecolor: str = TEAL,
) -> None:
    rect = patches.FancyBboxPatch(
        (x, y_top - h),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.008",
        transform=fig.transFigure,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
    )
    fig.add_artist(rect)
    fig.text(x + 0.012, y_top - 0.018, title, fontsize=9.2, fontweight="bold", color=edgecolor, va="top")
    fig.text(x + 0.012, y_top - 0.038, body, fontsize=8.1, color="#1F2933", va="top", linespacing=1.35)


def _add_table(
    fig: plt.Figure,
    y_top: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    fontsize: float = 7.6,
    highlight_rows: set[int] | None = None,
) -> float:
    ax = fig.add_axes([0.06, y_top - h, 0.88, h])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="upper center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1.0, 1.28)

    highlight_rows = highlight_rows or set()
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(TEAL)
            cell.set_text_props(color="white", weight="bold")
        elif (r - 1) in highlight_rows:
            cell.set_facecolor("#E6F2F4")
            cell.set_text_props(color="#0F172A", weight="bold")
        else:
            cell.set_facecolor("white" if r % 2 == 1 else "#F9FBFC")
            cell.set_text_props(color="#1F2933")
    return y_top - h - 0.015


def _add_image(
    fig: plt.Figure,
    img_path: Path,
    x: float,
    y_top: float,
    w: float,
    h: float,
    caption: str,
) -> float:
    ax = fig.add_axes([x, y_top - h, w, h])
    img = mpimg.imread(str(img_path))
    ax.imshow(img)
    ax.axis("off")
    fig.text(
        x + w / 2.0,
        y_top - h - 0.013,
        caption,
        fontsize=7.7,
        color=MUTED,
        ha="center",
        style="italic",
    )
    return y_top - h - 0.026


def build_technical_report(
    output_pdf: Path = REPORTS_DIR / "freight_rate_prediction_report.pdf",
) -> Path:
    """Render the 8-page technical PDF report from validated project artifacts."""
    p5 = json.loads((OUTPUTS_DIR / "phase5_prediction_summary.json").read_text(encoding="utf-8"))
    val_dist = p5["outputs"]["validation_predictions"]["distribution"]
    dec_dist = p5["outputs"]["december_predictions"]["distribution"]

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    total_pages = 8

    with PdfPages(output_pdf) as pdf:
        # ------------------------------------------------------------------
        # PAGE 1: Cover Banner, Executive Summary & Evaluation Scope
        # ------------------------------------------------------------------
        fig = _new_page(1, total_pages, "Executive Summary & Problem Definition")
        banner = patches.Rectangle(
            (0.0, 0.80),
            1.0,
            0.20,
            transform=fig.transFigure,
            facecolor=TEAL,
            edgecolor="none",
        )
        fig.add_artist(banner)
        fig.text(
            0.06,
            0.915,
            "Spot Truckload Freight Rate Prediction",
            fontsize=20,
            fontweight="bold",
            color="white",
        )
        fig.text(
            0.06,
            0.875,
            "Technical Report: Exploratory Analysis, Leakage-Free Feature Engineering,\n"
            "Chronological Validation, Model Optimization & Final Deliverables",
            fontsize=10.2,
            color="#D9E8EA",
            linespacing=1.35,
        )
        fig.text(
            0.06,
            0.822,
            "Spotter Machine Learning Engineer Assessment  |  Pure-NumPy / Pandas / Matplotlib Pipeline  |  Seed: 42",
            fontsize=8.5,
            color="#A9C8CD",
        )

        # KPI Cards row
        cards = [
            ("48,000 / 12,000", "Dev (Jan-Oct) / Val (Nov-Dec)"),
            ("$639.62 RMSE", "Path B Holdout (Sep-Oct, 57 feat)"),
            ("$145.29 MAE", "Path B Holdout ($60.56 MedAE)"),
            ("$647.13 RMSE", "Path A Holdout (Universal, 52 feat)"),
        ]
        card_w = 0.208
        for idx, (val_txt, lbl_txt) in enumerate(cards):
            cx = 0.06 + idx * (card_w + 0.016)
            box = patches.FancyBboxPatch(
                (cx, 0.705),
                card_w,
                0.072,
                boxstyle="round,pad=0.006,rounding_size=0.006",
                transform=fig.transFigure,
                facecolor=LIGHT_BG,
                edgecolor=TEAL,
                linewidth=0.9,
            )
            fig.add_artist(box)
            fig.text(cx + card_w / 2, 0.752, val_txt, fontsize=10.5, fontweight="bold", color=TEAL, ha="center")
            fig.text(cx + card_w / 2, 0.722, lbl_txt, fontsize=7.3, color=MUTED, ha="center")

        y = 0.672
        y = _add_section_heading(fig, y, "1. Executive Summary")
        y = _add_bullets(
            fig,
            y,
            [
                "• Objective: Build a leakage-free machine learning pipeline to predict spot truckload freight rates\n"
                "  (posted_rate in USD) for 12,000 unseen Nov-Dec 2025 loads (validation_predictions.csv) and\n"
                "  31 daily Dec 2025 fixed-lane loads (december_predictions.csv / candidate_december.png).",
                "• Dual-Path Production Architecture (Zero Feature Fabrication): Because december-chart-inputs.csv\n"
                "  omits market_index and quote_signal, we separate inference into two aligned schemas:\n"
                "  - Path B (57 Full Features -> validation.csv): oof_weighted_ensemble (0.65 * Huber GBDT d=4\n"
                "    + 0.35 * Ridge alpha=100), achieving Sep-Oct holdout RMSE $639.62, MAE $145.29, R2 0.8243.\n"
                "  - Path A (52 Universal Features -> December chart): gbdt_huber_d6_120, achieving Sep-Oct\n"
                "    holdout RMSE $647.13, MAE $183.29, R2 0.8202 without inventing missing market signals.",
                "• Final Refitting & Verification: Both validated configurations were refitted on all 48,000 labelled\n"
                "  Jan-Oct rows, verified end-to-end by score.py format checks and 30/30 automated tests.",
            ],
        )

        y -= 0.008
        y = _add_section_heading(fig, y, "2. Problem Definition & Dataset Scope")
        y = _add_table(
            fig,
            y,
            0.155,
            ["Dataset", "Rows", "Cols", "Date Span", "Role & Schema Notes"],
            [
                ["data/train-test.csv", "48,000", "14", "2025-01-01..2025-10-31", "Labelled dev set (posted_rate; 64 cities)"],
                ["data/validation.csv", "12,000", "13", "2025-11-01..2025-12-31", "Eval loads (TE-000001..012000; 8 new cities)"],
                ["data/validation-predictions-template.csv", "12,000", "2", "—", "Required ID order (load_id,predicted_rate)"],
                ["data/december-chart-inputs.csv", "31", "7", "2025-12-01..2025-12-31", "Fixed lane (Lex->Ft Wayne, 360mi, Dry Van)"],
            ],
            col_widths=[0.31, 0.07, 0.05, 0.19, 0.38],
            fontsize=6.9,
        )

        _add_callout_box(
            fig,
            0.06,
            y - 0.005,
            0.88,
            0.165,
            "Important Distinction Across Evaluation, Refitting, Scoring & Final Assessment",
            "1. Phase 3 & Phase 4 Holdout Metrics: Measured strictly out-of-time on Sep-Oct 2025 (n = 9,523) and\n"
            "   unseen-city holdout (n = 2,516) using models trained on Jan-Aug 2025 (n = 38,477).\n"
            "2. Phase 5 Final Refitting: Selected architectures and hyperparameters were refitted on all 48,000 rows\n"
            "   (Jan-Oct 2025) so Sep-Oct market dynamics inform Nov-Dec predictions.\n"
            "3. Official Scorer (score.py): Validates output CSV schemas, row counts, load_id alignment, Dec 1-31\n"
            "   date coverage, finite/positive constraints, and generates candidate_december.png. It does NOT\n"
            "   compute prediction accuracy.\n"
            "4. Spotter Final Evaluation: Ground-truth validation accuracy on the 12,000 Nov-Dec loads is\n"
            "   evaluated by Spotter after submission and has not yet been received.",
            facecolor="#FFF9F2",
            edgecolor=ACCENT,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 2: EDA & Data-Quality Findings
        # ------------------------------------------------------------------
        fig = _new_page(2, total_pages, "EDA & Data-Quality Findings")
        y = _add_page_header(
            fig,
            "3. Exploratory Data Analysis & Data-Quality Findings",
            "Empirical patterns across 48,000 development loads (Jan-Oct 2025) and shift into validation (Nov-Dec 2025)",
        )
        y = _add_bullets(
            fig,
            y,
            [
                "• Target Behavior (posted_rate): Mean $2,373.98, median $2,030.76, std $1,486.49, range $57.22-$25,533.00\n"
                "  (skewness = 1.9024, excess kurtosis = 13.2834). Normalized rate_per_mile has median $2.15/mi (mean $2.22/mi).",
                "• Distance Scaling & Economies of Scale: distance is the dominant predictor (Pearson r = +0.9085, Spearman\n"
                "  rho = +0.9760). Median rate per mile tapers nonlinearly from $2.65/mi (70-328 mi) to $1.89/mi (>2,216 mi).",
                "• Equipment Premiums: Dry Van (56.67%, $2.05/mi median), Flatbed (18.24%, $2.22/mi, +8.5%), and\n"
                "  Reefer (25.09%, $2.31/mi, +13.0%). Mid-week loads (Wed-Thu) average $2.25/mi vs $2.19/mi Sun-Mon.",
                "• Temporal Regime & Unseen Geography Shift: Dev market_index rises from 0.927 (Jan) to 1.301 (May peak)\n"
                "  and softens to 0.893 (Sep) / 0.958 (Oct); validation.csv shifts lower (mean 0.927 vs 1.083 dev), increases\n"
                "  daily volume (196.7 vs 157.9 loads/day), and adds 8 unseen cities (1,447 unseen-city rows / 12.06%).",
                "• Extreme Rate-per-Mile Tail (~1.36%): 317 loads (>= $5.00/mi) and 335 loads (< $1.20/mi) appear evenly\n"
                "  across months and equipment types without separating observed features -> retained and handled via Huber loss.",
            ],
            fontsize=8.3,
        )
        y = _add_image(
            fig,
            REPORTS_DIR / "eda" / "05_distance_vs_posted_rate.png",
            0.06,
            y - 0.004,
            0.88,
            0.27,
            "Figure 1: Distance vs posted_rate and nonlinear rate-per-mile taper (economies of scale + ~1.36% outlier tail).",
        )
        _add_image(
            fig,
            REPORTS_DIR / "eda" / "07_monthly_freight_rate_trends.png",
            0.06,
            y - 0.006,
            0.88,
            0.27,
            "Figure 2: Monthly freight rate trajectory, daily load volume increase, and seasonal market_index regime shift.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 3: Missing-Value, Negative-Weight & Anomaly Handling
        # ------------------------------------------------------------------
        fig = _new_page(3, total_pages, "Data Cleaning & Missing-Value Strategy")
        y = _add_page_header(
            fig,
            "4. Missing-Value, Negative-Weight & Anomaly Handling",
            "Leakage-free cleaning decisions fitted strictly on training partitions inside src/preprocessing.py",
        )
        y = _add_table(
            fig,
            y,
            0.195,
            ["Data Issue", "Dev (48k)", "Val (12k)", "Leakage-Free Resolution"],
            [
                ["Negative weight", "292 (0.61%)", "145 (1.21%)", "Sign-flip: |neg| mean 31,724 vs +pos 31,415 lb; flag + abs()"],
                ["Missing weight", "300 (0.63%)", "165 (1.38%)", "weight_missing flag + equipment-aware train median"],
                ["Missing market_index", "374 (0.78%)", "249 (2.08%)", "Flag + causal prior-day median (< t); MAE 0.0586 vs 0.1428"],
                ["Circuity anomalies", "22 rows", "16 rows", "Keep distance; floor Haversine >=1 mi; clip ratio [0,10] + flag"],
                ["Unseen cities/lanes", "0 (64 cities)", "1,461 (8 new)", "Target-free freq=0.0 + is_known=0 flags + lat/lon features"],
                ["December schema gap", "—", "31 Dec rows", "Train lookup resolves 31/31 coords; market/quote stay NaN"],
            ],
            col_widths=[0.17, 0.12, 0.13, 0.58],
            fontsize=7.1,
        )
        y = _add_image(
            fig,
            REPORTS_DIR / "phase2" / "01_negative_weight_distribution.png",
            0.06,
            y,
            0.88,
            0.295,
            "Figure 3: Negative-weight verification — |negative| weight magnitudes and posted_rate match positive shipments.",
        )
        _add_image(
            fig,
            REPORTS_DIR / "phase2" / "02_market_imputation_comparison.png",
            0.06,
            y - 0.008,
            0.88,
            0.295,
            "Figure 4: Causal prior-day median market_index imputation cuts imputation MAE by 2.4x vs global median.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 4: Feature Engineering & Chronological Validation Strategy
        # ------------------------------------------------------------------
        fig = _new_page(4, total_pages, "Feature Engineering & Validation Design")
        y = _add_page_header(
            fig,
            "5. Feature Engineering & Chronological Validation Strategy",
            "52 Universal / 57 Full leakage-free features and strictly causal time-series + unseen-city splits",
        )
        y = _add_bullets(
            fig,
            y,
            [
                "• Feature Engineering (FreightFeaturePipeline, src/feature_engineering.py):\n"
                "  - Distance (6): distance_clean, log_distance, inverse_distance, distance_squared, distance/weight ratios.\n"
                "  - Weight (6): weight_clean, weight_missing, weight_was_negative, log_weight, weight_per_ton, weight_at_max_cap.\n"
                "  - Geospatial (17): cleaned lat/lon, coords_missing/from_lookup, Haversine, lat/lon deltas, bearing sin/cos, circuity.\n"
                "  - Temporal (13): year, month, day, day_of_week, week_of_year, is_weekend, is_midweek, cyclical sin/cos.\n"
                "  - Categorical (10): target-free pickup/delivery/lane knownness & frequencies + one-hot equipment (with eq_unknown).\n"
                "  - Market (5, Full schema only): market_index_clean, quote_signal_clean, missing flags, distance_x_market_index.",
                "• Chronological Validation Design (src/validation.py — Zero Random Shuffling):\n"
                "  - Primary Holdout: Jan-Aug 2025 train (38,477 rows) -> Sep-Oct 2025 holdout (9,523 rows), matching Nov-Dec 2-mo gap.\n"
                "  - Expanding-Window CV: Folds 1-3 (Mar-Apr, May-Jun, Jul-Aug) used strictly for Phase 4 tuning; Fold 4 (Sep-Oct) held out.\n"
                "  - Unseen-City Holdout: Jan-Aug 56 cities (28,431 rows) -> Sep-Oct 8 unseen cities (2,516 rows) vs 7,007 seen-city rows.\n"
                "  - Leakage Prevention: Per-fold pipeline fitting; TARGET_DERIVED_FORBIDDEN_COLS blocked; < t market imputation.",
            ],
            fontsize=8.1,
        )
        y = _add_image(
            fig,
            REPORTS_DIR / "phase2" / "03_target_formulation_comparison.png",
            0.06,
            y - 0.002,
            0.88,
            0.255,
            "Figure 5: Target heteroskedasticity across distance deciles (posted_rate std grows 4.95x vs bounded rate_per_mile).",
        )
        _add_image(
            fig,
            REPORTS_DIR / "phase3" / "06_chronological_fold_performance.png",
            0.06,
            y - 0.006,
            0.88,
            0.255,
            "Figure 6: Phase 3 baseline performance across 4 expanding-window folds and chronological unseen-city holdout.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 5: Baseline Comparison & Advanced Model Optimization
        # ------------------------------------------------------------------
        fig = _new_page(5, total_pages, "Baselines & Advanced Optimization")
        y = _add_page_header(
            fig,
            "6. Baseline Benchmarking & Phase 4 Model Optimization",
            "Pure-NumPy baselines (Phase 3), target formulation screening & Folds 1-3 CV tuning (Phase 4)",
        )
        y = _add_bullets(
            fig,
            y,
            [
                "• Environment Note: Because Windows Application Control blocked compiled third-party .pyd extensions, all\n"
                "  models are implemented deterministically in pure NumPy on requirements.txt (numpy, pandas, matplotlib).",
                "• Phase 3 Key Findings (Sep-Oct Holdout): RandomForestBaseline + log1p won Universal 52 ($649.15 RMSE,\n"
                "  $198.80 MAE); Ridge + rate_per_mile won Full 57 ($640.22 RMSE, $129.76 MAE). Signal ablation proved\n"
                "  market_index cuts Ridge MAE by -$99.35 ($237.56 -> $138.21), whereas quote_signal adds -$1.49 to -$8.45 MAE.",
                "• Phase 4 Target Screen & Tuning (Folds 1-3 CV): Huber-loss GBDT directly on USD (direct) beat log1p and\n"
                "  rate_per_mile on CV RMSE ($629.69 Univ, $617.72 Full) and decisively beat L2 GBDT (-$15 to -$19 RMSE).",
            ],
            fontsize=8.2,
        )
        y = _add_image(
            fig,
            REPORTS_DIR / "phase4" / "02_target_formulation_cv_comparison.png",
            0.06,
            y - 0.004,
            0.88,
            0.29,
            "Figure 7: Expanding-Window CV (Folds 1-3) target formulation screening for Universal (52) and Full (57) paths.",
        )
        _add_image(
            fig,
            REPORTS_DIR / "phase4" / "01_cv_vs_holdout_comparison.png",
            0.06,
            y - 0.008,
            0.88,
            0.31,
            "Figure 8: Sep-Oct Holdout RMSE and MAE comparison across tuned model families (Universal 52 vs Full 57).",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 6: Final Model Configs, Holdout Metrics & Unseen-City Eval
        # ------------------------------------------------------------------
        fig = _new_page(6, total_pages, "Final Model Selection & Holdout Results")
        y = _add_page_header(
            fig,
            "7. Final Models, Holdout Metrics & Unseen-City Evaluation",
            "Unbiased Phase 4 Sep-Oct holdout (n=9,523) and chronological 8-city unseen holdout (n=2,516)",
        )
        y = _add_table(
            fig,
            y,
            0.255,
            ["Path", "Candidate", "Target", "RMSE", "MAE", "Huber(500)", "MedAE", "R2", "Bias", "Unseen RMSE/MAE"],
            [
                ["52", "rf_phase3_baseline", "log1p", "$649.15", "$198.80", "44,130.7", "$110.73", "0.8191", "+$19.77", "$684.08 / $217.86"],
                ["52", "gbdt_huber_d6_120 *", "direct", "$647.13", "$183.29", "39,987.9", "$100.29", "0.8202", "-$28.55", "$682.71 / $188.60"],
                ["52", "ridge_alpha_100", "direct", "$672.20", "$239.17", "49,382.6", "$178.90", "0.8060", "-$211.02", "$699.37 / $233.93"],
                ["52", "ridge_plus_gbdt_huber", "direct", "$685.69", "$278.12", "57,314.5", "$222.95", "0.7981", "-$253.22", "$712.99 / $278.15"],
                ["52", "oof_ensemble (Rejected)", "ens_usd", "$651.15", "$181.11", "38,980.8", "$107.27", "0.8179", "-$129.65", "$686.06 / $195.89"],
                ["57", "gbdt_huber_d4_120", "direct", "$644.55", "$183.66", "39,584.0", "$104.75", "0.8216", "-$2.47", "$676.60 / $190.16"],
                ["57", "rf_phase3_baseline", "log1p", "$646.56", "$181.91", "40,682.0", "$97.20", "0.8205", "-$21.26", "$680.01 / $197.61"],
                ["57", "ridge_alpha_100", "direct", "$646.95", "$153.90", "35,785.7", "$74.67", "0.8203", "-$104.46", "$679.31 / $160.24"],
                ["57", "ridge_plus_gbdt_huber", "direct", "$650.64", "$179.70", "37,974.5", "$115.70", "0.8182", "-$145.23", "$686.92 / $195.43"],
                ["57", "oof_weighted_ensemble *", "ens_usd", "$639.62", "$145.29", "34,619.6", "$60.56", "0.8243", "-$38.17", "$672.22 / $154.07"],
            ],
            col_widths=[0.05, 0.21, 0.08, 0.08, 0.08, 0.10, 0.08, 0.07, 0.08, 0.17],
            fontsize=6.9,
            highlight_rows={1, 9},
        )
        y = _add_bullets(
            fig,
            y + 0.004,
            [
                "• Path B Selected (57 feat): oof_weighted_ensemble = 0.65 * gbdt_huber_d4_120 (depth=4, n_est=120, lr=0.07,\n"
                "  leaf=20, reg=10, sub=0.85, col=0.75, bins=128) + 0.35 * ridge_alpha_100. Best across every metric & unseen cities.",
                "• Path A Selected (52 feat): gbdt_huber_d6_120 (depth=6, n_est=120, lr=0.06, leaf=20, reg=15, sub=0.80,\n"
                "  col=0.65, bins=128). Beats Phase 3 RF on RMSE, MAE (-7.8%), Huber (-9.4%), and unseen-city MAE (-13.4%).",
            ],
            fontsize=7.8,
            line_h=0.0155,
        )
        y = _add_image(
            fig,
            REPORTS_DIR / "phase4" / "03_fold_stability_comparison.png",
            0.06,
            y,
            0.88,
            0.212,
            "Figure 9: Fold-by-fold stability across Folds 1-3 CV and Sep-Oct holdout.",
        )
        _add_image(
            fig,
            REPORTS_DIR / "phase4" / "04_distance_decile_and_equipment.png",
            0.06,
            y - 0.004,
            0.88,
            0.212,
            "Figure 10: Holdout MAE across distance deciles and equipment types (Dry Van, Flatbed, Reefer).",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 7: Phase 5 Refit, Outputs & Official December Chart
        # ------------------------------------------------------------------
        fig = _new_page(7, total_pages, "Final Refit, Predictions & December Chart")
        y = _add_page_header(
            fig,
            "8. Phase 5 Refit, Predictions & Official December Chart",
            "Refitted on all 48,000 labelled rows (Jan-Oct 2025) and format-validated by official score.py",
        )
        y = _add_bullets(
            fig,
            y,
            [
                "• Full 48,000-Row Refit: Both validated models were refitted on sorted Jan-Oct data (pipeline fit 1.56s;\n"
                "  Path B ensemble 22.50s -> models/full_final_model.pkl; Path A GBDT 32.71s -> models/universal_final_model.pkl).",
                "• Official Scorer Validation (score.py): Confirmed validation_predictions.csv (12,000 rows, exact TE-000001..\n"
                "  TE-012000 alignment, finite > 0) and december_predictions.csv (31 days Dec 1-31, exact input preservation,\n"
                "  finite > 0), and generated scorer_results/candidate_december.png. (Accuracy is evaluated by Spotter.)",
            ],
            fontsize=8.3,
        )
        y = _add_table(
            fig,
            y - 0.004,
            0.145,
            ["Deliverable", "Rows", "Min", "P25", "Median", "Mean", "P75", "Max", "Raw <= 0"],
            [
                [
                    "validation_predictions.csv (Path B)",
                    f"{val_dist['count']:,}",
                    f"${val_dist['min']:,.2f}",
                    f"${val_dist['p25']:,.2f}",
                    f"${val_dist['median']:,.2f}",
                    f"${val_dist['mean']:,.2f}",
                    f"${val_dist['p75']:,.2f}",
                    f"${val_dist['max']:,.2f}",
                    "0",
                ],
                [
                    "december_predictions.csv (Path A)",
                    f"{dec_dist['count']}",
                    f"${dec_dist['min']:,.2f}",
                    f"${dec_dist['p25']:,.2f}",
                    f"${dec_dist['median']:,.2f}",
                    f"${dec_dist['mean']:,.2f}",
                    f"${dec_dist['p75']:,.2f}",
                    f"${dec_dist['max']:,.2f}",
                    "0",
                ],
                [
                    "Hist Jan-Oct Ref (Lex->Ft Wayne, Dry Van)",
                    "21",
                    "$757.93",
                    "$791.25",
                    "$807.89",
                    "$823.31",
                    "$849.17",
                    "$934.37",
                    "—",
                ],
            ],
            col_widths=[0.32, 0.06, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.08],
            fontsize=7.3,
        )
        y = _add_image(
            fig,
            PROJECT_ROOT / "scorer_results" / "candidate_december.png",
            0.06,
            y - 0.015,
            0.88,
            0.39,
            "Figure 11: Official scorer output (scorer_results/candidate_december.png) — smooth Dec 1-31 trajectory ($902.82-$912.21).",
        )
        _add_callout_box(
            fig,
            0.06,
            y - 0.012,
            0.88,
            0.105,
            "December Curve Interpretation",
            "Predicted daily rates for Lexington -> Fort Wayne (360 mi, Dry Van, 32,000 lb) remain tightly bounded\n"
            "between $902.82 (Dec 30) and $912.21 (Dec 18-21, Dec 25-28) with std $2.76, reflecting mild mid-month\n"
            "Q4 seasonal firmness within the historical upper-quartile lane range ($849.17 P75 / $934.37 max).",
            facecolor=LIGHT_BG,
            edgecolor=TEAL,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 8: Limitations, Conclusions & Reproducibility
        # ------------------------------------------------------------------
        fig = _new_page(8, total_pages, "Limitations, Conclusions & Reproducibility")
        y = _add_page_header(
            fig,
            "9. Limitations, Conclusions & Reproducibility",
            "Known constraints, operational guarantees, and exact verification commands",
        )
        y = _add_section_heading(fig, y, "Known Limitations")
        y = _add_bullets(
            fig,
            y,
            [
                "1. Irreducible Outlier Floor (~1.36% Extreme RPM): Loads >= $5.00/mi or < $1.20/mi have no distinguishing\n"
                "   observed features, imposing a ~$635-$645 RMSE floor without dispatch urgency or accessorial attributes.",
                "2. December Macro Blindness (Path A): Without market_index and quote_signal in december-chart-inputs.csv,\n"
                "   Path A relies on Jan-Oct calendar patterns (-$28.55 Sep-Oct holdout bias; -$209.63 on Reefer).",
                "3. Pure-NumPy GBDT Approximation: Fixed fit-time quantile bins (128) and first-order Huber gradient clipping\n"
                "   trade slight convergence efficiency for zero external compiled binary dependencies.",
                "4. Pre-November Label Cutoff: Training data ends on 2025-10-31; sudden late-Q4 macro shocks beyond\n"
                "   observed Nov-Dec market_index levels cannot be directly observed in historical targets.",
            ],
            fontsize=8.4,
        )
        y -= 0.008
        y = _add_section_heading(fig, y, "Conclusions")
        y = _add_bullets(
            fig,
            y,
            [
                "• Chronological validation and causal preprocessing prevent temporal and target leakage while realistically\n"
                "  mirroring Nov-Dec volume, market_index, and 8-city unseen-lane shifts.",
                "• Separating Path B (57 features) from Path A (52 universal features) captures full market_index gains on\n"
                "  validation.csv (-35% MAE vs universal RF baseline) without ever fabricating missing December inputs.",
                "• All 30 automated unit/integration tests pass across Phases 2-5, original data CSVs and score.py are\n"
                "  untouched, and inference reproduces byte-for-byte from saved model artifacts.",
            ],
            fontsize=8.4,
        )
        y -= 0.010
        y = _add_section_heading(fig, y, "Reproducibility Commands")
        _add_callout_box(
            fig,
            0.06,
            y,
            0.88,
            0.22,
            "Exact Verification & Reproduction Commands (from repository root)",
            "# 1. Reproduce validation_predictions.csv & december_predictions.csv from saved bundles:\n"
            ".venv\\Scripts\\python.exe src/generate_predictions.py\n\n"
            "# 2. Full refit on all 48,000 rows of data/train-test.csv + prediction generation:\n"
            ".venv\\Scripts\\python.exe -m src.generate_predictions --refit\n\n"
            "# 3. Official format scoring & December chart generation:\n"
            ".venv\\Scripts\\python.exe score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv\n\n"
            "# 4. Complete automated test suite (30 tests):\n"
            ".venv\\Scripts\\python.exe -m unittest discover -s tests -v",
            facecolor="#F4F6F8",
            edgecolor=SLATE,
        )
        pdf.savefig(fig)
        plt.close(fig)

    return output_pdf


if __name__ == "__main__":
    out = build_technical_report()
    print(f"Generated technical PDF report: {out}")

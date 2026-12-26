"""Generate a UML 2.5 Activity Diagram with Swimlanes for the CBIR experimental pipeline."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


def _rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#FFFFFF",
    ec: str = "#1E3A8A",
    lw: float = 1.6,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    title_fs: float = 10.2,
    sub_fs: float = 8.6,
    zorder: int = 4,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    cy = y + h / 2.0
    if subtitle:
        ax.text(
            cx,
            cy + h * 0.19,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            cy - h * 0.17,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color=sub_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )
    return patch


def _artifact_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    stereotype: str,
    title: str,
    subtitle: str = "",
    fc: str = "#FEF3C7",
    ec: str = "#B45309",
    lw: float = 1.4,
    zorder: int = 4,
):
    patch = Rectangle(
        (x, y),
        w,
        h,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    ax.text(
        cx,
        y + h * 0.78,
        stereotype,
        ha="center",
        va="center",
        fontsize=8.1,
        fontstyle="italic",
        color="#92400E",
        zorder=zorder + 1,
    )
    ax.text(
        cx,
        y + h * (0.49 if subtitle else 0.36),
        title,
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#451A03",
        zorder=zorder + 1,
    )
    if subtitle:
        ax.text(
            cx,
            y + h * 0.21,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#78350F",
            zorder=zorder + 1,
        )
    return patch


def _diamond(ax, cx: float, cy: float, half_w: float, half_h: float, label: str = "", zorder: int = 5):
    pts = [(cx, cy + half_h), (cx + half_w, cy), (cx, cy - half_h), (cx - half_w, cy)]
    poly = Polygon(
        pts,
        closed=True,
        facecolor="#FFF7ED",
        edgecolor="#C2410C",
        linewidth=1.65,
        zorder=zorder,
    )
    ax.add_patch(poly)
    if label:
        ax.text(
            cx,
            cy,
            label,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color="#7C2D12",
            zorder=zorder + 1,
        )
    return poly


def _arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    dashed: bool = False,
    color: str = "#1E293B",
    lw: float = 1.45,
    rad: float = 0.0,
    zorder: int = 6,
):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6.0,head_width=3.3" if not dashed else "->,head_length=5.6,head_width=3.2",
        linestyle=(0, (4, 3)) if dashed else "solid",
        color=color,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def _polyline_arrow(
    ax,
    pts: list[tuple[float, float]],
    dashed: bool = False,
    color: str = "#1E293B",
    lw: float = 1.45,
    zorder: int = 6,
):
    if len(pts) >= 3:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(
            xs,
            ys,
            linestyle=(0, (4, 3)) if dashed else "solid",
            color=color,
            linewidth=lw,
            zorder=zorder,
        )
    if len(pts) >= 2:
        _arrow(ax, pts[-2], pts[-1], dashed=dashed, color=color, lw=lw, zorder=zorder)


def generate_cbir_uml_diagram(output_png: Path, output_svg: Path | None = None) -> tuple[Path, Path | None]:
    """Render and save a clean UML 2.5 Activity Diagram for the CBIR pipeline."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(16.0, 11.4), dpi=300)
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 11.4)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Outer UML Activity Frame: act [CBIR Experimental Pipeline]
    frame = Rectangle((0.18, 0.18), 15.64, 11.04, facecolor="#FFFFFF", edgecolor="#0F172A", linewidth=1.8, zorder=1)
    ax.add_patch(frame)
    tab_pts = [(0.18, 11.22), (10.75, 11.22), (10.75, 10.94), (10.42, 10.68), (0.18, 10.68)]
    ax.add_patch(Polygon(tab_pts, closed=True, facecolor="#E2E8F0", edgecolor="#0F172A", linewidth=1.5, zorder=2))
    ax.text(
        0.34,
        10.95,
        "act  CBIR Experimental Pipeline (Handcrafted HSV/LBP vs Frozen CLIP/DINOv2 & Late Fusion)",
        ha="left",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        zorder=3,
    )

    # 4 Horizontal Swimlanes (Partitions)
    lanes = [
        ("1. Data Ingestion &\nDisjoint Splitting\n(src/datasets.py)", 8.05, 10.60, "#F8FAFC", "#1E3A8A"),
        ("2. Parallel Feature\nExtraction\n(src/features.py)", 5.42, 8.05, "#F1F5F9", "#0F766E"),
        ("3. Calibration &\nFusion Tuning\n(src/retrieval.py)", 2.80, 5.42, "#F8FAFC", "#1D4ED8"),
        ("4. Frozen Evaluation,\nRobustness & Export\n(retrieval/robust/eff)", 0.24, 2.80, "#F1F5F9", "#334155"),
    ]
    lane_x0, lane_x1 = 0.24, 15.76
    hdr_w = 2.00

    for title, y0, y1, bg, hdr_col in lanes:
        ax.add_patch(Rectangle((lane_x0, y0), lane_x1 - lane_x0, y1 - y0, facecolor=bg, edgecolor="#94A3B8", linewidth=1.1, zorder=1))
        ax.add_patch(Rectangle((lane_x0, y0), hdr_w, y1 - y0, facecolor="#E2E8F0", edgecolor="#64748B", linewidth=1.2, zorder=2))
        ax.text(
            lane_x0 + hdr_w / 2.0,
            (y0 + y1) / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=hdr_col,
            linespacing=1.25,
            zorder=3,
        )

    # =========================================================================
    # SWIMLANE 1: Data Ingestion & Disjoint Splitting (y in 8.05..10.60)
    # =========================================================================
    ax.add_patch(Circle((2.58, 9.60), 0.14, facecolor="#0F172A", edgecolor="#0F172A", zorder=6))
    ax.text(2.58, 9.84, "Start", ha="center", va="bottom", fontsize=9.4, color="#334155")

    _arrow(ax, (2.72, 9.60), (3.04, 9.60))
    _rounded_box(
        ax, 3.06, 9.15, 2.35, 0.90,
        "Load Datasets & Config",
        "YAML + .env HF Token\n4 Benchmarks (HF + Tar)",
        fc="#FFFFFF", ec="#1E3A8A",
    )

    _artifact_box(
        ax, 3.06, 8.15, 2.35, 0.72,
        "Local Cache",
        "A:\\System_libSave",
        "huggingface/ & kth_tips2b/",
    )
    _arrow(ax, (4.23, 8.87), (4.23, 9.12), dashed=True, color="#B45309", lw=1.25)

    _arrow(ax, (5.44, 9.60), (5.84, 9.60))
    _diamond(ax, 6.29, 9.60, 0.44, 0.37, "Dedup?")
    ax.text(7.24, 9.73, "[true]", ha="center", va="bottom", fontsize=9.2, color="#C2410C", fontweight="bold")
    _arrow(ax, (6.73, 9.60), (7.64, 9.60))
    _rounded_box(
        ax, 7.66, 9.18, 2.15, 0.84,
        "MD5 Exact Dedup",
        "Clean RGB -> MD5 Hash\nDrop Duplicate Images",
        fc="#FFFFFF", ec="#1E3A8A",
    )

    # [false] bypass cleanly routed below MD5 box
    _polyline_arrow(ax, [(6.29, 9.23), (6.29, 8.66), (10.05, 8.66), (10.05, 9.60)], color="#475569", lw=1.25)
    ax.text(8.17, 8.47, "[false: keep raw records]", ha="center", va="top", fontsize=9.0, color="#475569")

    _arrow(ax, (9.84, 9.60), (10.22, 9.60))
    _diamond(ax, 10.67, 9.60, 0.44, 0.37, "Mode?")
    ax.text(11.65, 9.73, "[pilot / full]", ha="center", va="bottom", fontsize=9.2, color="#C2410C", fontweight="bold")
    _arrow(ax, (11.11, 9.60), (12.15, 9.60))

    _rounded_box(
        ax, 12.18, 9.14, 2.55, 0.92,
        "Disjoint ID Split",
        ">=4 imgs/ID; seed=42\n50% Train | 25% Val | 25% Test",
        fc="#EFF6FF", ec="#1E3A8A",
    )
    _artifact_box(
        ax, 12.18, 8.15, 3.32, 0.72,
        "Retrieval Splits (Zero Leakage)",
        "Per-Split 30% Query / 70% Gallery",
        "Pilot: <=32 IDs (<=10 imgs) | Full: all IDs",
    )
    _polyline_arrow(ax, [(14.77, 9.60), (15.16, 9.60), (15.16, 8.87)], color="#1E3A8A")

    # Inter-lane control flow 1 -> 2 (routed cleanly above <<fork>>/<<join>>)
    _polyline_arrow(
        ax,
        [(14.65, 8.15), (14.65, 7.88), (2.78, 7.88), (2.78, 6.62), (3.30, 6.62)],
        color="#0F172A",
        lw=1.55,
    )

    # =========================================================================
    # SWIMLANE 2: Parallel Feature Extraction (y in 5.42..8.05)
    # Two true parallel sub-tracks (Handcrafted CPU vs Frozen Vision Models GPU)
    # =========================================================================
    ax.add_patch(Rectangle((3.30, 5.60), 0.14, 1.92, facecolor="#0F172A", edgecolor="#0F172A", zorder=7))
    ax.text(3.37, 7.56, "Fork", ha="center", va="bottom", fontsize=9.0, color="#334155")

    # Sub-track 1 container: Handcrafted Descriptors (CPU)
    _arrow(ax, (3.44, 7.14), (4.05, 7.14), color="#0F766E")
    ax.add_patch(
        FancyBboxPatch(
            (4.07, 6.72),
            9.18,
            0.88,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor="#ECFDF5",
            edgecolor="#0F766E",
            linestyle="--",
            linewidth=1.35,
            zorder=3,
        )
    )
    ax.text(4.20, 7.49, "Parallel: Handcrafted Extractors (CPU)", ha="left", va="center", fontsize=9.5, fontweight="bold", color="#0F766E", zorder=4)
    _rounded_box(
        ax, 4.22, 6.78, 2.70, 0.56,
        "M1: HSV Global",
        "256x256, 18x8x8 -> 1,152-D L1",
        fc="#FFFFFF", ec="#0F766E", lw=1.3, title_fs=9.0, sub_fs=7.8,
    )
    _rounded_box(
        ax, 7.30, 6.78, 2.70, 0.56,
        "M2: HSV Spatial 2x2",
        "4 grid cells -> 4,608-D L1",
        fc="#FFFFFF", ec="#0F766E", lw=1.3, title_fs=9.0, sub_fs=7.8,
    )
    _rounded_box(
        ax, 10.38, 6.78, 2.70, 0.56,
        "M3: Uniform LBP",
        "Gray, P=16, R=2 -> 18-D L1",
        fc="#FFFFFF", ec="#0F766E", lw=1.3, title_fs=9.0, sub_fs=7.8,
    )
    _arrow(ax, (13.28, 7.14), (13.86, 7.14), color="#0F766E")

    # Sub-track 2 container: Frozen Foundation Models (GPU)
    _arrow(ax, (3.44, 6.04), (4.05, 6.04), color="#1D4ED8")
    ax.add_patch(
        FancyBboxPatch(
            (4.07, 5.58),
            9.18,
            0.92,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor="#EFF6FF",
            edgecolor="#1D4ED8",
            linestyle="--",
            linewidth=1.35,
            zorder=3,
        )
    )
    ax.text(4.20, 6.39, "Parallel: Frozen Vision Foundation Models (GPU, no fine-tuning)", ha="left", va="center", fontsize=9.5, fontweight="bold", color="#1D4ED8", zorder=4)
    _rounded_box(
        ax, 4.22, 5.64, 2.70, 0.58,
        "M4: CLIP ViT-B/32",
        "Frozen: 512-D L2-norm",
        fc="#FFFFFF", ec="#1D4ED8", lw=1.3, title_fs=9.0, sub_fs=7.8,
    )
    _rounded_box(
        ax, 7.30, 5.64, 2.70, 0.58,
        "M5: DINOv2 CLS",
        "Frozen: 768-D CLS, L2-norm",
        fc="#FFFFFF", ec="#1D4ED8", lw=1.3, title_fs=9.0, sub_fs=7.8,
    )
    _rounded_box(
        ax, 10.38, 5.64, 2.70, 0.58,
        "M5b: DINOv2 MeanPatch",
        "Ablation: 768-D Patch, L2",
        fc="#FFFFFF", ec="#1D4ED8", lw=1.3, title_fs=9.0, sub_fs=7.8,
    )
    # Dashed dependency from M5 -> M5b (shared backbone weights)
    _arrow(ax, (10.04, 5.93), (10.34, 5.93), dashed=True, color="#1D4ED8", lw=1.2)
    _arrow(ax, (13.28, 6.04), (13.86, 6.04), color="#1D4ED8")

    # Vertical UML Join Bar
    ax.add_patch(Rectangle((13.86, 5.60), 0.14, 1.92, facecolor="#0F172A", edgecolor="#0F172A", zorder=7))
    ax.text(13.93, 7.56, "Join", ha="center", va="bottom", fontsize=9.0, color="#334155")

    ax.text(
        14.88,
        6.68,
        "Unified\nFeatureExtractor\nAPI (float32)\n& HF Cache",
        ha="center",
        va="center",
        fontsize=9.6,
        fontstyle="italic",
        color="#475569",
    )

    # Inter-lane flow 2 -> 3
    _polyline_arrow(ax, [(13.93, 5.65), (13.93, 5.25), (2.82, 5.25), (2.82, 4.92)], color="#0F172A", lw=1.55)

    # =========================================================================
    # SWIMLANE 3: Calibration & Fusion Tuning (y in 2.80..5.42)
    # =========================================================================
    _diamond(ax, 2.82, 4.54, 0.44, 0.37, "HSV?")
    ax.text(3.96, 4.68, "[M1/M2 on Train]", ha="center", va="bottom", fontsize=9.2, color="#C2410C", fontweight="bold")
    _arrow(ax, (3.26, 4.54), (4.68, 4.54), color="#1D4ED8")

    _rounded_box(
        ax, 4.70, 4.06, 2.80, 0.96,
        "Train HSV Calibration",
        "Sweep Bins (8x4x4, 12x6x6, 18x8x8)\n& 5 Hist Metrics -> Pick Best",
        fc="#FFFFFF", ec="#1D4ED8",
    )
    _arrow(ax, (7.54, 4.54), (8.00, 4.54), color="#1D4ED8")

    _rounded_box(
        ax, 8.02, 4.06, 2.90, 0.96,
        "Val Score Normalization",
        "Fit z-score (mu, sigma) on Val\nfor Base (M1) & Deep (M4/M5)",
        fc="#EFF6FF", ec="#1D4ED8",
    )

    _polyline_arrow(ax, [(2.82, 4.17), (2.82, 3.34), (9.47, 3.34), (9.47, 4.03)], color="#475569", lw=1.25)
    ax.text(6.15, 3.16, "[M3 LBP, frozen M4 CLIP & M5 DINOv2: skip Train -> Val scores & direct Test]", ha="center", va="top", fontsize=9.2, color="#475569")

    _arrow(ax, (10.96, 4.54), (11.42, 4.54), color="#1D4ED8")
    _rounded_box(
        ax, 11.44, 4.06, 2.40, 0.96,
        "Val Alpha Grid Search",
        "21 steps alpha in [0, 1]\nArgmax Val mAP (M6, M7)",
        fc="#EFF6FF", ec="#1D4ED8",
    )

    _artifact_box(
        ax, 11.44, 2.94, 4.00, 0.78,
        "Frozen Calibration & Fusion Spec",
        "OutModel/cbir_artifacts/*.json",
        "Selected M1 + z-score (mu, sigma) + optimal alpha*",
    )
    _polyline_arrow(ax, [(13.88, 4.54), (14.65, 4.54), (14.65, 3.74)], dashed=True, color="#B45309", lw=1.35)

    # Inter-lane flow 3 -> 4
    _polyline_arrow(ax, [(13.44, 2.94), (13.44, 2.61), (3.55, 2.61), (3.55, 2.01)], color="#0F172A", lw=1.55)

    # =========================================================================
    # SWIMLANE 4: Frozen Evaluation, Robustness & Export (y in 0.24..2.80)
    # =========================================================================
    _rounded_box(
        ax, 2.40, 1.05, 2.40, 0.92,
        "Held-out Test Indexing",
        "NumPy Hist + FAISS IndexFlatIP\nExact Search (M1..M5b, M6, M7)",
        fc="#FFFFFF", ec="#334155",
    )
    _arrow(ax, (4.84, 1.51), (5.20, 1.51), color="#334155")

    ax.add_patch(Rectangle((5.20, 0.50), 0.13, 2.02, facecolor="#0F172A", edgecolor="#0F172A", zorder=7))

    _arrow(ax, (5.33, 2.15), (5.72, 2.15), color="#334155")
    _rounded_box(
        ax, 5.74, 1.80, 3.45, 0.68,
        "Standard Retrieval Metrics",
        "Top-1/5/10, P@5, R@5/10, mAP, 95% CI",
        fc="#FFFFFF", ec="#334155",
    )

    _arrow(ax, (5.33, 1.41), (5.72, 1.41), color="#334155")
    _rounded_box(
        ax, 5.74, 1.07, 3.45, 0.68,
        "Query-Side Robustness",
        "8 Perturbations vs Clean Index (Retention%)",
        fc="#FFFFFF", ec="#334155",
    )

    _arrow(ax, (5.33, 0.67), (5.72, 0.67), color="#334155")
    _rounded_box(
        ax, 5.74, 0.34, 3.45, 0.68,
        "Efficiency Profiling",
        "Extract ms, Query ms, RAM & VRAM MB",
        fc="#FFFFFF", ec="#334155",
    )

    _arrow(ax, (9.23, 2.15), (9.65, 2.15), color="#334155")
    _arrow(ax, (9.23, 1.41), (9.65, 1.41), color="#334155")
    _arrow(ax, (9.23, 0.67), (9.65, 0.67), color="#334155")

    ax.add_patch(Rectangle((9.65, 0.50), 0.13, 2.02, facecolor="#0F172A", edgecolor="#0F172A", zorder=7))

    _arrow(ax, (9.78, 1.50), (10.18, 1.50), color="#0F172A")
    _rounded_box(
        ax, 10.20, 1.04, 2.30, 0.92,
        "Export & Visualize",
        "Generate CSVs, JSON,\nBar Charts & Top-5 Grids",
        fc="#ECFDF5", ec="#0F766E",
    )
    _arrow(ax, (12.54, 1.50), (12.90, 1.50), dashed=True, color="#B45309", lw=1.35)
    _artifact_box(
        ax, 12.92, 1.04, 2.05, 0.92,
        "Results",
        "outputs/pilot | full",
        "experiment_report.json\n*.csv, figures/*.png",
    )

    _arrow(ax, (14.98, 1.50), (15.26, 1.50), color="#0F172A")
    ax.add_patch(Circle((15.46, 1.50), 0.17, facecolor="#FFFFFF", edgecolor="#0F172A", linewidth=2.0, zorder=6))
    ax.add_patch(Circle((15.46, 1.50), 0.10, facecolor="#0F172A", edgecolor="#0F172A", zorder=7))
    ax.text(15.46, 1.18, "End", ha="center", va="top", fontsize=9.4, color="#334155")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    if output_svg is not None:
        output_svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_svg, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return output_png, output_svg


def generate_cbir_drawio(output_drawio: Path) -> Path:
    """Export an editable Draw.io (.drawio) UML 2.5 Activity Diagram matching the CBIR pipeline."""
    # Canvas scale: 1 unit = 100 px -> 1600 x 1140 px; Y_drawio = 1140 - y_mpl * 100
    H_PX = 1140
    S = 100.0

    def to_px(x_mpl: float, y_mpl: float, w_mpl: float, h_mpl: float) -> tuple[int, int, int, int]:
        return (
            round(x_mpl * S),
            round(H_PX - (y_mpl + h_mpl) * S),
            round(w_mpl * S),
            round(h_mpl * S),
        )

    mxfile = ET.Element("mxfile", host="app.diagrams.net", modified="2026-12-08T19:20:00.000Z", agent="Antigravity", version="24.7.17")
    diagram = ET.SubElement(mxfile, "diagram", id="cbir-uml-activity", name="CBIR UML Pipeline")
    model = ET.SubElement(
        diagram,
        "mxGraphModel",
        dx="1600",
        dy="1140",
        grid="1",
        gridSize="10",
        guides="1",
        tooltips="1",
        connect="1",
        arrows="1",
        fold="1",
        page="1",
        pageScale="1",
        pageWidth="1600",
        pageHeight="1140",
        math="0",
        shadow="0",
    )
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    def add_vertex(
        cid: str,
        value: str,
        style: str,
        x: int,
        y: int,
        w: int,
        h: int,
        parent: str = "1",
    ) -> None:
        cell = ET.SubElement(root, "mxCell", id=cid, value=value, style=style, vertex="1", parent=parent)
        ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), **{"as": "geometry"})

    def add_edge(
        cid: str,
        src: str,
        tgt: str,
        value: str = "",
        style: str = "",
        points: list[tuple[int, int]] | None = None,
        parent: str = "1",
        label_y: int = 0,
    ) -> None:
        cell = ET.SubElement(
            root,
            "mxCell",
            id=cid,
            value=value,
            style=style,
            edge="1",
            parent=parent,
            source=src,
            target=tgt,
        )
        geom = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
        if label_y:
            geom.set("y", str(label_y))
            ET.SubElement(geom, "mxPoint", **{"as": "offset"})
        if points:
            arr = ET.SubElement(geom, "Array", **{"as": "points"})
            for px, py in points:
                ET.SubElement(arr, "mxPoint", x=str(px), y=str(py))

    # Outer UML Activity Frame & Header Tab
    fx, fy, fw, fh = to_px(0.18, 0.18, 15.64, 11.04)
    add_vertex(
        "frame",
        "",
        "rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#0F172A;strokeWidth=2;",
        fx, fy, fw, fh,
    )
    tx, ty, tw, th = to_px(0.18, 10.68, 8.20, 0.54)
    add_vertex(
        "frame_tab",
        "<b>act</b>&nbsp;&nbsp;CBIR Experimental Pipeline (Handcrafted HSV/LBP vs Frozen CLIP/DINOv2 &amp; Late Fusion)",
        "shape=card;whiteSpace=wrap;html=1;size=16;direction=west;flipH=1;flipV=1;fillColor=#E2E8F0;strokeColor=#0F172A;strokeWidth=1.5;align=left;spacingLeft=12;fontSize=12;fontStyle=1;fontColor=#0F172A;",
        tx, ty, tw, th,
    )

    # 4 Horizontal Swimlanes (coordinates relative to lane container inside each lane)
    lane_specs = [
        ("lane1", "&lt;&lt;partition&gt;&gt;<br><b>1. Data Ingestion &amp;<br>Disjoint Splitting</b><br><font style='font-size:10px'>(src/datasets.py)</font>", 8.05, 10.60, "#F8FAFC", "#1E3A8A"),
        ("lane2", "&lt;&lt;partition&gt;&gt;<br><b>2. Parallel Feature<br>Extraction</b><br><font style='font-size:10px'>(src/features.py)</font>", 5.42, 8.05, "#F1F5F9", "#0F766E"),
        ("lane3", "&lt;&lt;partition&gt;&gt;<br><b>3. Calibration &amp;<br>Fusion Tuning</b><br><font style='font-size:10px'>(src/retrieval.py)</font>", 2.80, 5.42, "#F8FAFC", "#1D4ED8"),
        ("lane4", "&lt;&lt;partition&gt;&gt;<br><b>4. Frozen Evaluation,<br>Robustness &amp; Export</b><br><font style='font-size:10px'>(retrieval/robust/eff)</font>", 0.24, 2.80, "#F1F5F9", "#334155"),
    ]
    lane_bounds: dict[str, tuple[int, int]] = {}
    for lid, title, y0, y1, bg, col in lane_specs:
        lx, ly, lw, lh = to_px(0.24, y0, 15.52, y1 - y0)
        lane_bounds[lid] = (lx, ly)
        add_vertex(
            lid,
            title,
            f"swimlane;horizontal=0;whiteSpace=wrap;html=1;startSize=200;fillColor=#E2E8F0;swimlaneFillColor={bg};strokeColor=#64748B;strokeWidth=1.2;fontColor={col};fontSize=12;",
            lx, ly, lw, lh,
        )

    def add_in_lane(lid: str, cid: str, value: str, style: str, x_mpl: float, y_mpl: float, w_mpl: float, h_mpl: float) -> None:
        gx, gy, gw, gh = to_px(x_mpl, y_mpl, w_mpl, h_mpl)
        lx, ly = lane_bounds[lid]
        add_vertex(cid, value, style, gx - lx, gy - ly, gw, gh, parent=lid)

    # Helper styles
    act_blue = "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#1E3A8A;strokeWidth=1.6;fontColor=#0F172A;fontSize=11;"
    act_blue_tint = "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#EFF6FF;strokeColor=#1D4ED8;strokeWidth=1.6;fontColor=#0F172A;fontSize=11;"
    act_teal = "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#ECFDF5;strokeColor=#0F766E;strokeWidth=1.6;fontColor=#0F172A;fontSize=11;"
    act_slate = "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#334155;strokeWidth=1.6;fontColor=#0F172A;fontSize=11;"
    art_style = "shape=rectangle;whiteSpace=wrap;html=1;fillColor=#FEF3C7;strokeColor=#B45309;strokeWidth=1.4;fontColor=#451A03;fontSize=11;"
    dia_style = "rhombus;whiteSpace=wrap;html=1;fillColor=#FFF7ED;strokeColor=#C2410C;strokeWidth=1.6;fontColor=#7C2D12;fontStyle=1;fontSize=11;"
    bar_style = "rounded=0;whiteSpace=wrap;html=1;fillColor=#0F172A;strokeColor=#0F172A;"

    edge_solid = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#0F172A;strokeWidth=1.5;endArrow=block;endFill=1;fontColor=#C2410C;fontSize=11;fontStyle=1;"
    edge_gray = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#475569;strokeWidth=1.3;endArrow=block;endFill=1;fontColor=#475569;fontSize=11;"
    edge_dash = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;dashed=1;dashPattern=6 4;strokeColor=#B45309;strokeWidth=1.35;endArrow=open;endFill=0;"

    # --- SWIMLANE 1 NODES ---
    add_in_lane("lane1", "start", "", "ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#0F172A;strokeColor=#0F172A;", 2.44, 9.46, 0.28, 0.28)
    add_in_lane("lane1", "lbl_start", "Start", "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontSize=10;fontColor=#334155;", 2.34, 9.76, 0.48, 0.24)
    add_in_lane(
        "lane1", "load_ds",
        "<b>Load Datasets &amp; Config</b><br><font style='font-size:10px'>YAML + .env HF Token<br>4 Benchmarks (HF + Tar)</font>",
        act_blue, 3.06, 9.15, 2.35, 0.90,
    )
    add_in_lane(
        "lane1", "cache_ds",
        "<i>&lt;&lt;datastore&gt;&gt; Local Cache</i><br><b>A:\\System_libSave</b><br><font style='font-size:10px'>huggingface/ &amp; kth_tips2b/</font>",
        art_style, 3.06, 8.15, 2.35, 0.72,
    )
    add_in_lane("lane1", "dec_dedup", "Dedup?", dia_style, 5.85, 9.23, 0.88, 0.74)
    add_in_lane(
        "lane1", "md5_dedup",
        "<b>MD5 Exact Dedup</b><br><font style='font-size:10px'>Clean RGB -&gt; MD5 Hash<br>Drop Duplicate Images</font>",
        act_blue, 7.66, 9.18, 2.15, 0.84,
    )
    add_in_lane("lane1", "dec_mode", "Mode?", dia_style, 10.23, 9.23, 0.88, 0.74)
    add_in_lane(
        "lane1", "disjoint_split",
        "<b>Disjoint ID Split</b><br><font style='font-size:10px'>&gt;=4 imgs/ID; seed=42<br>50% Train | 25% Val | 25% Test</font>",
        act_blue_tint, 12.18, 9.14, 2.55, 0.92,
    )
    add_in_lane(
        "lane1", "art_splits",
        "<i>&lt;&lt;artifact&gt;&gt; Retrieval Splits (Zero Leakage)</i><br><b>Per-Split 30% Query / 70% Gallery</b><br><font style='font-size:10px'>Pilot: &lt;=32 IDs (&lt;=10 imgs) | Full: all IDs</font>",
        art_style, 12.18, 8.15, 3.32, 0.72,
    )

    # --- SWIMLANE 2 NODES ---
    add_in_lane("lane2", "fork2", "", bar_style, 3.30, 5.60, 0.14, 1.92)
    add_in_lane(
        "lane2", "lbl_fork2", "&lt;&lt;fork&gt;&gt;",
        "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontSize=10;fontColor=#334155;",
        3.00, 7.54, 0.76, 0.24,
    )
    add_in_lane(
        "lane2", "reg_hc",
        "<b><font color='#0F766E'>&lt;&lt;parallel region&gt;&gt; Handcrafted Extractors (CPU)</font></b>",
        "rounded=1;arcSize=10;dashed=1;dashPattern=6 4;whiteSpace=wrap;html=1;fillColor=#ECFDF5;strokeColor=#0F766E;strokeWidth=1.4;verticalAlign=top;align=left;spacingLeft=10;spacingTop=4;fontSize=10;",
        4.07, 6.72, 9.18, 0.88,
    )
    add_in_lane(
        "lane2", "m1", "<b>M1: HSV Global</b><br><font style='font-size:10px'>256x256, 18x8x8 -&gt; 1,152-D L1</font>",
        "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#0F766E;strokeWidth=1.3;fontSize=11;",
        4.22, 6.78, 2.70, 0.56,
    )
    add_in_lane(
        "lane2", "m2", "<b>M2: HSV Spatial 2x2</b><br><font style='font-size:10px'>4 grid cells -&gt; 4,608-D L1</font>",
        "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#0F766E;strokeWidth=1.3;fontSize=11;",
        7.30, 6.78, 2.70, 0.56,
    )
    add_in_lane(
        "lane2", "m3", "<b>M3: Uniform LBP</b><br><font style='font-size:10px'>Gray, P=16, R=2 -&gt; 18-D L1</font>",
        "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#0F766E;strokeWidth=1.3;fontSize=11;",
        10.38, 6.78, 2.70, 0.56,
    )

    add_in_lane(
        "lane2", "reg_deep",
        "<b><font color='#1D4ED8'>&lt;&lt;parallel region&gt;&gt; Frozen Vision Foundation Models (GPU, no fine-tuning)</font></b>",
        "rounded=1;arcSize=10;dashed=1;dashPattern=6 4;whiteSpace=wrap;html=1;fillColor=#EFF6FF;strokeColor=#1D4ED8;strokeWidth=1.4;verticalAlign=top;align=left;spacingLeft=10;spacingTop=4;fontSize=10;",
        4.07, 5.58, 9.18, 0.92,
    )
    add_in_lane(
        "lane2", "m4", "<b>M4: CLIP ViT-B/32</b><br><font style='font-size:10px'>&lt;&lt;frozen&gt;&gt; 512-D L2-norm</font>",
        "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#1D4ED8;strokeWidth=1.3;fontSize=11;",
        4.22, 5.64, 2.70, 0.58,
    )
    add_in_lane(
        "lane2", "m5", "<b>M5: DINOv2 CLS</b><br><font style='font-size:10px'>&lt;&lt;frozen&gt;&gt; 768-D CLS, L2-norm</font>",
        "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#1D4ED8;strokeWidth=1.3;fontSize=11;",
        7.30, 5.64, 2.70, 0.58,
    )
    add_in_lane(
        "lane2", "m5b", "<b>M5b: DINOv2 MeanPatch</b><br><font style='font-size:10px'>&lt;&lt;ablation&gt;&gt; 768-D Patch, L2</font>",
        "rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#1D4ED8;strokeWidth=1.3;fontSize=11;",
        10.38, 5.64, 2.70, 0.58,
    )
    add_in_lane("lane2", "join2", "", bar_style, 13.86, 5.60, 0.14, 1.92)
    add_in_lane(
        "lane2", "lbl_join2", "&lt;&lt;join&gt;&gt;",
        "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontSize=10;fontColor=#334155;",
        13.55, 7.54, 0.76, 0.24,
    )
    add_in_lane(
        "lane2", "note_api", "<i>Unified<br>FeatureExtractor<br>API (float32)<br>&amp; HF Cache</i>",
        "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontSize=10;fontColor=#475569;",
        14.15, 6.18, 1.45, 1.00,
    )

    # --- SWIMLANE 3 NODES ---
    add_in_lane("lane3", "dec_hsv", "HSV?", dia_style, 2.38, 4.17, 0.88, 0.74)
    add_in_lane(
        "lane3", "train_hsv",
        "<b>Train HSV Calibration</b><br><font style='font-size:10px'>Sweep Bins (8x4x4, 12x6x6, 18x8x8)<br>&amp; 5 Hist Metrics -&gt; Pick Best</font>",
        act_blue_tint, 4.70, 4.06, 2.80, 0.96,
    )
    add_in_lane(
        "lane3", "val_norm",
        "<b>Val Score Normalization</b><br><font style='font-size:10px'>Fit z-score (mu, sigma) on Val<br>for Base (M1) &amp; Deep (M4/M5)</font>",
        act_blue_tint, 8.02, 4.06, 2.90, 0.96,
    )
    add_in_lane(
        "lane3", "val_alpha",
        "<b>Val Alpha Grid Search</b><br><font style='font-size:10px'>21 steps alpha in [0, 1]<br>Argmax Val mAP (M6, M7)</font>",
        act_blue_tint, 11.44, 4.06, 2.40, 0.96,
    )
    add_in_lane(
        "lane3", "art_fusion",
        "<i>&lt;&lt;artifact&gt;&gt; Frozen Calibration &amp; Fusion Spec</i><br><b>OutModel/cbir_artifacts/*.json</b><br><font style='font-size:10px'>Selected M1 + z-score (mu, sigma) + optimal alpha*</font>",
        art_style, 11.44, 2.94, 4.00, 0.78,
    )

    # --- SWIMLANE 4 NODES ---
    add_in_lane(
        "lane4", "test_index",
        "<b>Held-out Test Indexing</b><br><font style='font-size:10px'>NumPy Hist + FAISS IndexFlatIP<br>Exact Search (M1..M5b, M6, M7)</font>",
        act_slate, 2.40, 1.05, 2.40, 0.92,
    )
    add_in_lane("lane4", "fork4", "", bar_style, 5.20, 0.50, 0.13, 2.02)
    add_in_lane(
        "lane4", "ev_std",
        "<b>Standard Retrieval Metrics</b><br><font style='font-size:10px'>Top-1/5/10, P@5, R@5/10, mAP, 95% CI</font>",
        act_slate, 5.74, 1.80, 3.45, 0.68,
    )
    add_in_lane(
        "lane4", "ev_rob",
        "<b>Query-Side Robustness</b><br><font style='font-size:10px'>8 Perturbations vs Clean Index (Retention%)</font>",
        act_slate, 5.74, 1.07, 3.45, 0.68,
    )
    add_in_lane(
        "lane4", "ev_eff",
        "<b>Efficiency Profiling</b><br><font style='font-size:10px'>Extract ms, Query ms, RAM &amp; VRAM MB</font>",
        act_slate, 5.74, 0.34, 3.45, 0.68,
    )
    add_in_lane("lane4", "join4", "", bar_style, 9.65, 0.50, 0.13, 2.02)
    add_in_lane(
        "lane4", "export_viz",
        "<b>Export &amp; Visualize</b><br><font style='font-size:10px'>Generate CSVs, JSON,<br>Bar Charts &amp; Top-5 Grids</font>",
        act_teal, 10.20, 1.04, 2.30, 0.92,
    )
    add_in_lane(
        "lane4", "art_res",
        "<i>&lt;&lt;artifact&gt;&gt; Results</i><br><b>outputs/pilot | full</b><br><font style='font-size:10px'>experiment_report.json<br>*.csv, figures/*.png</font>",
        art_style, 12.92, 1.04, 2.05, 0.92,
    )
    add_in_lane(
        "lane4", "end_node", "",
        "ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#FFFFFF;strokeColor=#0F172A;strokeWidth=2;",
        15.29, 1.33, 0.34, 0.34,
    )
    add_vertex(
        "end_inner", "",
        "ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#0F172A;strokeColor=#0F172A;",
        7, 7, 20, 20, parent="end_node",
    )
    add_in_lane("lane4", "lbl_end", "End", "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontSize=10;fontColor=#334155;", 15.22, 1.04, 0.48, 0.24)

    # --- EDGES ---
    add_edge("e1", "start", "load_ds", style=edge_solid + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e2", "cache_ds", "load_ds", style=edge_dash + "exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
    add_edge("e3", "load_ds", "dec_dedup", style=edge_solid + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e4", "dec_dedup", "md5_dedup", value="[true]", style=edge_solid + "labelBackgroundColor=#F8FAFC;exitX=1;exitY=0.5;entryX=0;entryY=0.5;", label_y=-14)
    add_edge("e5", "md5_dedup", "dec_mode", style=edge_solid + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge(
        "e6", "dec_dedup", "dec_mode",
        value="[false: keep raw records]",
        style=edge_gray + "labelBackgroundColor=#F8FAFC;exitX=0.5;exitY=1;entryX=0;entryY=0.5;",
        points=[(629, 274), (1005, 274), (1005, 180)],
        label_y=12,
    )
    add_edge("e7", "dec_mode", "disjoint_split", value="[pilot / full]", style=edge_solid + "labelBackgroundColor=#F8FAFC;exitX=1;exitY=0.5;entryX=0;entryY=0.5;", label_y=-14)
    add_edge("e8", "disjoint_split", "art_splits", style=edge_solid + "strokeColor=#1E3A8A;exitX=1;exitY=0.5;entryX=0.87;entryY=0;", points=[(1516, 180)])

    # Lane 1 -> Lane 2
    add_edge(
        "e1_2", "art_splits", "fork2",
        style=edge_solid + "exitX=0.74;exitY=1;entryX=0;entryY=0.5;",
        points=[(1465, 352), (278, 352), (278, 484)],
    )
    add_edge("e2_hc_in", "fork2", "reg_hc", style=edge_solid + "strokeColor=#0F766E;exitX=1;exitY=0.23;entryX=0;entryY=0.5;")
    add_edge("e2_dp_in", "fork2", "reg_deep", style=edge_solid + "strokeColor=#1D4ED8;exitX=1;exitY=0.77;entryX=0;entryY=0.5;")
    add_edge("e2_m5_m5b", "m5", "m5b", style=edge_dash + "strokeColor=#1D4ED8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e2_hc_out", "reg_hc", "join2", style=edge_solid + "strokeColor=#0F766E;exitX=1;exitY=0.5;entryX=0;entryY=0.23;")
    add_edge("e2_dp_out", "reg_deep", "join2", style=edge_solid + "strokeColor=#1D4ED8;exitX=1;exitY=0.5;entryX=0;entryY=0.77;")

    # Lane 2 -> Lane 3
    add_edge(
        "e2_3", "join2", "dec_hsv",
        style=edge_solid + "exitX=0.5;exitY=1;entryX=0.5;entryY=0;",
        points=[(1393, 615), (282, 615)],
    )
    add_edge("e3_1", "dec_hsv", "train_hsv", value="[M1/M2 on Train]", style=edge_solid + "labelBackgroundColor=#F8FAFC;strokeColor=#1D4ED8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;", label_y=-14)
    add_edge(
        "e3_bypass", "dec_hsv", "val_norm",
        value="[M3 LBP, frozen M4/M5: skip Train -&gt; Val scores &amp; direct Test]",
        style=edge_gray + "labelBackgroundColor=#F8FAFC;exitX=0.5;exitY=1;entryX=0.5;entryY=1;",
        points=[(282, 804), (947, 804)],
        label_y=12,
    )
    add_edge("e3_2", "train_hsv", "val_norm", style=edge_solid + "strokeColor=#1D4ED8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e3_3", "val_norm", "val_alpha", style=edge_solid + "strokeColor=#1D4ED8;exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e3_art", "val_alpha", "art_fusion", style=edge_dash + "exitX=1;exitY=0.5;entryX=0.80;entryY=0;", points=[(1465, 686)])

    # Lane 3 -> Lane 4
    add_edge(
        "e3_4", "art_fusion", "test_index",
        style=edge_solid + "exitX=0.5;exitY=1;entryX=0.48;entryY=0;",
        points=[(1344, 879), (355, 879)],
    )
    add_edge("e4_1", "test_index", "fork4", style=edge_solid + "strokeColor=#334155;exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e4_s_in", "fork4", "ev_std", style=edge_solid + "strokeColor=#334155;exitX=1;exitY=0.18;entryX=0;entryY=0.5;")
    add_edge("e4_r_in", "fork4", "ev_rob", style=edge_solid + "strokeColor=#334155;exitX=1;exitY=0.50;entryX=0;entryY=0.5;")
    add_edge("e4_e_in", "fork4", "ev_eff", style=edge_solid + "strokeColor=#334155;exitX=1;exitY=0.82;entryX=0;entryY=0.5;")
    add_edge("e4_s_out", "ev_std", "join4", style=edge_solid + "strokeColor=#334155;exitX=1;exitY=0.5;entryX=0;entryY=0.18;")
    add_edge("e4_r_out", "ev_rob", "join4", style=edge_solid + "strokeColor=#334155;exitX=1;exitY=0.5;entryX=0;entryY=0.50;")
    add_edge("e4_e_out", "ev_eff", "join4", style=edge_solid + "strokeColor=#334155;exitX=1;exitY=0.5;entryX=0;entryY=0.82;")
    add_edge("e4_exp", "join4", "export_viz", style=edge_solid + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e4_res", "export_viz", "art_res", style=edge_dash + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    add_edge("e4_end", "art_res", "end_node", style=edge_solid + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")

    output_drawio.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(mxfile, space="  ")
    tree = ET.ElementTree(mxfile)
    tree.write(str(output_drawio), encoding="utf-8", xml_declaration=True)
    return output_drawio


def generate_cbir_plantuml(output_puml: Path) -> Path:
    """Export clean PlantUML (.puml) Activity Diagram with swimlanes."""
    puml = """@startuml cbir_pipeline_uml
title act CBIR Experimental Pipeline (Handcrafted HSV/LBP vs Frozen CLIP/DINOv2 & Late Fusion)
skinparam backgroundColor #FFFFFF
skinparam shadowing false
skinparam ActivityBorderColor #1E3A8A
skinparam ActivityBackgroundColor #FFFFFF
skinparam PartitionBorderColor #64748B
skinparam PartitionBackgroundColor #F8FAFC
skinparam ArrowColor #0F172A

|1. Data Ingestion & Disjoint Splitting|
start
:Load Datasets & Config
YAML + .env HF Token
4 Benchmarks (HF + Tar);
note right
  <<datastore>> Local Cache
  A:\\System_libSave
  huggingface/ & kth_tips2b/
end note

if (deduplicate_exact == true?) then ([true])
  :MD5 Exact Dedup
  Clean RGB -> MD5 Hash
  Drop Duplicate Images;
else ([false])
endif

:Disjoint Identity Split (RUN_MODE: pilot | full)
>=4 imgs/ID; seed=42
50% Train | 25% Val | 25% Test
Per-Split 30% Query / 70% Gallery;

|2. Parallel Feature Extraction|
fork
  :Handcrafted Extractors (CPU)
  * M1: HSV Global (256x256, 18x8x8 -> 1,152-D L1)
  * M2: HSV Spatial 2x2 (4 grid cells -> 4,608-D L1)
  * M3: Uniform LBP (Gray, P=16, R=2 -> 18-D L1);
fork again
  :Frozen Vision Foundation Models (GPU, no fine-tuning)
  * M4: CLIP ViT-B/32 (512-D L2-norm)
  * M5: DINOv2 ViT-B/14 CLS (768-D L2-norm)
  * M5b: DINOv2 MeanPatch (<<ablation>> shared backbone, 768-D L2);
end fork

|3. Calibration & Fusion Tuning|
if (Feature family?) then ([M1 / M2 HSV])
  :Train HSV Calibration
  Sweep Bins (8x4x4, 12x6x6, 18x8x8)
  & 5 Hist Metrics -> Select Best;
else ([M3 LBP, frozen M4 CLIP & M5 DINOv2])
  :Skip Train Calibration
  (Frozen models proceed to Val & direct Test);
endif

:Val Score Normalization
Fit z-score (mu, sigma) strictly on Val
for Base (M1) & Deep (M4/M5);

:Val Alpha Grid Search
21 steps alpha in [0.00, 1.00]
Argmax Val mAP (M6, M7);
note right
  <<artifact>> Frozen Calibration & Fusion Spec
  A:\\System_libSave\\OutModel\\cbir_artifacts\\*.json
end note

|4. Frozen Evaluation, Robustness & Export|
:Held-out Test Indexing
NumPy Hist + FAISS IndexFlatIP
Exact Search (M1..M5b, M6, M7);

fork
  :Standard Retrieval Metrics
  Top-1/5/10, P@5, R@5/10, mAP, 95% CI;
fork again
  :Query-Side Robustness
  8 Perturbations vs Clean Index (Retention%);
fork again
  :Efficiency Profiling
  Extract ms, Query ms, RAM & VRAM MB;
end fork

:Export & Visualize
CSV, experiment_report.json, figures/*.png;
stop
@enduml
"""
    output_puml.parent.mkdir(parents=True, exist_ok=True)
    output_puml.write_text(puml, encoding="utf-8")
    return output_puml


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    diag_dir = root / "outputs" / "diagrams"
    png_path = diag_dir / "cbir_pipeline_uml.png"
    svg_path = diag_dir / "cbir_pipeline_uml.svg"
    drawio_path = diag_dir / "cbir_pipeline_uml.drawio"
    puml_path = diag_dir / "cbir_pipeline_uml.puml"
    generate_cbir_uml_diagram(png_path, svg_path)
    generate_cbir_drawio(drawio_path)
    generate_cbir_plantuml(puml_path)
    print(
        f"Generated UML diagrams:\n- {png_path}\n- {svg_path}\n- {drawio_path}\n- {puml_path}"
    )

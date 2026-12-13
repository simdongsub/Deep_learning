"""HH-06: model architecture figure and parameter tables generated from model.py.

Run from the repository root:
    python docs/hh06/make_figures.py
Outputs (next to this file): model_architecture.png/.svg, model_tables.md
"""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model import MODELS, build_model, parameter_count  # noqa: E402

OUT = Path(__file__).resolve().parent
W = "F3"  # Ablation base model selected in HS-03 (ablation_plan.csv)
INK, MUTED, LINE = "#1f2328", "#57606a", "#8c959f"
STAGE, PROJ, FUSE, HEAD = "#dbe9f6", "#e8f3e1", "#fbeacc", "#eee3f5"


def size(module):
    return sum(p.numel() for p in module.parameters()) if module is not None else 0


def flops(model):
    from fvcore.nn import FlopCountAnalysis

    analysis = FlopCountAnalysis(model.eval(), torch.zeros(1, 3, 32, 32))
    analysis.unsupported_ops_warnings(False)
    analysis.uncalled_modules_warnings(False)
    return int(analysis.total())


def breakdown(name, **options):
    model = build_model(name, **options)
    extra = size(getattr(model, "fusion", None)) + size(getattr(model, "extra", None))
    return dict(model=model, backbone=size(model.backbone), project=size(model.project),
                extra=extra, head=size(model.classifier), total=parameter_count(model))


def box(ax, x, y, w, h, text, color, size_pt=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor=LINE, linewidth=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size_pt,
            color=INK, fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, start, end, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                 color=MUTED, linewidth=1,
                                 linestyle=(0, (3, 2)) if dashed else "solid"))


def figure(rows):
    fig, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.2, 5.95, "ResNet-20 (Option A) backbone with latent-vector fusion heads",
            fontsize=12, fontweight="bold", color=INK, va="top")

    # Backbone row
    y, h = 4.3, 0.95
    box(ax, 0.2, y, 1.15, h, "Input\n3×32×32", "#f6f8fa")
    box(ax, 1.65, y, 1.25, h, "Stem\n3×3 conv 16\nBN, ReLU", STAGE)
    stages = [("S1", "16×32×32", "3 blocks"), ("S2", "32×16×16", "3 blocks, /2"),
              ("S3", "64×8×8", "3 blocks, /2")]
    xs = [3.2, 4.85, 6.5]
    for x, (label, shape, note) in zip(xs, stages):
        box(ax, x, y, 1.4, h, f"{label}\n{shape}\n{note}", STAGE)
    arrow(ax, (1.35, y + h / 2), (1.65, y + h / 2))
    arrow(ax, (2.9, y + h / 2), (3.2, y + h / 2))
    arrow(ax, (4.6, y + h / 2), (4.85, y + h / 2))
    arrow(ax, (6.25, y + h / 2), (6.5, y + h / 2))

    # GAP and projection row
    py, ph = 2.35, 0.95
    vectors = [("GAP → 16\nLinear 16→64", PROJ), ("GAP → 32\nLinear 32→64", PROJ),
               ("GAP → 64\nidentity", PROJ)]
    for x, (text, color) in zip(xs, vectors):
        box(ax, x, py, 1.4, ph, text, color, 8.5)
        arrow(ax, (x + 0.7, y), (x + 0.7, py + ph), dashed=x != xs[-1])
    ax.text(0.2, 3.75, "Option A shortcut on /2:\nstride-2 subsample + zero\nchannel padding (no 1×1 conv)\n\n"
            "Dashed paths: F1–F4 only\n(B0, B0+ use S3 only)\n\n"
            "Ablation options\n· stages: S3 / S2+S3 / S1+S3\n· pad: zero-pad to 64,\n  no Linear\n"
            "· detach: no gradient from\n  S1/S2 vectors to backbone\n· uniform: F3 with α = 1/3",
            fontsize=8, color=MUTED, va="top", linespacing=1.35)

    # Fusion and head
    box(ax, 3.2, 0.35, 4.7, 1.0, "Fusion  z = f(p₁, p₂, p₃) ∈ ℝ⁶⁴", FUSE, 10, True)
    for x in xs:
        arrow(ax, (x + 0.7, py), (min(max(x + 0.7, 3.5), 7.6), 1.35))
    box(ax, 8.25, 0.35, 1.2, 1.0, "FC\n64→10\nlogits", HEAD)
    arrow(ax, (7.9, 0.85), (8.25, 0.85))

    # Variant panel
    px = 9.75
    ax.text(px, 5.55, "Fusion variants (params)", fontsize=10, fontweight="bold", color=INK)
    lines = {
        "B0": "z = p₃",
        "B0+": "z = p₃ + FC(ReLU(FC(p₃)))  64→120→64",
        "F1": "z = p₁ + p₂ + p₃",
        "F2": "z = W[p₁; p₂; p₃]  192→64",
        "F3": "z = Σ αₛ pₛ,  α = softmax(w), 3 scalars",
        "F4": "z = Σ gₛ ⊙ pₛ,  g = softmax over stages of\n       MLP(pₛ) 64→16→64 (shared), (N,S,64)",
    }
    yy = 5.15
    for name in MODELS:
        if name == W:
            ax.add_patch(FancyBboxPatch((px - 0.1, yy - 0.27), 5.25, 0.34,
                                        boxstyle="round,pad=0.02,rounding_size=0.06",
                                        facecolor=FUSE, edgecolor="none", zorder=0))
        ax.text(px, yy, name, fontsize=9, fontweight="bold", color=INK, va="top")
        ax.text(px + 0.55, yy, lines[name], fontsize=8.5, color=INK, va="top")
        ax.text(14.85, yy, f"{rows[name]['total']:,}", fontsize=8.5, color=MUTED,
                va="top", ha="right")
        yy -= 0.78 if name == "F4" else 0.5
    ax.text(px, yy - 0.2, "B0+ is the capacity control matched\nto F2 (difference: "
            f"{rows['F2']['total'] - rows['B0+']['total']} params).\n"
            f"Highlighted: W = {W}, the ablation base model.",
            fontsize=8, color=MUTED, va="top")

    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"model_architecture.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)


def tables(rows):
    combine = {"B0": ("S3", "마지막 층만 사용"), "B0+": ("S3", "잔차 FC 64→120→64 (F2 용량 통제)"),
               "F1": ("S1+S2+S3", "합"), "F2": ("S1+S2+S3", "Concat 192→64 FC"),
               "F3": ("S1+S2+S3", "Stage softmax 가중합 (스칼라 3개)"),
               "F4": ("S1+S2+S3", "입력별 채널 게이트, Stage 축 softmax")}
    base = rows["B0"]["total"]
    out = ["# HH-06 모델 구조와 파라미터 표", "",
           "`python docs/hh06/make_figures.py`로 `model.py`에서 직접 계산했다. "
           "FLOPs는 fvcore, 입력 1×3×32×32, FMA=1 기준이며 `evaluate.py --flops`와 같은 방식이다 "
           "(add·mean·pad 등 미지원 연산 제외).", "",
           "![model architecture](model_architecture.png)", "",
           "## 1. 백본 (공통)", "",
           "| 구간 | 출력 | 구성 | 파라미터 |", "|---|---|---|---:|"]
    backbone = build_model("B0").backbone
    out.append(f"| Stem | 16×32×32 | 3×3 conv 16, BN, ReLU | {size(backbone.stem):,} |")
    for index, (shape, note) in enumerate([("16×32×32", "BasicBlock×3"),
                                           ("32×16×16", "BasicBlock×3, 첫 블록 stride 2"),
                                           ("64×8×8", "BasicBlock×3, 첫 블록 stride 2")]):
        out.append(f"| S{index + 1} | {shape} | {note} | {size(backbone.stages[index]):,} |")
    out += [f"| 합계 | | Option A shortcut (1×1 conv 없음) | {size(backbone):,} |", "",
            "## 2. 비교 모델 (기본 설정)", "",
            "| 모델 | 사용 Stage | 결합 | 백본 | 사영 | 결합/추가 | 분류기 | 총 파라미터 | B0 대비 | FLOPs |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        r = rows[name]
        stage, how = combine[name]
        out.append(f"| {name} | {stage} | {how} | {r['backbone']:,} | {r['project']:,} | "
                   f"{r['extra']:,} | {r['head']:,} | **{r['total']:,}** | "
                   f"+{r['total'] - base:,} | {r['flops']:,} |")
    out += ["", f"B0+와 F2의 차이는 {rows['F2']['total'] - rows['B0+']['total']}개이다. "
            "B0+는 가장 큰 F2에 맞춘 단일 통제군이다.", "",
            f"## 3. Ablation 설정 (W = {W})", "",
            f"W는 HS-03에서 10% 핵심 결과(seed 0·1·2 최고 검증 정확도 평균)로 정한 {W}이다. "
            f"모든 변형은 10%, LR 0.2, 100 Epoch, seed 0·1·2이며 같은 seed의 `core_{W}_r10_s*_lr0.2`와 비교한다.", "",
            "| 변형 | 실행 ID | 변경 내용 (train.py 옵션) | 담당 | 파라미터 | 기준 대비 |",
            "|---|---|---|---|---:|---:|"]
    variants = [("기준", f"core_{W}_r10_s{{0,1,2}}_lr0.2", "S1+S2+S3, linear 사영", "-", {}),
                ("s3", f"abl_s3_{W}_r10_s{{0,1,2}}_lr0.2", "S3만 (`--stages 3`)", "동섭", {"stages": (3,)}),
                ("s23", f"abl_s23_{W}_r10_s{{0,1,2}}_lr0.2", "S2+S3 (`--stages 2 3`)", "동섭", {"stages": (2, 3)}),
                ("s13", f"abl_s13_{W}_r10_s{{0,1,2}}_lr0.2", "S1+S3 (`--stages 1 3`)", "환호", {"stages": (1, 3)}),
                ("pad", f"abl_pad_{W}_r10_s{{0,1,2}}_lr0.2", "사영 대신 0 패딩 (`--projection pad`)", "환호",
                 {"projection": "pad"}),
                ("detach", f"abl_detach_{W}_r10_s{{0,1,2}}_lr0.2", "S1/S2 벡터 stop-gradient (`--stop-gradient`)",
                 "현성", {"stop_gradient": True}),
                ("uniform", f"abl_uniform_{W}_r10_s{{0,1,2}}_lr0.2", "F3의 α를 1/3로 고정 (`--uniform`)", "현성",
                 {"uniform": True})]
    reference = parameter_count(build_model(W))
    for label, run_id, change, owner, options in variants:
        count = parameter_count(build_model(W, **options))
        out.append(f"| {label} | `{run_id}` | {change} | {owner} | {count:,} | {count - reference:+,} |")
    out += ["", "detach는 파라미터 수가 같고 S1/S2에서 백본으로 가는 직접 gradient만 끊는다. "
            "uniform은 학습되는 α 스칼라 3개만 빠진다."]
    (OUT / "model_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(1)
    rows = {}
    for name in MODELS:
        rows[name] = breakdown(name)
        rows[name]["flops"] = flops(rows[name].pop("model"))
    figure(rows)
    tables(rows)
    print("wrote", *(OUT / f for f in ("model_architecture.png", "model_architecture.svg", "model_tables.md")))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the bilingual OmniTP concurrency charts from the measured summary CSV."""

import argparse
import csv
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / "docs"
DEFAULT_MATRIX = DOCS / "benchmarks/v010-conc-matrix.csv"
OUT = DOCS / "media/omnitp"
WIDTH, HEIGHT = 960, 776
LEFT, BAR_X, BAR_W, VALUE_X, RIGHT = 40, 228, 416, 798, 916
COLORS = ("#54e2a5", "#75baff")
FG, MUTED = "#edf4fb", "#b5c5d5"
BATCHES = (1, 2, 4, 8, 16)
TRANSPORTS = ("NVLink", "HostRing")
QWEN = "Qwen4-35B-A3B"
FLASH = "Qwen3.8-Flash-Next"

METHOD = (
    "单路取引擎自报时间；多路 Decode 取全重叠窗口，Prefill 取总输入 ÷ 全部入场耗时；1K = 1,024 tokens；HostRing 同机未拆桥禁用 P2P。",
    "Single: engine timing. Multi: full-overlap decode, total prompt ÷ admit time. 1K = 1,024 tokens. HostRing: same PC and bridge, P2P off.",
)


@dataclass(frozen=True)
class Series:
    key: str
    stem: str
    model: str
    quant: str
    label: str
    decode_step: int
    decode_ticks: int
    prefill_step: int
    prefill_ticks: int
    footnote: tuple[str, str]

    @property
    def prompt_k(self):
        return 8 if self.model == QWEN else 4

    @property
    def pool_k(self):
        return 512 if self.model == QWEN else 128


SERIES = (
    Series("q4", "qwen4-q4", QWEN, "UD-IQ4_XS", "Q4 (UD-IQ4_XS)", 160, 4, 1050, 4, (
        "100% 路由专家常驻显存（FNX_ARENA=0），每卡余 1,754–5,160 MiB；PLE（逐层嵌入）表驻留主机内存。",
        "100% of routed experts in VRAM (FNX_ARENA=0); 1,754–5,160 MiB free per GPU. The per-layer embedding (PLE) table stays in host RAM.",
    )),
    Series("q6", "qwen4-q6", QWEN, "UD-Q6_K_XL", "Q6 (UD-Q6_K_XL)", 150, 4, 1000, 4, (
        "100% 路由专家常驻显存（512K 动态池，全程 0 次借位），每卡余 1,870–1,960 MiB；PLE（逐层嵌入）表驻留主机内存。",
        "100% of routed experts in VRAM (512K dynamic pool, 0 lends); 1,870–1,960 MiB free per GPU. The per-layer embedding (PLE) table stays in host RAM.",
    )),
    Series("q8", "qwen4-q8", QWEN, "Q8_0", "Q8_0", 110, 4, 1000, 4, (
        "86.9%–91.3% 路由专家驻显存（其余原 Q8_0 驻内存）；8/16 路触发 3/8 次借位，聚合 Decode 在 8 路达峰。",
        "86.9%–91.3% of routed experts in VRAM; the rest in RAM at original Q8_0. 8/16 requests saw 3/8 lends; total decode peaks at 8.",
    )),
    Series("fnx", "flash-next-q2", FLASH, "Q2_0", "Q2_0", 100, 4, 550, 4, (
        "88.8%–90.5% 路由专家驻显存（外置 MTP）；4/8/16 路触发 0–6 次借位，每卡余 274–394 MiB。",
        "88.8%–90.5% of routed experts in VRAM (external MTP). 4/8/16 requests saw 0–6 lends; 274–394 MiB free per GPU.",
    )),
    Series("fnx-iq3", "flash-next-iq3", FLASH, "IQ3_XXS", "IQ3_XXS", 100, 3, 300, 4, (
        "70.0%–74.6% 路由专家驻显存（外置 MTP）；8/16 路触发 2/5 次借位，每卡余 272–392 MiB。",
        "70.0%–74.6% of routed experts in VRAM (external MTP). 8/16 requests saw 2/5 lends; 272–392 MiB free per GPU.",
    )),
    Series("fnx-q4", "flash-next-q4", FLASH, "UD-Q4_K_XL", "Q4 (UD-Q4_K_XL)", 25, 4, 50, 5, (
        "37.8%–40.4% 路由专家驻显存（其余原量化从内存读回，外置 MTP）；聚合 Decode 在 8 路达峰，系统最低余内存 14.04 GiB。",
        "37.8%–40.4% of routed experts in VRAM; the rest loaded from RAM at original quantization. External MTP; decode peaks at 8. Min free RAM: 14.04 GiB.",
    )),
)


def read_matrix(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    # Accept older measured summaries passed explicitly on the command line.
    for public, original in (("active_tokens", "total_active_input"), ("decode_agg_tok_s", "steady_agg_tok_s")):
        if public not in (reader.fieldnames or ()):
            for row in rows:
                row[public] = row[original]
    matrix = {(row["matrix"], int(row["batch"]), row["transport"]): row for row in rows}
    expected = {(series.key, batch, transport) for series in SERIES for batch in BATCHES for transport in TRANSPORTS}
    if len(rows) != len(expected) or matrix.keys() != expected:
        raise ValueError("Expected exactly one record per series, concurrency and transport.")
    for series in SERIES:
        for batch in BATCHES:
            for transport in TRANSPORTS:
                row = matrix[series.key, batch, transport]
                prompt = series.prompt_k * 1024
                conditions = {
                    "model": series.model, "quant": series.quant, "status": "ok",
                    "prompt_len": str(prompt), "active_tokens": str(batch * prompt),
                    "max_new": "256", "max_context": str(series.pool_k * 1024),
                    "draft": "mtp", "spec": "4", "reused": "0", "kv_pauses": "0",
                    "steady_source": "single_slot_decode" if batch == 1 else "full_overlap_window",
                }
                if any(row[key] != value for key, value in conditions.items()):
                    raise ValueError(f'Unexpected test conditions for {row["case"]}.')
                for key in ("prefill_tok_s", "decode_agg_tok_s"):
                    if Decimal(row[key]) <= 0:
                        raise ValueError(f'Missing or invalid {key} for {row["case"]}.')
    return matrix


def one_decimal(value):
    return f'{Decimal(value).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP):,.1f}'


def residency(series, matrix, zh):
    values = [Decimal(row["resident_pct"]) for (key, _, _), row in matrix.items() if key == series.key]
    if min(values) == 100:
        return "100% 路由专家驻显存" if zh else "100% of routed experts in VRAM"
    interval = f"{one_decimal(min(values))}%–{one_decimal(max(values))}%"
    if zh:
        return f"{interval} 路由专家驻显存"
    return f"{interval} of routed experts in VRAM"


class Chart:
    def __init__(self, lang, title, subtitle, setup, height=HEIGHT):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" xml:lang="{lang}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(subtitle)}. {escape(setup)}</desc>',
            '<style>text{font-family:"Segoe UI","Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;'
            'font-variant-numeric:tabular-nums}</style>',
        ]
        self.rect(0, 0, WIDTH, height, "#101820", 16)
        self.text(LEFT, 49, title, 31, weight=700)
        self.text(LEFT, 76, subtitle, 15, MUTED)
        self.text(LEFT, 99, setup, 13, MUTED)

    def text(self, x, y, value, size, color=FG, weight=400, anchor="start", metric=None):
        data = f' data-metric="{metric}"' if metric else ""
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{data}>{escape(value)}</text>'
        )

    def rect(self, x, y, width, height, color, radius=0, kind=None):
        data = f' data-kind="{kind}"' if kind else ""
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" '
            f'fill="{color}" rx="{radius}"{data}/>'
        )

    def line(self, x1, y1, x2, y2, color, dash=False):
        dashes = ' stroke-dasharray="3 4"' if dash else ""
        self.parts.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}"{dashes}/>')

    def panel(self, zh, series, matrix, y, prefill):
        input_label = "并发 × 每路 (总输入)" if zh else "Batch × Prompt (Total)"
        if prefill:
            heading = "Prefill 预填充速度（tok/s）" if zh else "Prefill Throughput (tok/s)"
            note = "总输入 ÷ 全入场耗时" if zh else "Total prompt ÷ admit time"
            labels = (input_label, "有效预填充 (tok/s)", "相对 NVLink") if zh else (
                input_label, "Prefill (tok/s)", "vs NVLink")
            step, ticks = series.prefill_step, series.prefill_ticks
            metric = data_metric = "prefill_tok_s"
        else:
            heading = "Decode 生成速度（tok/s）" if zh else "Decode Throughput (tok/s)"
            note = "全重叠窗口" if zh else "Full-overlap window"
            labels = (input_label, "聚合解码 (tok/s)", "每路平均") if zh else (
                input_label, "Aggregate (tok/s)", "Per-req")
            step, ticks = series.decode_step, series.decode_ticks
            metric = "decode_agg_tok_s"
            data_metric = "steady_agg_tok_s"

        scale = step * ticks
        scale_note = "本图刻度" if zh else "Panel scale"
        self.rect(24, y, WIDTH - 48, 286, "#17232e", 11)
        self.text(LEFT, y + 29, heading, 20, weight=700)
        self.text(RIGHT, y + 27, f"{note} · {scale_note} 0–{scale:,}", 13, MUTED, anchor="end")
        self.line(LEFT, y + 41, RIGHT, y + 41, "#344756")
        for x, label, anchor in zip((LEFT, VALUE_X, RIGHT), labels, ("start", "end", "end")):
            self.text(x, y + 65, label, 13, MUTED, weight=600, anchor=anchor)
        for tick in range(ticks + 1):
            x = BAR_X + BAR_W * tick / ticks
            label = f"{step * tick:,}"
            self.text(x, y + 65, label, 12, MUTED, anchor="middle")
            self.line(x, y + 75, x, y + 264, "#465d70", dash=True)
            self.text(x, y + 281, label, 12, MUTED, anchor="middle")

        for index, batch in enumerate(BATCHES):
            center = y + 95 + 39 * index
            self.parts.append(f'<g data-batch="{batch}">')
            prompt = series.prompt_k
            total = batch * prompt
            label = f"{batch} × {prompt}K (共 {total}K)" if zh else f"{batch}×{prompt}K ({total}K)"
            self.text(LEFT, center + 5, label, 16, weight=600)
            ref = Decimal(matrix[series.key, batch, "NVLink"][metric])
            for offset, color, transport in zip((-9.5, 9.5), COLORS, TRANSPORTS):
                row = matrix[series.key, batch, transport]
                speed = Decimal(row[metric])
                if speed > scale:
                    raise ValueError(f'{row["case"]} exceeds its chart scale.')
                if prefill and transport == "NVLink":
                    side = "基准" if zh else "ref"
                elif prefill:
                    delta = ((speed / ref - 1) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                    side = f"{delta:+.1f}%"
                else:
                    side = one_decimal(speed / batch)
                self.parts.append(f'<g data-transport="{transport}">')
                self.rect(BAR_X, center + offset - 4, BAR_W * float(speed) / scale, 8, color, 4, kind="bar")
                self.text(VALUE_X, center + offset + 5, one_decimal(speed), 14, color, 700, "end", data_metric)
                self.text(RIGHT, center + offset + 5, side, 13, color, 600, "end",
                          "vs_nvlink" if prefill else "per_slot_tok_s")
                self.parts.append("</g>")
            self.parts.append("</g>")
            if index < len(BATCHES) - 1:
                self.line(LEFT, center + 19.5, BAR_X - 16, center + 19.5, "#344756")
                self.line(BAR_X + BAR_W + 16, center + 19.5, RIGHT, center + 19.5, "#344756")


def render(series, matrix, lang):
    zh = lang == "zh"
    prompt, pool = series.prompt_k, series.pool_k
    experts = residency(series, matrix, zh)
    setup = (
        f"{pool}K 上下文池 · 每路 {prompt}K 输入 → 256 输出 · 前缀复用 0 · KV 暂停 0 · {experts}" if zh else
        f"{pool}K pool · {prompt}K in → 256 out per request · 0 prefix reuses · 0 KV pauses · {experts}"
    )
    chart = Chart(lang, f"{series.model} · {series.label}",
                  "OmniTP v0.1.0 · 2 × RTX 2080 Ti 22GB · Windows 11 · INT8 KV · MTP (--spec 4)", setup)
    legends = (
        ("有 NVLink（P2P ON）", "禁用 NVLink · HostRing (P2P OFF)") if zh else
        ("With NVLink (P2P ON)", "NVLink Disabled · HostRing (P2P OFF)")
    )
    for x, color, label in zip((LEFT, 246), COLORS, legends):
        chart.rect(x, 118, 18, 8, color, 4, kind="legend")
        chart.text(x + 26, 126, label, 14, weight=600)
    chart.panel(zh, series, matrix, 145, prefill=False)
    chart.panel(zh, series, matrix, 439, prefill=True)
    locale = 0 if zh else 1
    chart.text(LEFT, 742, METHOD[locale], 12, MUTED)
    chart.text(LEFT, 760, series.footnote[locale], 12, MUTED)
    return "\n".join((*chart.parts, "</svg>", ""))


def render_v020_qwen4(lang):
    """Pair only measurements with identical quantization, input and draft mode."""
    zh = lang == "zh"
    with (DOCS / "benchmarks/v020-matrix.csv").open(encoding="utf-8") as source:
        rows = {row["name"]: row for row in csv.DictReader(source)}
    title = "Qwen4-35B · MTP · " + ("并发解码" if zh else "Concurrent decoding")
    subtitle = "OmniTP v0.2.0   /   Windows 11   /   2 × RTX 2080 Ti 22GB   /   CUDA 13.5"
    setup = ("顺序接入 · 每路生成 256 词元 · 仅计全重叠窗口" if zh else
             "Sequential admission · 256 tokens per request · full overlap only")
    chart = Chart(lang, title, subtitle, setup)
    chart.text(LEFT, 143, "量化 · 路数 × 输入" if zh else "Quant · requests × input", 14, MUTED)
    chart.text(755, 143, "总速 / 单路 (tok/s)" if zh else "Total / request (tok/s)", 14, MUTED)
    groups = ("IQ4_4x8K", "IQ4_8x4K", "IQ4_16x4K", "Q8_4x4K", "Q8_8x4K")
    for index, group in enumerate(groups):
        quant, size = group.split("_")
        top = 160 + index * 110
        chart.line(LEFT, top, RIGHT, top, "#31414e")
        chart.text(LEFT, top + 59, quant + " · " + size.replace("x", "×"), 19, weight=600)
        for lane, (transport, color) in enumerate(zip(TRANSPORTS, COLORS)):
            row = rows[f"{quant}_{transport.lower()}_{size}_mtp"]
            total, each = float(row["decode"]), float(row["each"])
            y = top + 34 + lane * 39
            chart.text(211, y + 5, transport, 15, color)
            chart.rect(300, y - 9, 425, 18, "#22313e", 4)
            chart.rect(300, y - 9, 425 * total / 650, 18, color, 4)
            chart.text(RIGHT, y + 6, f"{total:.2f} / {each:.2f}", 18, weight=600, anchor="end")
    chart.text(LEFT, 746, "IQ4 = UD-IQ4_XS   ·   Q8 = Q8_0   ·   " +
               ("条长表示总吞吐，单路均速为总吞吐除以路数。" if zh else
                "Bar length shows total throughput. Per-request speed is the total divided by concurrency."), 14, MUTED)
    return "\n".join((*chart.parts, "</svg>", ""))


def render_v020_compare(lang):
    """Use the same decode-selected run for both columns."""
    zh = lang == "zh"
    with (DOCS / "benchmarks/v020-framework-compare.csv").open(encoding="utf-8") as source:
        rows = {row["case"]: row for row in csv.DictReader(source)}
    groups = ("IQ4_1x8K", "IQ4_4x8K", "IQ4_8x4K", "Q8_8x4K",
              "Q2_16x4K", "IQ3_4x4K", "XL_1x16K")
    engines = (
        ("omnitp", "OmniTP v0.2.0", COLORS[0]),
        ("strata_peak", "Strata v0.2.37 " + ("调优峰值" if zh else "tuned peak"), COLORS[1]),
        ("llama", "llama.cpp v1.2.0", "#ffbd72"),
    )
    title = "同机三框架巅峰对比" if zh else "Same-PC peak comparison"
    subtitle = "2 × RTX 2080 Ti 22GB   /   Windows 11   /   CUDA 13.5   /   tok/s"
    setup = ("按解码总速选取整次测量 · 前两家顺序接入，可用投机解码 · llama.cpp 同时接入，自回归解码" if zh else
             "Best total decode run · Sequential admission with optional drafts vs. simultaneous autoregressive llama.cpp")
    chart = Chart(lang, title, subtitle, setup, height=1014)
    for x, (_, name, color) in zip((LEFT, 320, 666), engines):
        chart.rect(x, 126, 17, 12, color, 3)
        chart.text(x + 26, 138, name, 17, color, 600)
    chart.text(LEFT, 179, "量化 · 并发 × 输入" if zh else "Quant · batch × input", 14, MUTED)
    chart.text(216, 179, "预填充" if zh else "Prefill", 16, weight=600)
    chart.text(548, 179, "解码总速 / 单路均速" if zh else "Decode total / per request", 16, weight=600)
    for index, group in enumerate(groups):
        row = rows[group]
        top = 194 + index * 110
        chart.line(LEFT, top, RIGHT, top, "#31414e")
        chart.text(LEFT, top + 62, group.replace("_", " · ").replace("x", "×"), 18, weight=600)
        for lane, (key, _, color) in enumerate(engines):
            y = top + 26 + 29 * lane
            prefill = float(row[key + "_prefill"])
            total = float(row[key + "_decode"])
            each = float(row[key + "_each"])
            for x, width, fraction in ((216, 214, prefill / 4500), (548, 210, total / 550)):
                chart.rect(x, y - 7, width, 14, "#22313e", 3)
                chart.rect(x, y - 7, width * fraction, 14, color, 3)
            chart.text(515, y + 5, f"{prefill:.2f}", 16, anchor="end")
            chart.text(RIGHT, y + 5, f"{total:.2f} / {each:.2f}", 16, anchor="end")
    chart.text(LEFT, 990, "IQ4 = UD-IQ4_XS   ·   Q8 = Q8_0   ·   Q2 = Q2_0   ·   IQ3 = IQ3_XXS   ·   XL = UD-Q4_K_XL", 14, MUTED)
    return "\n".join((*chart.parts, "</svg>", ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_csv", nargs="?", type=Path, default=DEFAULT_MATRIX,
                        help="Override the repository's measured concurrency CSV")
    args = parser.parse_args()
    matrix = read_matrix(args.summary_csv)
    for lang in ("zh", "en"):
        path = OUT / f"v020-framework-compare-{lang}.svg"
        path.write_text(render_v020_compare(lang), encoding="utf-8", newline="\n")
        path = OUT / f"v020-qwen4-{lang}.svg"
        path.write_text(render_v020_qwen4(lang), encoding="utf-8", newline="\n")
    for series in SERIES:
        for lang in ("zh", "en"):
            path = OUT / f"{series.stem}-conc-{lang}.svg"
            path.write_text(render(series, matrix, lang), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

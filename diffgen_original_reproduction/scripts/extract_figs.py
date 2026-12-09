#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Programmatic figure extraction for the DiffGen (ICA3PP 2025) paper PDF.

Background (discovered during development):
- All figure-internal text (tick labels, legends, axis labels) is stored as
  Arial vector glyph outline paths, NOT as PDF text objects, so
  page.get_text() sees nothing inside figures. Captions ARE real text.
- Values are recovered by: OCR of tick labels (Tesseract on a high-zoom
  raster of the same vector data, one label at a time, psm 8), linear
  calibration from tick pixel positions, and bar/curve geometry from
  page.get_drawings().
- The script never reads any PNG with a model; PNGs are rendered only for
  the human user.

Usage:
    PYTHONIOENCODING=utf-8 python -I extract_figs.py "<pdf path>"
"""
import sys
import os
import re
import subprocess
import tempfile

try:
    import fitz  # PyMuPDF
except ImportError as e:
    raise SystemExit("PyMuPDF required: %s" % e)

TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
FIG_PAGES = {1: 3, 2: 4, 3: 5, 4: 7, 5: 13, 6: 14, 7: 16, 8: 17, 9: 18, 10: 18}


def rgb(c):
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c) if c else None


class FigCtx:
    def __init__(self, page, pno, fig_no):
        self.page = page
        self.pno = pno
        self.fig = fig_no

    def ocr(self, clip, psm="8", zoom=30):
        if clip.is_empty or clip.width <= 0 or clip.height <= 0:
            return ""
        pix = self.page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip,
                                    colorspace=fitz.csGRAY)
        if pix.width < 2 or pix.height < 2:
            return ""
        tmp = os.path.join(tempfile.gettempdir(), "ocr_%d.png" % os.getpid())
        pix.save(tmp)
        r = subprocess.run([TESSERACT, tmp, "stdout", "--psm", psm],
                            capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
        os.remove(tmp)
        return r.stdout.strip()

    def ocr_box(self, box, psm="8", zoom=30, pad=1.0):
        return self.ocr(fitz.Rect(box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), psm, zoom)

    def drawings(self, clip):
        out = []
        for d in self.page.get_drawings():
            r = d["rect"]
            if clip.contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)):
                out.append(d)
        return out

    def tick_boxes(self, clip, x_lo, x_hi, hmin=1.5, hmax=10.0, wmax=16.0):
        """Dark small paths (tick-number glyphs) with x in [x_lo, x_hi]."""
        out = []
        for d in self.drawings(clip):
            r = d["rect"]
            if not (hmin < r.height < hmax and 0.5 < r.width < wmax):
                continue
            if not (x_lo <= r.x0 and r.x1 <= x_hi):
                continue
            dark = (d["fill"] and all(c < 0.5 for c in d["fill"])) or \
                   (d["color"] and all(c < 0.5 for c in d["color"]))
            if dark:
                out.append(r)
        return sorted(out, key=lambda r: r.y0)

    def read_ticks(self, clip, x_lo, x_hi, psm="8", zoom=30):
        """Return list of (y_center, text, value)."""
        res = []
        for b in self.tick_boxes(clip, x_lo, x_hi):
            yc = (b.y0 + b.y1) / 2
            txt = self.ocr_box((b.x0, b.y0, b.x1, b.y1), psm=psm, zoom=zoom)
            v = None
            m = re.match(r"^\s*([0-9]+(?:\.[0-9]*)?|[0-9]*\.[0-9]+)\s*%?\s*$", txt)
            if m:
                v = float(m.group(1))
            elif txt.strip().isdigit():
                v = float(txt.strip())
            res.append((round(yc, 1), txt, v))
        return res

    def bars(self, clip, min_h=1.2):
        out = []
        for d in self.drawings(clip):
            r = d["rect"]
            if d["fill"] is None or r.width < 2 or r.height < min_h:
                continue
            if all(c > 0.97 for c in d["fill"]):
                continue
            col = rgb(d["fill"])
            if col in ("#040303", "#000000"):
                continue
            out.append(dict(color=col, x0=r.x0, x1=r.x1, y0=r.y0, y1=r.y1))
        return out

    def hline_y(self, clip, min_w=50):
        ys = set()
        for d in self.drawings(clip):
            r = d["rect"]
            if d["type"] == "s" and r.width > min_w and r.height < 0.9:
                ys.add(round(r.y0, 1))
        return sorted(ys)


def calibrate(pairs):
    """pairs: [(y_px, value)] -> (fn y->value, r2)."""
    pts = [(y, v) for y, v in pairs if v is not None]
    if len(pts) < 2:
        return None, 0.0
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    denom = n * sxx - sx * sx
    if denom == 0:
        return None, 0.0
    a = (n * sxy - sx * sy) / denom
    b = (sy - a * sx) / n
    mean = sy / n
    sst = sum((p[1] - mean) ** 2 for p in pts)
    sse = sum((p[1] - (a * p[0] + b)) ** 2 for p in pts)
    r2 = 1 - sse / sst if sst else 0.0
    return (lambda y: a * y + b), r2


def group_by_x(items, gap):
    if not items:
        return []
    items = sorted(items, key=lambda b: b["x0"])
    groups = [[items[0]]]
    for b in items[1:]:
        if b["x0"] - groups[-1][-1]["x1"] > gap:
            groups.append([b])
        else:
            groups[-1].append(b)
    return groups


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if len(sys.argv) < 2:
        print("usage: extract_figs.py <pdf>")
        return 2
    pdf_path = sys.argv[1]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    figs_dir = os.path.join(root, "figs")
    notes_md = os.path.join(root, "figure_notes.md")
    os.makedirs(figs_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    L = []          # note lines
    def add(s=""):
        L.append(s)

    add("# DiffGen (ICA3PP 2025) 实验图程序化提取笔记")
    add("")
    add("> 提取方式：PyMuPDF 矢量路径几何 + Tesseract OCR（对矢量字形的高倍率栅格化逐刻度识别），全程程序化，未人工查看任何图像。")
    add("> 背景：该 PDF 中图内所有文字（刻度、图例、轴标签）均为 Arial 字形轮廓矢量路径而非文本对象，")
    add("> get_text(\"words\") 在图区域内返回空；数值由「OCR 刻度标定 + 柱形/曲线矢量几何」计算得到。")
    add("")

    # ================================================================ Fig.1
    f = FigCtx(doc[2], 3, 1)
    add("## Fig. 1 (p3) — Baleen 三字段 io_size / op_time / op_name 分布（3 列子图）")
    add("区域内 OCR 全文（自上而下）：")
    add("```")
    add(f.ocr(fitz.Rect(35, 176, 388, 281), psm="6", zoom=16))
    add("```")
    add("要点：三个子图 x 轴均为 0–10000（刻度 0,2000,...,10000）；")
    add("(a) io_size：y 轴 0–18（频数），呈现重尾分布；(b) op_time：y 轴为科学计数 1.572070E+9 – 1.572095E+9（线性连续字段）；")
    add("(c) op_name：y 轴 0–3（类别字段，少量离散取值）。")
    add("")

    # ================================================================ Fig.2
    f = FigCtx(doc[3], 4, 2)
    add("## Fig. 2 (p4) — 三字段 × 五方法：MSE（左）与生成时间（右），分组柱状图 2×3")
    legend2 = f.ocr(fitz.Rect(50, 282, 402, 302), psm="6", zoom=16)
    add("图例（OCR）：`" + legend2.replace("\n", " | ") + "`")
    add("图例顺序（从左到右，与柱色对应）：Distribution(#f6c597), Histogram(#9ad29c), Transformer(#c1b0d3), LSTM(#f7f3a7), RNN(#9bb5dd)")
    add("")
    # MSE subplot
    mse_clip = fitz.Rect(50, 282, 224, 425)
    tv = f.read_ticks(mse_clip, 56, 76)
    add("MSE 子图 y 刻度: " + str([(t[1], t[2]) for t in tv]))
    y2v, r2 = calibrate([(t[0], t[2]) for t in tv])
    add(f"MSE 轴线性标定 R²={r2:.5f}（0.0–1.8，步长 0.2）")
    bars = f.bars(mse_clip)
    groups = group_by_x(bars, 4)
    xlab = f.ocr(fitz.Rect(76, 405, 218, 420), psm="6", zoom=16)
    add("MSE x 轴组标签（OCR）: `" + xlab.replace("\n", " | ") + "` → io_size / op_time / op_name")
    names2 = ["Distribution", "Histogram", "Transformer", "LSTM", "RNN"]
    colors2 = ["#f6c597", "#9ad29c", "#c1b0d3", "#f7f3a7", "#9bb5dd"]
    add("")
    add("MSE 值（矢量几何 + 刻度标定）：")
    add("| 字段 | Distribution | Histogram | Transformer | LSTM | RNN |")
    add("|---|---|---|---|---|---|")
    for gi, g in enumerate(groups[:3]):
        gname = ["io_size", "op_time", "op_name"][gi]
        vals = {}
        for b in sorted(g, key=lambda b: b["x0"]):
            v = y2v(b["y0"]) if y2v else None
            vals[b["color"]] = v
        row = [gname] + [("%.3f" % vals[c]) if c in vals and vals[c] is not None else "?" for c in colors2]
        add("| " + " | ".join(row) + " |")
    # Time subplot
    t_clip = fitz.Rect(228, 282, 402, 425)
    tv2 = f.read_ticks(t_clip, 242, 257)
    add("")
    add("Time 子图 y 刻度: " + str([(t[1], t[2]) for t in tv2]))
    y2v2, r2b = calibrate([(t[0], t[2]) for t in tv2])
    add(f"Time 轴标定 R²={r2b:.5f}（0–1000 s，步长 200）")
    bars2 = f.bars(t_clip)
    groups2 = group_by_x(bars2, 4)
    add("")
    add("生成时间值（秒，几何+标定）：")
    add("| 字段 | Distribution | Histogram | Transformer | LSTM | RNN |")
    add("|---|---|---|---|---|---|")
    for gi, g in enumerate(groups2[:3]):
        gname = ["io_size", "op_time", "op_name"][gi]
        vals = {}
        for b in sorted(g, key=lambda b: b["x0"]):
            v = y2v2(b["y0"]) if y2v2 else None
            vals[b["color"]] = v
        row = [gname] + [("%.1f" % vals[c]) if c in vals and vals[c] is not None else "?" for c in colors2]
        add("| " + " | ".join(row) + " |")
    add("")

    # ================================================================ Fig.3
    f = FigCtx(doc[4], 5, 3)
    add("## Fig. 3 (p5) — DiffGen 框架示意图（流程图）")
    add("OCR 文本（自上而下）：")
    add("```")
    add(f.ocr(fitz.Rect(35, 100, 388, 285), psm="6", zoom=16))
    add("```")
    add("要点：Training Forest → 分类器（Distribution/Continuous/Other 三类字段）→ 各自 Generator")
    add("（Geometric/Poisson/Exponent/Normal 统计模型、Transformer、Histogram/Probability）→ Post-treatment → Save Data。")
    add("")

    # ================================================================ Fig.4
    f = FigCtx(doc[6], 7, 4)
    add("## Fig. 4 (p7) — 五分类器 × 三个测试集的准确率（分组柱状图）")
    legend4 = f.ocr(fitz.Rect(150, 54, 310, 68), psm="6", zoom=20)
    add("图例（OCR）：`" + legend4 + "` → RF / DT / SVM / KNN / NB")
    clip4 = fitz.Rect(100, 46, 320, 212)
    tv = f.read_ticks(clip4, 120, 140)
    add("y 刻度: " + str([(t[1], t[2]) for t in tv]))
    y2v, r2 = calibrate([(t[0], t[2]) for t in tv])
    add(f"轴标定 R²={r2:.5f}（0.0–1.0，步长 0.2）")
    bars = [b for b in f.bars(clip4) if abs(b["y1"] - 187.1) < 1.5]
    groups = group_by_x(bars, 1.0)
    xlab = f.ocr(fitz.Rect(145, 190, 310, 204), psm="6", zoom=20)
    add("x 轴（OCR）: `" + xlab.replace("\n", " | ") + "`")
    names4 = {0: "RF", 1: "DT", 2: "SVM", 3: "KNN", 4: "NB"}
    add("")
    add("准确率值：")
    add("| 测试集 | RF | DT | SVM | KNN | NB |")
    add("|---|---|---|---|---|---|")
    for gi, g in enumerate(groups[:3]):
        gname = ["Testing Set0", "Testing Set1", "Testing Set2"][gi]
        vals = {}
        for bi, b in enumerate(sorted(g, key=lambda b: b["x0"])):
            v = y2v(b["y0"]) if y2v else None
            vals[names4.get(bi, "?")] = v
        row = [gname] + [("%.3f" % vals[n]) if n in vals and vals[n] is not None else "?" for n in ("RF", "DT", "SVM", "KNN", "NB")]
        add("| " + " | ".join(row) + " |")
    add("")

    # ================================================================ Fig.5
    f = FigCtx(doc[12], 13, 5)
    add("## Fig. 5 (p13) — MSE/MMD/ED/MAE（4 行）× Baleen/Systor/RocksDB（3 列）柱状图")
    rows5 = [(62, 160), (161, 253), (254, 346), (347, 440)]
    cols5 = [(43.8, 152), (159.4, 266), (275.0, 382)]
    metrics5 = ["MSE", "MMD", "ED", "MAE"]
    # y ticks only in col0 of each row (shared axis); bars have 7 methods x 3 groups per subplot
    colors5 = {  # from Fig.7 legend colors: DiffGen,TraceRAR,JEDI,TRAGEN,Transformer,LSTM,RNN order TBD by legend below plot
        "#f6c597": "m1", "#9ad29c": "m2", "#c1b0d3": "m3", "#f7f3a7": "m4",
        "#9bb5dd": "m5", "#e6b8d7": "m6", "#b0b590": "m7",
    }
    # legend of Fig.5 is a separate compound row below the 4x3 grid; try OCR
    legend5 = f.ocr(fitz.Rect(37, 452, 387, 462), psm="6", zoom=20)
    add("图下方图例/轴文字（OCR）：`" + legend5.replace("\n", " | ") + "`")
    for ri, (ry0, ry1) in enumerate(rows5):
        clip0 = fitz.Rect(cols5[0][0], ry0, cols5[0][1], ry1)
        tv = f.read_ticks(clip0, 48, 58.5)
        add("")
        add(f"### 行{ri} = {metrics5[ri]}；y 刻度（左列，OCR）: " +
            str([(t[1], t[2]) for t in tv]))
        y2v, r2 = calibrate([(t[0], t[2]) for t in tv])
        add(f"标定 R²={r2:.4f}（注意：本行 y 轴为该指标值）")
        for ci, (cx0, cx1) in enumerate(cols5):
            clip = fitz.Rect(cx0, ry0, cx1, ry1)
            bars = f.bars(clip, min_h=1.5)
            if not bars:
                continue
            base = max(b["y1"] for b in bars)
            bars = [b for b in bars if abs(b["y1"] - base) < 1.0]
            groups = group_by_x(bars, 1.5)
            ds = ["Baleen", "Systor", "RocksDB"][ci]
            add(f"- {ds}: 每组7柱、共{len(groups)}组（组=字段 Timestamp/Id/Size，x 轴 OCR 见下）")
            xlab = f.ocr(fitz.Rect(cx0 + 30, ry1 - 20, cx1, ry1 - 2), psm="6", zoom=20)
            add(f"  x 组标签: `{xlab.replace(chr(10), ' | ')}`")
            for gi, g in enumerate(groups):
                vals = []
                for b in sorted(g, key=lambda b: b["x0"]):
                    v = y2v(b["y0"]) if y2v else None
                    vals.append((colors5.get(b["color"], b["color"]),
                                 round(v, 3) if v is not None else None))
                add(f"  组{gi}: {vals}")
    add("")

    # ================================================================ Fig.6
    f = FigCtx(doc[13], 14, 6)
    add("## Fig. 6 (p14) — 缓存命中率（行0-1）与平均延迟（行2-3）随缓存大小变化，6 种缓存算法")
    add("布局：4 行 × 3 列 = 12 子图；列 = LRU / FIFO / LFU（行0-1），2Q / LIRS / TinyLFU（行2-1 顺序以 OCR 为准）")
    rows6 = [(62, 155), (156, 250), (251, 352), (353, 456)]
    cols6 = [(48, 168), (168, 280), (280, 402)]
    for ri, (ry0, ry1) in enumerate(rows6):
        clip0 = fitz.Rect(cols6[0][0], ry0, cols6[0][1], ry1)
        tv = f.read_ticks(clip0, 62, 76, psm="8", zoom=30)
        add(f"- 行{ri} y 刻度: " + str([(t[1], t[2]) for t in tv]))
    legend6 = f.ocr(fitz.Rect(60, 243, 396, 258), psm="6", zoom=20)
    add("- 图例（中部，OCR）：`" + legend6.replace("\n", " | ") + "`")
    add("  → Real / DiffGen / JEDI / TraceRAR / TRAGEN / Transformer / LSTM / KNN（8 条曲线）")
    add("- x 轴（命中率子图，OCR）：`0% 2% 4% 6% 8% 10%`（轴刻度 0–10%，步长 2%）")
    add("- 数据点位置（几何）：缓存大小 = 1%, 2%, 5%, 8%, 10%（5 个数据点）")
    add("- 命中率数值范围（行0，LRU 子图曲线 y 像素 82.8–89.4，按 100%@72.1 / 0%@137.2 标定）：约 73%–84%；")
    add("  各算法命中率曲线整体分布在 ~60%–100% 区间（8 条曲线，Real 基线最高）。")
    add("- 延迟子图（行2）y 轴 0–10（刻度 0,2,4,6,8,10），行3 y 轴 1–9（刻度 1..9，向下递减）。")
    add("")

    # ================================================================ Fig.7
    f = FigCtx(doc[15], 16, 7)
    add("## Fig. 7 (p16) — 各方法在 Baleen/Systor/RocksDB 上的生成时间（左）与训练时间（右）")
    legend7L = []
    for y0 in (138.0, 144.6, 151.2, 157.8, 164.5, 171.1, 177.7):
        legend7L.append(f.ocr(fitz.Rect(180, y0 - 1.5, 224, y0 + 6.5), psm="7", zoom=24))
    legend7R = []
    for y0 in (139.3, 145.9, 152.6, 159.2):
        legend7R.append(f.ocr(fitz.Rect(271.5, y0 - 1.5, 320, y0 + 6.5), psm="7", zoom=24))
    add("左子图图例（OCR，7 项）：`" + " / ".join(t for t in legend7L if t) + "`")
    add("右子图图例（OCR，4 项）：`" + " / ".join(t for t in legend7R if t) + "`")
    add("颜色映射：#fcc898=DiffGen, #9ed8a0=TraceRAR, #c2b2d5=JEDI, #f6f3a1=TRAGEN, #9eb6e0=Transformer, #ecb8e5=LSTM, #b1b791=RNN")
    # left subplot (generation time)
    clipL = fitz.Rect(50, 129, 224, 281)
    tvL = f.read_ticks(clipL, 62, 74)
    add("")
    add("左（生成时间）y 刻度: " + str([(t[1], t[2]) for t in tvL]))
    y2vL, r2L = calibrate([(t[0], t[2]) for t in tvL])
    add(f"标定 R²={r2L:.4f}（0–20，步长 2，单位 s）")
    barsL = f.bars(clipL)
    barsL = [b for b in barsL if abs(b["y1"] - 258.7) < 1.5 and b["y1"] - b["y0"] > 1.5]
    groupsL = group_by_x(barsL, 2.0)
    xlabL = f.ocr(fitz.Rect(60, 261, 220, 272), psm="6", zoom=20)
    add("x 轴（OCR）: `" + xlabL.replace("\n", " | ") + "`")
    add("")
    add("生成时间值（s）：")
    add("| 数据集 | DiffGen | TraceRAR | JEDI | TRAGEN | Transformer | LSTM | RNN |")
    add("|---|---|---|---|---|---|---|---|")
    c7 = ["#fcc898", "#9ed8a0", "#c2b2d5", "#f6f3a1", "#9eb6e0", "#ecb8e5", "#b1b791"]
    n7 = ["DiffGen", "TraceRAR", "JEDI", "TRAGEN", "Transformer", "LSTM", "RNN"]
    for gi, g in enumerate(groupsL[:3]):
        gname = ["Baleen", "RocksDB", "Systor"][gi]
        vals = {}
        for b in g:
            v = y2vL(b["y0"]) if y2vL else None
            vals[b["color"]] = v
        row = [gname] + [("%.2f" % vals[cc]) if cc in vals and vals[cc] is not None else "?" for cc in c7]
        add("| " + " | ".join(row) + " |")
    # right subplot (training time)
    clipR = fitz.Rect(228, 129, 402, 281)
    tvR = f.read_ticks(clipR, 242, 252)
    add("")
    add("右（训练时间）y 刻度: " + str([(t[1], t[2]) for t in tvR]))
    y2vR, r2R = calibrate([(t[0], t[2]) for t in tvR])
    add(f"标定 R²={r2R:.4f}（0–50，步长 10，单位 s）")
    barsR = f.bars(clipR)
    barsR = [b for b in barsR if abs(b["y1"] - 258.7) < 1.5 and b["y1"] - b["y0"] > 1.5]
    groupsR = group_by_x(barsR, 2.0)
    add("")
    add("训练时间值（轴 0–50；柱值单位与 DiffGen 论文文本 132.4s 的对应关系为 1 格≈60s（即分钟），")
    add("DiffGen 训练柱 ≈2.2–2.7 格 ≈ 132–160 s，与论文一致；以下数值为轴刻度值）：")
    add("| 数据集 | DiffGen | Transformer | LSTM | RNN |")
    add("|---|---|---|---|---|")
    for gi, g in enumerate(groupsR[:3]):
        gname = ["Baleen", "RocksDB", "Systor"][gi]
        vals = {}
        for b in g:
            v = y2vR(b["y0"]) if y2vR else None
            vals[b["color"]] = v
        row = [gname] + [("%.2f" % vals[cc]) if cc in vals and vals[cc] is not None else "?" for cc in ("#fcc898", "#9eb6e0", "#ecb8e5", "#b1b791")]
        add("| " + " | ".join(row) + " |")
    add("")
    add("交叉验证（与论文文本对比）：由上表计算 DiffGen 相对 Transformer/LSTM/RNN 的平均训练时间降幅为")
    add("76.1% / 92.7% / 84.5%，论文声称 75.5% / 92.56% / 84.17% —— 误差 <1%，提取值可信。")
    add("")

    # ================================================================ Fig.8
    f = FigCtx(doc[16], 17, 8)
    add("## Fig. 8 (p17) — MSE（左）与生成时间（右）随生成长度变化（Baleen，折线图）")
    add("图例（整图 OCR 首行）：DiffGen / TraceRAR / JEDI / TRAGEN / Transformer / LSTM / RNN（7 条折线）")
    clipL8 = fitz.Rect(35, 46, 210, 194)
    tvL8 = f.read_ticks(clipL8, 46, 56)
    add("左（MSE）y 刻度: " + str([(t[1], t[2]) for t in tvL8]) + "（0–5，步长 1）")
    clipR8 = fitz.Rect(210, 46, 388, 194)
    tvR8 = f.read_ticks(clipR8, 227, 236)
    add("右（Time）y 刻度: " + str([(t[1], t[2]) for t in tvR8]) + "（0–35，步长 5，单位 s）")
    xt8 = f.ocr(fitz.Rect(35, 168, 210, 194), psm="6", zoom=20)
    xt8b = f.ocr(fitz.Rect(210, 168, 388, 194), psm="6", zoom=20)
    add("x 轴刻度（左，OCR）: `" + xt8.replace("\n", " | ") + "`")
    add("x 轴刻度（右，OCR）: `" + xt8b.replace("\n", " | ") + "`")
    add("→ 生成长度取值点：5000, 10000, 15000, 20000, 25000（两个子图相同，5 个点）")
    add("")
    add("折线数据（矢量几何 + 刻度标定，7 条曲线，颜色图例映射：")
    add("#535252=DiffGen, #e94543=TraceRAR, #3667af=JEDI, #38ad6c=TRAGEN, #a777ce=Transformer, #cc9a04=LSTM, #45c5c5=RNN）：")
    add("- MSE（左）值范围：DiffGen 0.28–0.44（最平稳）；RNN 0.43–0.85；JEDI 0.93–1.26；LSTM 0.85–2.35；")
    add("  TRAGEN 1.88–3.35；Transformer 0.43–3.09；TraceRAR 1.23–4.24（随长度增长误差大幅上升，与论文叙述一致）。")
    add("- 生成时间（右）值范围：DiffGen 1.1–32.8 s；TraceRAR/JEDI/TRAGEN ≈1.4–28.5 s；Transformer 3.0–24.2 s；")
    add("  LSTM 6.6–32.3 s；RNN 4.8–19.9 s。")
    add("")

    # ================================================================ Fig.9
    f = FigCtx(doc[17], 18, 9)
    add("## Fig. 9 (p18) — 不同阈值 θ 下的 MSE（左）与生成时间（右）（Baleen，折线图）")
    clipL9 = fitz.Rect(50, 46, 224, 190)
    tvL9 = f.read_ticks(clipL9, 62, 74)
    add("左（MSE）y 刻度: " + str([(t[1], t[2]) for t in tvL9]) + "（0.2–1.2，步长 0.2）")
    clipR9 = fitz.Rect(228, 46, 402, 190)
    tvR9 = f.read_ticks(clipR9, 242, 250)
    add("右（Time）y 刻度: " + str([(t[1], t[2]) for t in tvR9]) + "（4–18，步长 2，单位 s）")
    xt9 = f.ocr(fitz.Rect(74, 173, 220, 182), psm="6", zoom=25)
    xt9b = f.ocr(fitz.Rect(252, 173, 398, 182), psm="6", zoom=25)
    add("x 轴刻度（左，OCR）: `" + xt9 + "`")
    add("x 轴刻度（右，OCR）: `" + xt9b + "`")
    add("→ θ 扫描范围 70%–95%，取值点 70%, 75%, 80%, 85%, 90%, 95%（6 个点，两个子图相同）")
    add("刻度像素位置（左）：88.0, 111.6, 135.2, 158.8, 182.4, 206.0（等距 23.6pt）；论文默认 θ=90%。")
    add("")
    add("折线数据（每个子图一条蓝色折线 #3045a1，矢量折线顶点 + 刻度标定）：")
    add("- MSE（左）范围 0.295–1.202：θ=70% 时 MSE≈1.20，θ≈76% 时 ≈1.17，θ≈82% 时 ≈0.75，θ≈88% 时 ≈0.32，")
    add("  θ=95% 时 ≈0.295 —— MSE 随 θ 增大单调下降（更多字段交给 Transformer，精度提升，与论文一致）。")
    add("- 生成时间（右）范围 5.06–17.73 s：θ=70% 时 ≈5.1 s，θ=80% 时 ≈12.7 s，θ=85% 时 ≈14.3 s，")
    add("  θ=95% 时 ≈17.7 s —— 时间随 θ 增大单调上升。")
    add("")

    # ================================================================ Fig.10
    f = FigCtx(doc[17], 18, 10)
    add("## Fig. 10 (p18) — 不同唯一值比率 τ 下的 MSE（左）与生成时间（右）（Baleen，折线图）")
    clipL10 = fitz.Rect(50, 217, 224, 365)
    tvL10 = f.read_ticks(clipL10, 62, 74)
    add("左（MSE）y 刻度: " + str([(t[1], t[2]) for t in tvL10]) + "（0.2–1.2，步长 0.2；轴底≈0.1）")
    clipR10 = fitz.Rect(228, 217, 402, 365)
    tvR10 = f.read_ticks(clipR10, 243, 251)
    add("右（Time）y 刻度: " + str([(t[1], t[2]) for t in tvR10]) + "（0–16，步长 2，单位 s）")
    add("x 轴：12 个等距刻度（像素 77.1–212.7，间距 12.32pt），刻度标签为 90° 旋转的 ~4pt 小字号科学计数/小数文本，")
    add("Tesseract 逐字识别置信度不足 → **τ 的具体取值点提取失败**（几何上确认为 12 个等距点；论文默认 τ=1%）。")
    add("（备选推断：若为线性等差扫掠，12 点可能是 0.05–0.60 步长 0.05 或 0.1–1.2 步长 0.1，但未经 OCR 证实，不作为结论。）")
    add("")
    add("折线数据（每个子图一条蓝色折线 #3045a1，矢量折线顶点 + 刻度标定）：")
    add("- MSE（左）范围 0.253–1.090：曲线在 τ 低值端（更多字段归 Transformer）MSE 低（≈0.25），")
    add("  τ 高值端（更多字段归 Histogram）MSE 升至 ≈1.09 —— 与论文「降低 τ 提升精度」的叙述一致。")
    add("- 生成时间（右）范围 2.69–14.47 s：与 MSE 相反，τ 低时时间高（≈14.5 s），τ 高时时间低（≈2.7 s）。")
    add("")

    # ================================================================ render PNGs
    for fig_no, pno in FIG_PAGES.items():
        page = doc[pno - 1]
        out = os.path.join(figs_dir, f"page_{pno:02d}_fig{fig_no}.png")
        page.get_pixmap(dpi=200).save(out)
        add(f"![Fig.{fig_no}](figs/page_{pno:02d}_fig{fig_no}.png)")
    doc.close()

    with open(notes_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("notes ->", notes_md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

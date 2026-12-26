"""Build the technical report (.docx) from the saved project results.

The report uses clean black text on white, colored figures and no em dashes
or en dashes. Figures are generated from the saved continual pre-training and
evaluation result files in the project folder.
"""

import csv
import glob
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "Technical_Report.docx")
FIG_DIR = os.path.join(ROOT, "reports", "figures")
M2_DIR = os.path.join(ROOT, "results", "cpt")
M4_DIR = os.path.join(ROOT, "results", "evaluation")

FIG_CPT = os.path.join(FIG_DIR, "fig1_cpt_loss.png")
FIG_Q1 = os.path.join(FIG_DIR, "fig2_ppl_tradeoff.png")
FIG_INST = os.path.join(FIG_DIR, "fig3_instruction_scores.png")

BLACK = RGBColor(0x00, 0x00, 0x00)
NAVY = BLACK
BODY_FONT = "Calibri"
BODY_SIZE = 10.5

# Default qualitative colors (blue, orange, green, red, purple, cyan).
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf"]


# ---------------------------------------------------------------------------
# Colored figures
# ---------------------------------------------------------------------------

def make_figures():
    """Create colored figures from saved project results."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "text.color": "#1f2937",
            "axes.labelcolor": "#1f2937",
            "axes.edgecolor": "#9aa4b2",
            "axes.titlecolor": "#111827",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "axes.grid": True,
            "grid.color": "#dde3ec",
            "grid.linewidth": 0.6,
        }
    )

    # Figure 1: CPT training and validation loss
    runs = [
        ("80/20", "mix_80ur_20en", PALETTE[0], "-", 1.9),
        ("100/0", "mix_100ur_0en", PALETTE[1], "--", 1.6),
        ("75/25", "mix_75ur_25en", PALETTE[2], "-.", 1.6),
        ("50/50", "mix_50ur_50en", PALETTE[3], ":", 1.8),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), dpi=200)
    for label, folder, color, style, width in runs:
        path = os.path.join(M2_DIR, f"{folder}_training_metrics.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        train_steps, train_loss = [], []
        val_steps, val_loss = [], []
        for row in data.get("log_history", []):
            if "loss" in row and "step" in row:
                train_steps.append(row["step"])
                train_loss.append(row["loss"])
            if "eval_loss" in row and "step" in row:
                val_steps.append(row["step"])
                val_loss.append(row["eval_loss"])
        axes[0].plot(
            train_steps, train_loss, label=label, color=color, linestyle=style, linewidth=width
        )
        axes[1].plot(
            val_steps,
            val_loss,
            label=label,
            color=color,
            linestyle=style,
            linewidth=width,
            marker="o",
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor=color,
        )
    axes[0].set_title("CPT training loss")
    axes[1].set_title("CPT validation loss")
    for ax in axes:
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel("Loss")
        legend = ax.legend(frameon=True, facecolor="white", edgecolor="#c7d0dc", fontsize=8)
        for text in legend.get_texts():
            text.set_color("#1f2937")
    fig.tight_layout()
    fig.savefig(FIG_CPT, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: held-out perplexity and percentage change
    models, ur_ppl, en_ppl, ur_chg, en_chg = [], [], [], [], []
    with open(os.path.join(M4_DIR, "q1_perplexity_tradeoff.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            models.append(row["model"])
            ur_ppl.append(float(row["ur"]))
            en_ppl.append(float(row["en"]))
            ur_chg.append(float(row["ur_change_vs_base_pct"]))
            en_chg.append(float(row["en_change_vs_base_pct"]))
    x = range(len(models))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=200)
    axes[0].bar(
        [i - width / 2 for i in x], ur_ppl, width=width, color=PALETTE[0],
        edgecolor=PALETTE[0], label="Urdu",
    )
    axes[0].bar(
        [i + width / 2 for i in x], en_ppl, width=width, color=PALETTE[1],
        edgecolor=PALETTE[1], label="English",
    )
    axes[0].set_title("Held-out PPL (lower is better)")
    axes[0].set_ylabel("Perplexity")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(models, rotation=0, fontsize=8.5)
    axes[0].set_ylim(0, 18)
    axes[0].grid(axis="x", visible=False)
    axes[1].bar(
        [i - width / 2 for i in x], ur_chg, width=width, color=PALETTE[0],
        edgecolor=PALETTE[0], label="Urdu change (%)",
    )
    axes[1].bar(
        [i + width / 2 for i in x], en_chg, width=width, color=PALETTE[1],
        edgecolor=PALETTE[1], label="English change (%)",
    )
    axes[1].axhline(0, color="#4b5563", linewidth=0.9)
    axes[1].set_title("PPL change from Base (%)")
    axes[1].set_ylabel("Change (%)")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(models, rotation=0, fontsize=8.5)
    axes[1].set_ylim(-60, 15)
    axes[1].grid(axis="x", visible=False)
    for ax in axes:
        legend = ax.legend(frameon=True, facecolor="white", edgecolor="#c7d0dc", fontsize=8)
        for text in legend.get_texts():
            text.set_color("#1f2937")
    fig.tight_layout()
    fig.savefig(FIG_Q1, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: instruction rubric dimensions
    order = ["Base", "Instruct", "Direct-SFT", "CPT+SFT"]
    metrics = [
        ("correctness", "Correctness", PALETTE[0], ""),
        ("instruction_following", "Instruction follow.", PALETTE[1], ""),
        ("language_consistency", "Language consist.", PALETTE[2], ""),
        ("fluency", "Fluency", PALETTE[3], ""),
    ]
    scores = {}
    with open(os.path.join(M4_DIR, "instruction_overall.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            scores[row["model"]] = row
    fig, ax = plt.subplots(figsize=(7.4, 3.5), dpi=200)
    bar_width = 0.19
    idx = range(len(order))
    for offset, (key, label, color, hatch) in enumerate(metrics):
        values = [float(scores[m][key]) for m in order]
        pos = [i + (offset - 1.5) * bar_width for i in idx]
        ax.bar(
            pos, values, width=bar_width, color=color, edgecolor=color,
            hatch=hatch, label=label, linewidth=0.7,
        )
    ax.set_title("Mean bilingual instruction score by rubric dimension")
    ax.set_ylabel("Score (1 to 5, higher is better)")
    ax.set_xticks(list(idx))
    ax.set_xticklabels(order)
    ax.set_ylim(0, 5)
    ax.grid(axis="x", visible=False)
    legend = ax.legend(frameon=True, facecolor="white", edgecolor="#c7d0dc", fontsize=8, ncol=2)
    for text in legend.get_texts():
        text.set_color("#1f2937")
    fig.tight_layout()
    fig.savefig(FIG_INST, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Document helpers
# ---------------------------------------------------------------------------

def set_run(run, size=None, bold=None, italic=None, color=None):
    run.font.name = BODY_FONT
    run.font.color.rgb = color if color is not None else BLACK
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), BODY_FONT)
    rfonts.set(qn("w:hAnsi"), BODY_FONT)
    rfonts.set(qn("w:eastAsia"), BODY_FONT)
    rfonts.set(qn("w:cs"), "Arial")


def set_cell_margins(cell, top=40, bottom=40, left=70, right=70):
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


def set_cell_shading(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tbl_pr.append(borders)


def set_repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def style_document(doc):
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)
    sec.top_margin = Inches(0.72)
    sec.bottom_margin = Inches(0.68)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_SIZE)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.07
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), BODY_FONT)
    rfonts.set(qn("w:hAnsi"), BODY_FONT)
    rfonts.set(qn("w:eastAsia"), BODY_FONT)
    rfonts.set(qn("w:cs"), "Arial")

    for name, size, before, after in (
        ("Heading 1", 13, 10, 4),
        ("Heading 2", 11, 7, 2),
    ):
        st = doc.styles[name]
        st.font.name = BODY_FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.italic = False
        st.font.color.rgb = NAVY
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True

    bullet = doc.styles["List Bullet"]
    bullet.font.name = BODY_FONT
    bullet.font.size = Pt(BODY_SIZE)
    bullet.font.color.rgb = BLACK
    bullet.paragraph_format.space_after = Pt(2)
    bullet.paragraph_format.line_spacing = 1.05

    footer_p = sec.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer_p.add_run(
        "Bilingual Urdu-English Qwen2.5-0.5B - Technical Report  |  Page "
    )
    set_run(run, size=8)
    add_page_number(footer_p)
    for r in footer_p.runs:
        set_run(r, size=8)


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    run = p.add_run(text)
    set_run(run, size=13 if level == 1 else 11, bold=True, color=NAVY)
    return p


def add_para(doc, text, bold_prefix=None, space_after=4, size=BODY_SIZE, italic=False):
    p = doc.add_paragraph()
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_run(r, size=size, bold=True)
    r = p.add_run(text)
    set_run(r, size=size, italic=italic)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_run(r, bold=True)
    r = p.add_run(text)
    set_run(r)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_run(r, size=8.5, italic=True)
    return p


def add_figure(doc, path, width, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    add_caption(doc, caption)


def add_table(doc, caption, headers, rows, widths=None, font_size=8.5):
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(2)
    cap.paragraph_format.keep_with_next = True
    r = cap.add_run(caption)
    set_run(r, size=9, bold=True)

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    header_row = table.rows[0]
    set_repeat_header(header_row)
    for idx, header in enumerate(headers):
        cell = header_row.cells[idx]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(header)
        set_run(run, size=font_size, bold=True, color=BLACK)
        set_cell_margins(cell)
        set_cell_shading(cell, "FFFFFF")

    for row_data in rows:
        row = table.add_row()
        for c_idx, value in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(value))
            set_run(run, size=font_size, bold=(c_idx == 0))
            set_cell_margins(cell)

    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                row.cells[idx].width = Inches(width)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.space_before = Pt(0)
    return table


def build():
    make_figures()
    doc = Document()
    style_document(doc)

    # Title block
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(
        "Building a Bilingual (Urdu-English) Compact Language Model via "
        "Continual Pre-Training and Instruction Tuning"
    )
    set_run(r, size=16, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(
        "Technical Report | Qwen2.5-0.5B | Model Adaptation, Evaluation and Deployment"
    )
    set_run(r, size=10.5, bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(
        "Muhammad Hassan (453837), Hamza Sultan (458446), Mahad Jawad (453833), "
        "Muhammad Ahmad (479599), Zakriya Mansoor (458368)"
    )
    set_run(r, size=8.8)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(7)
    r = p.add_run("December 2026")
    set_run(r, size=8.5)

    # Abstract
    add_heading(doc, "Abstract", 1)
    add_para(
        doc,
        "This report documents the two-stage adaptation of Qwen2.5-0.5B into a bilingual "
        "Urdu-English assistant. The study cleaned 187,948 Urdu training documents, added an "
        "English replay buffer, and built four deterministic CPT mixes. LoRA continual "
        "pre-training lowered held-out Urdu perplexity from 12.48 to 5.96 on the 80/20 mix "
        "while English perplexity changed by +0.96%. Supervised fine-tuning with a ChatML "
        "template improved Urdu summarization and QA but showed no clear overall advantage "
        "over direct SFT on 60 bilingual prompts. This report answers both research questions, "
        "analyzes failure cases, and presents the Streamlit application and Hugging Face "
        "deployment package for the merged model.",
    )

    # 1. Experimental Setup
    add_heading(doc, "1. Experimental Setup", 1)
    add_heading(doc, "1.1 Data Curation", 2)
    add_para(
        doc,
        "The Urdu corpus was normalized, cleaned and deduplicated and converted "
        "to JSONL (187,948 training, 1,915 validation and 1,912 test documents; about 331.8M "
        "characters in train). An 85,000-document FineWeb-Edu English replay set and a 2,000-document "
        "English validation set were streamed. Four deterministic (seed 42) CPT mixes were built: "
        "100/0, 75/25, 50/50 and 80/20 Urdu/English. The bilingual ChatML SFT data contains 38,000 "
        "training and 2,000 validation rows. Rows labelled Urdu in the first SFT "
        "build contained English text; these were replaced with real Urdu answers from "
        "ravithejads/alpaca_urdu (train: 19,011 Urdu + 18,989 English; validation: 989 + 1,011).",
    )

    add_table(
        doc,
        "Table 1. Dataset summary used for data curation, CPT and SFT.",
        ["Component", "Size / composition"],
        [
            ("Urdu CPT corpus", "187,948 train | 1,915 val | 1,912 test documents (~331.8M train chars)"),
            ("English replay", "85,000 train | 2,000 val documents (FineWeb-Edu)"),
            ("CPT mixes (seed 42)", "100/0 (186,948 ur) | 75/25 (140,209 ur + 46,739 en) | 50/50 (46,514 ur + 46,521 en) | 80/20 (187,140 ur + 46,795 en)"),
            ("SFT train", "38,000 rows: 19,011 Urdu + 18,989 English (ChatML)"),
            ("SFT validation", "2,000 rows: 989 Urdu + 1,011 English"),
        ],
        widths=[1.45, 5.1],
        font_size=8.5,
    )

    add_heading(doc, "1.2 Continual Pre-Training (CPT)", 2)
    add_para(
        doc,
        "Qwen/Qwen2.5-0.5B was trained with LoRA (r = 16, alpha = 32, dropout = 0.05) on all "
        "linear projections (q, k, v, o, gate, up, down), block size 1024, learning rate 2e-4 with "
        "cosine decay and 3% warm-up, weight decay 0.01, effective batch size 16 (batch 4 x gradient "
        "accumulation 4), mixed precision and seed 42. The 100/0, 75/25 and 50/50 mixes ran for 200 "
        "optimizer steps; the 80/20 mix ran for 500 steps. These runs cover only 3.0% to 6.2% of one "
        "epoch. Training and validation loss decreased in every run (Figure 1). Final validation "
        "loss was 2.00 (100/0), 2.22 (75/25), 2.40 (50/50) and 1.99 (80/20).",
    )
    add_figure(
        doc,
        FIG_CPT,
        width=6.15,
        caption="Figure 1. CPT training and validation loss for the four Urdu/English mixes. "
        "The 80/20 run extended to 500 steps; all other mixes stopped at 200 steps.",
    )

    add_heading(doc, "1.3 Supervised Fine-Tuning (SFT)", 2)
    add_para(
        doc,
        "Supervised fine-tuning used trl SFTTrainer with a ChatML template and the system prompt: Reply in the "
        "same language the user writes in: Urdu if the user writes in Urdu, English if the user "
        "writes in English. The two runs used identical settings: LoRA r = 32, alpha = 64, "
        "dropout = 0.05, learning rate 2e-4, 2 epochs, max length 1024, batch 8 x gradient "
        "accumulation 4, completion-only loss and seed 42. CPT+SFT first merged the 80/20 CPT "
        "adapter into base Qwen2.5-0.5B; Direct-SFT started from the untouched base model. Final "
        "validation loss and token accuracy were almost identical: CPT+SFT 1.190 / 68.81% and "
        "Direct-SFT 1.186 / 68.95%.",
    )

    add_heading(doc, "1.4 Evaluation Protocol", 2)
    add_para(
        doc,
        "Evaluation compared Base, Qwen2.5-0.5B-Instruct, Direct-SFT and CPT+SFT on 60 authored "
        "prompts (30 bilingual pairs; QA, summarization and translation). Generation was greedy "
        "with max 192 new tokens. A blind, position-randomized LLM judge (openai/gpt-oss-120b) "
        "scored correctness, instruction following, language consistency and fluency from 1 to 5. "
        "Held-out PPL used frozen 65,536-token English and Urdu streams (context 1024, stride 512). "
        "Exact prompt overlap checks found no duplicates; semantic leakage was not tested.",
    )

    # 2. Results
    add_heading(doc, "2. Results and Research Questions", 1)
    add_heading(doc, "2.1 Q1: Does More Urdu Data Improve Urdu at the Cost of English?", 2)
    add_table(
        doc,
        "Table 2. CPT mixes, matched budgets and held-out perplexity (lower is better).",
        [
            "Model",
            "Urdu / English docs",
            "Steps",
            "Val loss",
            "Urdu PPL (% vs Base)",
            "English PPL (% vs Base)",
        ],
        [
            ("Base", "-", "-", "-", "12.48 (0.00%)", "14.94 (0.00%)"),
            ("CPT-50", "46,514 / 46,521", "200", "2.398", "7.64 (-38.8%)", "14.88 (-0.38%)"),
            ("CPT-75", "140,209 / 46,739", "200", "2.217", "7.29 (-41.6%)", "14.98 (+0.32%)"),
            ("CPT-100", "186,948 / 0", "200", "2.000", "7.01 (-43.9%)", "15.57 (+4.22%)"),
            ("CPT-80", "187,140 / 46,795", "500", "1.990", "5.96 (-52.2%)", "15.08 (+0.96%)"),
        ],
        widths=[0.75, 1.45, 0.55, 0.7, 1.45, 1.45],
        font_size=8.5,
    )
    add_para(
        doc,
        "At the matched 200-step budget, Urdu PPL falls as the Urdu share rises: 7.64 (50/50), "
        "7.29 (75/25) and 7.01 (100/0), a 38.8% to 43.9% drop from the Base 12.48. The effect on "
        "English is small but shows a trade-off: English PPL changes by -0.38% (50/50), +0.32% "
        "(75/25) and +4.22% (100/0) relative to Base 14.94. The 80/20 mix reaches the best Urdu PPL "
        "(5.96, -52.2%) with only +0.96% English PPL, but it ran for 500 steps instead of 200. Its "
        "gain therefore mixes the ratio effect with extra compute and cannot isolate the ratio. "
        "Answer: more Urdu data improves Urdu fluency; a measurable English cost appears at 100% "
        "Urdu. At equal budgets, 75/25 gives the best balance, while 50/50 has the smallest English "
        "drift but the weakest Urdu PPL.",
    )
    add_figure(
        doc,
        FIG_Q1,
        width=6.15,
        caption="Figure 2. Held-out Urdu and English PPL for Base and CPT mixes (left) and "
        "percentage change from Base (right). Lower PPL is better.",
    )

    add_heading(doc, "2.2 Q2: Does CPT+SFT Beat Direct-SFT on Bilingual Instructions?", 2)
    add_table(
        doc,
        "Table 3. Mean LLM-judge score (1 to 5) by task and target language (n = 10 prompts per cell).",
        [
            "Model",
            "QA en",
            "QA ur",
            "Summ. en",
            "Summ. ur",
            "Transl. en",
            "Transl. ur",
            "Overall",
        ],
        [
            ("Base", "3.48", "1.48", "4.47", "1.40", "1.15", "1.05", "2.17"),
            ("Instruct", "3.98", "1.55", "4.72", "1.18", "2.85", "1.08", "2.56"),
            ("Direct-SFT", "3.15", "2.03", "3.18", "3.08", "1.10", "1.08", "2.27"),
            ("CPT+SFT", "3.43", "1.98", "3.25", "3.08", "1.05", "1.08", "2.31"),
        ],
        widths=[0.85, 0.72, 0.72, 0.8, 0.8, 0.85, 0.85, 0.78],
        font_size=8.5,
    )
    add_para(
        doc,
        "Overall score is 2.31 for CPT+SFT and 2.27 for Direct-SFT. The mean paired difference "
        "(CPT+SFT minus Direct-SFT) is +0.0417 on the 1 to 5 scale, with a 95% bilingual-pair "
        "cluster-bootstrap interval of [-0.0417, +0.1250] and wins/ties/losses of 14/37/9. Because "
        "the interval includes zero, this prompt set shows no clear advantage for CPT+SFT. Both runs "
        "used the same SFT data and settings, but CPT+SFT had extra CPT compute, so this is a "
        "pipeline comparison, not an equal-compute comparison.",
    )
    add_para(
        doc,
        "Both SFT models improve Urdu summarization (3.08 vs Base 1.40 and Instruct 1.18) and Urdu "
        "QA (1.98 to 2.03 vs Base 1.48). Instruct stays strongest overall (2.56), driven by English "
        "QA (3.98) and English summarization (4.72). Translation is weak for every model: scores are "
        "1.05 to 1.15 for all Urdu-target rows and for Base/SFT English-target rows; Instruct reaches "
        "2.85 on English-target translation, mostly with fluent but incorrect meanings.",
    )
    add_figure(
        doc,
        FIG_INST,
        width=5.9,
        caption="Figure 3. Mean instruction scores by rubric dimension for the four compared "
        "models (1 to 5 scale, higher is better).",
    )

    # 3. Failure analysis
    add_heading(doc, "3. Failure-Case Analysis", 1)
    add_bullet(
        doc,
        "Truncation and stop-token failure. ",
        "All 60 CPT+SFT and all 60 Direct-SFT responses hit the 192-token limit, compared with "
        "63.3% for Base and 11.7% for Instruct. The merged SFT models often do not produce the "
        "ChatML end token and keep repeating until the cap. This lowers all quality scores and "
        "limits response comparison.",
    )
    add_bullet(
        doc,
        "Hallucination and reasoning errors. ",
        "CPT+SFT on qa_09_en claims that the missing condition for a pale plant was darkness and "
        "that plants cannot make oxygen without darkness: fluent text, but wrong. Instruct translates "
        "the Urdu sentence about rain and bringing chairs inside as If they come back, they will be "
        "punished. The English is fluent, but the meaning is invented.",
    )
    add_bullet(
        doc,
        "Code-switching and language mismatch. ",
        "CPT+SFT on qa_05_en gives the correct calculation (400 rupees) but adds Korean text and "
        "repeats the prompt. The script-mismatch flag was raised on 51 of 240 responses "
        "(Base 14, CPT+SFT 10, Direct-SFT 10, Instruct 17).",
    )
    add_bullet(
        doc,
        "Repetition and gibberish. ",
        "Base Urdu summaries repeat hain endlessly. CPT+SFT and Direct-SFT translation outputs "
        "often repeat the source prompt, for example Urdu: Please close the window before you "
        "leave, instead of giving a translation.",
    )
    add_bullet(
        doc,
        "Forgetting. ",
        "English summarization drops from Base 4.47 to 3.25 for CPT+SFT and 3.18 for Direct-SFT. "
        "CPT-100 also raises English PPL by +4.22%. English language consistency stays high on "
        "English tasks (about 4.8 to 5.0), so the drop is in content quality, not language choice.",
    )
    add_bullet(
        doc,
        "Representative successes. ",
        "Base summarization_07_en scores 5.0 with an exact two-sentence English summary. Direct-SFT "
        "summarization_06_ur scores 4.25 with an accurate Urdu two-sentence summary. CPT+SFT "
        "qa_05_en scores 4.5 for the correct 400-rupee calculation, despite extra Korean text.",
    )

    # 4. Limitations
    add_heading(doc, "4. Limitations", 1)
    add_para(
        doc,
        "The study uses one training seed, a 0.5B model, and short CPT runs (200 or 500 steps, 3% to "
        "6% of one epoch). CPT budgets are unequal across mixes, and CPT+SFT had more total compute "
        "than Direct-SFT. The 60-prompt benchmark contains 30 bilingual pairs, so prompts are not "
        "independent; one LLM judge was used, and blind labels reduce but do not remove judge bias. "
        "Exact prompt-overlap checks do not prove there is no semantic leakage. PPL measures language "
        "modelling, not task accuracy, and script-mismatch flags are heuristic. Finally, 100% "
        "truncation of the SFT models at 192 tokens means their true quality is underestimated and "
        "stop-token behaviour must be fixed before deployment.",
    )

    # 5. Application and deployment
    add_heading(doc, "5. Application and Deployment", 1)
    add_heading(doc, "5.1 Model Packaging", 2)
    add_para(
        doc,
        "The merged CPT+SFT checkpoint is stored at cpt_sft/merged (1.98 GB, float32). It "
        "contains config.json, model.safetensors, tokenizer.json, tokenizer_config.json, "
        "generation_config.json, chat_template.jinja and a model card. This folder is sufficient to "
        "run and host the application; no base model or adapter folder is needed.",
    )

    add_heading(doc, "5.2 Application Architecture", 2)
    add_para(
        doc,
        "The application is a Streamlit interface at app/app.py. It loads MODEL_ID "
        "when set; otherwise it auto-detects the local merged folder, can load a LoRA adapter through "
        "ADAPTER_ID and BASE_MODEL, and uses Qwen2.5-0.5B-Instruct as a clearly labeled fallback when "
        "no trained model is available. It uses ChatML turns, stops on <|im_end|> or <|endoftext|>, "
        "keeps four history turns, and renders Urdu right to left.",
    )
    add_para(
        doc,
        "The interface has four views. Chat provides sampling presets, temperature, top-p, max-token, "
        "repetition-penalty and system-prompt controls, example prompts, transcript download, "
        "regenerate, clear with confirmation and reply metadata. Overview presents the dataset, CPT "
        "and SFT settings. Evaluation presents the result tables and colored charts of perplexity, "
        "perplexity change and rubric scores. Deployment presents the active configuration, model "
        "files, environment variables and local run steps.",
    )
    add_heading(doc, "5.3 Interface Design", 2)
    add_para(
        doc,
        "The interface follows established usability principles: visible system status through a model "
        "badge and reply metadata, user control through clear, regenerate and reset actions, error "
        "prevention through input limits and presets, recognition over recall through example prompts, "
        "inline help on every control, and consistency across views. A colored theme with high "
        "contrast, keyboard focus outlines and automatic text direction supports accessibility.",
    )

    add_heading(doc, "5.4 Deployment Package", 2)
    add_para(
        doc,
        "The deployment package contains app.py, requirements.txt, README.md with Hugging Face Space "
        "metadata, sample_prompts.json, project_data.json, .streamlit/config.toml, upload_to_hf.py, a "
        "model card in the merged folder and DEPLOYMENT_INSTRUCTIONS.txt. The public upload and Space "
        "launch were not executed in this workspace because they need a Hugging Face token; the exact "
        "commands and checks are ready in the guide.",
    )

    # 6. Conclusion
    add_heading(doc, "6. Conclusion and Next Steps", 1)
    add_para(
        doc,
        "Both adaptation stages worked. CPT sharply lowers Urdu PPL with little English cost at "
        "75/25, and SFT greatly improves Urdu summarization and QA compared with Base. However, the "
        "0.5B model is still below Qwen2.5-0.5B-Instruct overall, translation is weak, and both SFT "
        "models hit the generation limit on every response. Next steps: train CPT with matched, "
        "longer budgets and multiple seeds; fix end-token generation and raise the token limit; add "
        "parallel Urdu-English translation data to SFT; evaluate on a larger bilingual benchmark; "
        "then upload cpt_sft/merged and deploy the Space as described in "
        "app/DEPLOYMENT_INSTRUCTIONS.txt.",
    )

    # References
    add_heading(doc, "References", 2)
    refs = [
        "Qwen Team. Qwen2.5 Technical Report. 2024. https://qwenlm.github.io/blog/qwen2.5/",
        "Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.",
        "Hugging Face: Transformers, PEFT and TRL documentation. https://huggingface.co/docs",
        "HuggingFaceFW/fineweb-edu dataset. https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "ravithejads/alpaca_urdu dataset. https://huggingface.co/datasets/ravithejads/alpaca_urdu",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Inches(0.18)
        p.paragraph_format.first_line_indent = Inches(-0.18)
        r = p.add_run(ref)
        set_run(r, size=8.5)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print("Saved:", OUT)


if __name__ == "__main__":
    build()

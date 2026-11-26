"""Builds the capstone proposal PDF (Research track, SimCSE), in plain student language.

Main version (formerly v2). Edit the text below and rerun to rebuild.
Run:  python3 build_proposal.py
Output: SimCSE_Capstone_Proposal.pdf next to this script.
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
OUT = HERE / "SimCSE_Capstone_Proposal.pdf"

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("Body-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Oblique")

INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#5b6670")
ACCENT = colors.HexColor("#1d4e89")
RULE = colors.HexColor("#c9d3dd")
SHADE = colors.HexColor("#eef3f8")


def st(name, **kw):
    opts = dict(fontName="Body", textColor=INK, alignment=TA_LEFT)
    opts.update(kw)
    return ParagraphStyle(name, **opts)


S = {
    "title": st("title", fontName="Body-Bold", fontSize=14.5, leading=18, textColor=ACCENT),
    "sub": st("sub", fontSize=8.6, leading=11, textColor=MUTED),
    "h": st("h", fontName="Body-Bold", fontSize=10.2, leading=13, textColor=ACCENT, spaceBefore=5, spaceAfter=2),
    "p": st("p", fontSize=8.5, leading=11.1, spaceAfter=2),
    "b": st("b", fontSize=8.5, leading=11.1, leftIndent=9, bulletIndent=0, spaceAfter=1, bulletFontName="Body"),
    "cell": st("cell", fontSize=8.1, leading=10.2),
    "cellb": st("cellb", fontName="Body-Bold", fontSize=8.1, leading=10.2),
    "idea": st("idea", fontSize=8.9, leading=11.8),
    "src": st("src", fontSize=7.3, leading=9.3, textColor=MUTED),
}


def P(text, style="p"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["b"], bulletText="•") for t in items]


def link(url, text=None):
    return f'<link href="https://{url}" color="#1d4e89">{text or url}</link>'


def heading(num, title):
    return P(f"{num}&nbsp;&nbsp;{title}", "h")


def grid(rows, widths, header=True, bold_first_col=False):
    data = []
    for r_i, row in enumerate(rows):
        cells = []
        for c_i, val in enumerate(row):
            style = "cellb" if (header and r_i == 0) or (bold_first_col and c_i == 0) else "cell"
            cells.append(Paragraph(val, S[style]))
        data.append(cells)
    t = Table(data, colWidths=widths, hAlign="LEFT")
    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), SHADE), ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT)]
    t.setStyle(TableStyle(cmds))
    return t


def build():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                            topMargin=1.35 * cm, bottomMargin=1.25 * cm,
                            title="Capstone proposal: Reproducing SimCSE and testing it on ModernBERT",
                            author="Kavya Dhyani, Aadi Gupta, Navjeet Singh, Yash Solanki")
    W = A4[0] - doc.leftMargin - doc.rightMargin
    story = []

    # Header
    story.append(P("Reproducing SimCSE and Testing Its Dropout Augmentation on ModernBERT", "title"))
    story.append(P("NLP and Transformers · Capstone proposal · <b>Research track</b>", "sub"))
    story.append(Spacer(1, 4))
    team = [["Name", "Kavya Dhyani", "Aadi Gupta", "Navjeet Singh", "Yash Solanki"],
            ["Roll No.", "24BCS10216", "24BCS10167", "24BCS10281", "24BCS10291"]]
    tt = Table([[Paragraph(v, S["cellb"] if c == 0 else S["cell"]) for c, v in enumerate(r)] for r in team],
               colWidths=[1.9 * cm] + [(W - 1.9 * cm) / 4] * 4, hAlign="LEFT")
    tt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, RULE), ("INNERGRID", (0, 0), (-1, -1), 0.4, RULE),
                            ("BACKGROUND", (0, 0), (0, -1), SHADE), ("TOPPADDING", (0, 0), (-1, -1), 2),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 4)]))
    story.append(tt)
    story.append(Spacer(1, 5))

    idea = Table([[Paragraph(
        "<b>Our idea in one sentence.</b> We will reproduce SimCSE's finding that dropout alone is enough to train good "
        "sentence embeddings (Gao et al., EMNLP 2021) using base-size models on one free GPU, then test whether it "
        "still holds when the model is ModernBERT, a newer model that used almost no dropout during pretraining (0.1 "
        "only on the attention output, 0.0 everywhere else).", S["idea"])]], colWidths=[W])
    idea.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SHADE), ("LINEBEFORE", (0, 0), (0, -1), 2.2, ACCENT),
                              ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                              ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7)]))
    story.append(idea)

    # 1 What?
    story.append(heading(1, "What? The paper, and the claim we will test"))
    story.append(P("<b>Paper:</b> Tianyu Gao, Xingcheng Yao, Danqi Chen. <i>SimCSE: Simple Contrastive Learning of "
                   f"Sentence Embeddings.</i> EMNLP 2021. {link('arxiv.org/abs/2104.08821')} "
                   "(5,684 citations on OpenAlex, November 2026)."))
    story.append(P("<b>What the paper claims:</b> SimCSE teaches a model to turn each sentence into a vector (a "
                   "sentence embedding), so that sentences with similar meaning get similar vectors. Its trick is to feed "
                   "the same sentence into the model twice. Dropout switches off a different random set of neurons each "
                   "time, so the two vectors come out slightly different. The model learns to pull these two versions "
                   "together and push the other sentences in the batch away. No labels are needed. This way BERT-base "
                   "scores 76.25 on sentence-similarity tests, and 81.57 when also trained on labelled sentence pairs "
                   "(Table 5). Dropout really matters: the best rate is 0.1 (score 82.5), and if both copies get the "
                   "same dropout pattern, the score falls to 43.6 (Table 3)."))
    story.append(P("<b>Our new question:</b> BERT was pretrained with dropout 0.1 in its layers. ModernBERT (Warner et "
                   "al., 2024) was pretrained with dropout only on the attention output (0.1) and none anywhere else "
                   "(their Table 3). If a model barely used dropout during pretraining, does the SimCSE dropout trick "
                   "still work, and is 0.1 still the best rate? We found no published answer."))

    # 2 Data
    story.append(heading(2, "Data: the paper's own data, already downloaded and checked"))
    story += bullets([
        "<b>Training without labels:</b> 1,000,000 sentences from English Wikipedia (120 MB).",
        "<b>Training with labels:</b> 275,601 sentence groups from the SNLI and MNLI datasets. Each group has a "
        "sentence, one sentence that agrees with it and one that contradicts it (49 MB).",
        "<b>Testing:</b> 7 standard sentence-similarity test sets (STS 2012–2016, STS-B and SICK-R), where people "
        "rated how similar two sentences are (90 MB). We never train on these.",
        f"<b>Where from:</b> {link('huggingface.co/datasets/princeton-nlp/datasets-for-simcse')}; code: "
        f"{link('github.com/princeton-nlp/SimCSE')} (MIT licence). The Wikipedia file has exactly the 10<super>6</super> "
        "sentences the paper describes; the paper does not state the size of the NLI file, so 275,601 is our own "
        "count.",
        "<b>Long sentences:</b> the official training scripts cut every sentence at 32 tokens. By our own count with the "
        "BERT-base-uncased tokenizer, on a random sample of 50,000 Wikipedia sentences, about 31% are longer than "
        "that and get cut (32% with RoBERTa's tokenizer).",
    ])

    # 3 Model
    story.append(heading(3, "Model: what we will reproduce, sized for a free GPU"))
    story += bullets([
        "<b>What we reproduce:</b> BERT-base (110M parameters) and RoBERTa-base (125M), each trained with and without "
        "labels. RoBERTa-large (355M) only if we have time. <b>For our new question:</b> ModernBERT-base (149M). All "
        "of these are free to download from Hugging Face, and the authors also shared their 8 trained models.",
        "<b>Settings copied from the paper and its official scripts:</b> the sentence vector comes from the model's "
        "first token ([CLS]), with "
        "a small extra layer during training. Sentences are at most 32 tokens; temperature 0.05 (how sharply the "
        "model separates similar and different sentences). One pass over the data without labels, three passes with "
        "labels; batch sizes (64 or 512) and learning rates from the paper's appendix. We keep the version that "
        "scores best on the STS-B development set.",
        "<b>Fits a free GPU:</b> by our memory estimate, every run fits on one 16 GB T4 GPU on Kaggle. For the biggest "
        "batches (512) we save memory by recomputing some values during training (gradient checkpointing), or split "
        "the batch across Kaggle's two GPUs. By our time estimate, the longest run takes under 6 hours and everything "
        "together is about 20–40 GPU-hours; we will measure both in week 1.",
        "<b>Software:</b> we first run the authors' code with the same library versions they used in 2021. Then we "
        "update the code to current libraries so it can load ModernBERT, and check that both versions give the same "
        "result.",
    ])

    # 4 Baseline
    story.append(heading(4, "Baseline: the numbers the paper reports"))
    story.append(grid([
        ["Training", "Model", "Paper's score (average over 7 similarity test sets)"],
        ["Without labels", "BERT-base", "76.25"],
        ["Without labels", "RoBERTa-base", "76.57"],
        ["With labels", "BERT-base", "81.57"],
        ["With labels", "RoBERTa-base", "82.52"],
        ["If time allows", "RoBERTa-large (without / with labels)", "78.90 / 83.76"],
    ], [2.8 * cm, 6.0 * cm, W - 8.8 * cm]))
    story.append(Spacer(1, 3))
    story.append(P("Scores are Spearman correlation × 100: how well the model's ranking of sentence pairs by "
                   "similarity matches the people's ranking (100 means a perfect match)."))
    story.append(P("<b>Dropout results to match</b> (Table 3, STS-B development set, BERT-base without labels): rate 0: "
                   "71.1 · 0.01: 72.6 · 0.05: 81.1 · <b>0.1: 82.5</b> · 0.15: 81.4 · 0.2: 80.5 "
                   "· 0.5: 71.0 · same dropout pattern for both copies: 43.6."))
    story.append(P("<b>First check:</b> before training anything, we score the authors' 8 shared models with our own "
                   "test code. If we get the paper's numbers, our testing is correct."))

    # 5 Metric
    story.append(heading(5, "Metric: when we call it reproduced, and our extension"))
    story += bullets([
        "<b>How we score:</b> for each sentence pair in the test sets, we compare the model's similarity (the cosine "
        "similarity of the two vectors) with the people's score, using Spearman correlation. We average over the 7 "
        "test sets, exactly like the paper. For the dropout experiments we use the STS-B development set.",
        "<b>When we call it reproduced:</b> our average over 3 training runs (3 random seeds) is within 1 point of each "
        "paper number, and our dropout results show the same pattern (best near 0.1, very poor with the same dropout "
        "pattern for both copies). The authors say results can differ a little on different GPUs, so we report the "
        "average and the spread. If RoBERTa-base is cut to 1 run (see Plan B), we report that single run as it is.",
        "<b>Our extension:</b> we try the same 8 dropout settings on ModernBERT, pick the best one, train it 3 times "
        "and compare its average score with BERT-base. If ModernBERT needs a different dropout rate, or does badly at "
        "0.1, the trick depends on how the model was pretrained. If it behaves like BERT, the trick carries over. Both "
        "outcomes answer our question.",
        "<b>Fair reporting:</b> we pick the dropout rate on STS-B's development split, and STS-B's separate test split "
        "is one of the 7 test sets. This follows the paper's own protocol, but to keep it transparent we report all 7 "
        "per-task scores (the paper's Table 5 lists them too) and also the average without STS-B.",
    ])

    # 6 Plan
    plan_rows = [
        ["Week", "What", "Who"],
        ["1", "Train BERT-base with and without labels (3 runs each); build the testing code and results table; start "
         "updating the code to current libraries",
         "Kavya (without labels), Navjeet (with labels), Aadi (testing), Yash (code update)"],
        ["2", "Dropout experiments on BERT-base (8 settings); RoBERTa-base with and without labels (3 runs each, cut to "
         "1 run each if the week slips); check that the updated code gives the same BERT-base result (within 1 point)",
         "Kavya (dropout), Navjeet (RoBERTa-base), Yash + Aadi (code check)"],
        ["3 (milestone)", "Our results against the paper's (first result)",
         "All four, each presenting their own runs"],
        ["4", "Dropout experiments on ModernBERT; RoBERTa-large if there is time; graphs",
         "Yash + Kavya (ModernBERT), Navjeet (RoBERTa-large), Aadi (graphs)"],
        ["5", "3 runs of ModernBERT at its best dropout rate; the paper's alignment and uniformity check (how close "
         "matching sentences sit, and how evenly all sentences spread out); first draft of the write-up",
         "Yash (runs), Aadi (analysis), Kavya + Navjeet (write-up)"],
    ]
    plan_block = [heading(6, "Plan: who does what, week by week, and our plan B"),
                  grid(plan_rows, [2.75 * cm, W - 2.75 * cm - 5.4 * cm, 5.4 * cm], bold_first_col=True),
                  Spacer(1, 3),
                  P("<b>Plan B</b>")]
    plan_block += bullets([
        "<b>If the 2021 code will not run:</b> we move it to current library versions (we need this for ModernBERT "
        "anyway). Last resort: the SimCSE recipe in the sentence-transformers library, and we say so in the report.",
        "<b>If ModernBERT training breaks on the T4 with 16-bit numbers (fp16):</b> we train in full 32-bit precision "
        "with a smaller batch. The paper found batch size matters little once the learning rate is adjusted.",
        "<b>If week 2 slips</b> (it is our heaviest week): RoBERTa-base goes from 3 runs to 1 run each, with and "
        "without labels. We decide this now, so the milestone in week 3 stays on time.",
        "<b>If we run out of GPU time:</b> we keep BERT-base (with and without labels) and both dropout experiments, "
        "and drop RoBERTa-large first.",
    ])
    story.append(KeepTogether(plan_block))

    story.append(Spacer(1, 5))
    story.append(P(
        "<b>Sources.</b> Paper: Gao, Yao &amp; Chen, EMNLP 2021 (arXiv 2104.08821). Code: github.com/princeton-nlp/SimCSE "
        "(MIT). Data: huggingface.co/datasets/princeton-nlp/datasets-for-simcse (built from Wikipedia, SNLI, MNLI and "
        "SentEval's STS sets). Models: google-bert/bert-base-uncased, FacebookAI/roberta-base, FacebookAI/roberta-large "
        "and answerdotai/ModernBERT-base on Hugging Face (ModernBERT: Warner et al., 2024, arXiv 2412.13663). "
        "GPUs: Kaggle T4.", "src"))

    doc.build(story)
    return OUT


if __name__ == "__main__":
    print(build())

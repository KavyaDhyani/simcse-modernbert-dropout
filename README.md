# SimCSE reproduction and a dropout test on ModernBERT

NLP and Transformers capstone, Research track.

**Idea in one sentence.** We reproduce SimCSE's finding that dropout alone is enough to train good sentence embeddings (Gao et al., EMNLP 2021) using base-size models on one free GPU, then test whether it still holds when the model is ModernBERT, a newer model that used almost no dropout during pretraining (0.1 only on the attention output, 0.0 everywhere else).

The full plan is in [`proposal/SimCSE_Capstone_Proposal.pdf`](proposal/SimCSE_Capstone_Proposal.pdf).

## Team

Kavya Dhyani · Aadi Gupta · Navjeet Singh · Yash Solanki

## Repo layout

Folders and files are named by what they do. Only `data/` and `proposal/` exist so far; the rest are added during the project.

```
simcse-modernbert-dropout/
├── README.md
├── data/              the paper's training and test data, compressed, with checksums and unpack.sh
├── proposal/          the proposal PDF and its source
├── simcse_orig/       the authors' 2021 code at a pinned commit, plus the dropout flags
├── simcse_port/       the same code on current libraries, with ModernBERT
├── env/               environment recipes for both codebases
├── scripts/           training scripts (train_orig.sh, train_port.sh)
├── eval/              evaluation, result validation, tables, alignment-uniformity, plots
├── notebooks/         Kaggle notebooks, named by task
├── results/
│   ├── README.md      the result-file format
│   ├── runs/          one JSON file per run
│   ├── analysis/      alignment and uniformity outputs
│   └── RESULTS.md     generated tables (never edited by hand)
├── figures/           generated plots
├── docs/              working notes by topic
└── report/
    ├── sections/      one file per report section
    └── report.md      the assembled report
```

## Getting the data

```bash
git clone https://github.com/KavyaDhyani/simcse-modernbert-dropout.git
bash simcse-modernbert-dropout/data/unpack.sh <path-to-simcse-code-dir>
```

The script restores `data/wiki1m_for_simcse.txt`, `data/nli_for_simcse.csv` and the SentEval test sets under `SentEval/data/downstream/` inside the code folder, and checks every file's SHA-256. Details are in [`data/README.md`](data/README.md).

## Credits

- Paper: Tianyu Gao, Xingcheng Yao, Danqi Chen. *SimCSE: Simple Contrastive Learning of Sentence Embeddings.* EMNLP 2021. https://arxiv.org/abs/2104.08821
- Original code: https://github.com/princeton-nlp/SimCSE (MIT licence)
- Data: https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse (sources and licences in `data/README.md`)
- ModernBERT: Warner et al., 2024, https://arxiv.org/abs/2412.13663
- Models: `google-bert/bert-base-uncased`, `FacebookAI/roberta-base`, `FacebookAI/roberta-large`, `answerdotai/ModernBERT-base` on Hugging Face

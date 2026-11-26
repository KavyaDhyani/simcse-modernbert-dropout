# Data

The SimCSE authors' released data, copied unchanged from https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse (downloaded 2026-11-26) and gzip-compressed so each file stays under GitHub's size limit.

| File | Original size | Contents | Used for |
| --- | --- | --- | --- |
| `wiki1m_for_simcse.txt.gz` | 120,038,621 bytes | 1,000,000 English Wikipedia sentences, one per line | Unsupervised training |
| `nli_for_simcse.csv.gz` | 48,978,197 bytes | 275,601 rows (`sent0`, `sent1`, `hard_neg`) from SNLI + MNLI, plus a header | Supervised training |
| `senteval.tar.gz` | 89,825,280 bytes | SentEval task data: STS12–16, STS-B, SICK, and the transfer tasks (MR, CR, SUBJ, MPQA, SST, TREC, MRPC) | Testing |

The row counts are our own counts of these files; the paper states the 10^6 Wikipedia sentences but not the NLI file's size.

`SHA256SUMS` holds the SHA-256 of the three original, uncompressed files.

## Unpacking

```bash
bash data/unpack.sh <path-to-simcse-code-dir>
```

This writes `data/wiki1m_for_simcse.txt` and `data/nli_for_simcse.csv` inside the code folder, extracts the SentEval data into `SentEval/data/downstream/`, and checks the SHA-256 of all three files. These are the paths the SimCSE scripts expect.

## Sources and licences

This is a redistribution for course reproducibility; all rights stay with the original creators. The Hugging Face dataset card states no licence, so each source's original terms apply:

- Wikipedia text: CC BY-SA.
- SNLI: CC BY-SA 4.0.
- MultiNLI and the SentEval task data (STS 2012–2016, STS-B, SICK and the transfer tasks): each dataset's own original terms. STS-B ships its licence as `LICENSE.txt` inside the archive.

If you use this data, cite the SimCSE paper and the original datasets.

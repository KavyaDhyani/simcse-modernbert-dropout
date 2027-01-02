# Introduction

A sentence embedding is a vector that stands for the meaning of a sentence, so that sentences with similar meanings get similar vectors. A standard test is semantic textual similarity (STS): people rate how similar two sentences are, and a good embedding ranks the sentence pairs in the same order.

SimCSE (Gao et al., 2021) learns sentence embeddings from plain sentences with one simple idea. Each sentence is passed through the encoder twice. Dropout, which switches off a random part of the network during training, is different in the two passes, so the two vectors differ slightly. Training pulls the two vectors of the same sentence together and pushes away the vectors of the other sentences in the batch. No labels are needed. Without this training, the averaged token vectors of BERT-base (Devlin et al., 2019) score 56.70 on the average of seven STS test sets; with it, the paper reports 76.25. A supervised version, trained on sentence pairs from natural language inference (NLI) data, reaches 81.57. The paper also shows that dropout is the key: with no dropout, or with the same dropout pattern for both copies, the score drops sharply.

## What we test

1. **Does SimCSE reproduce on free GPUs?** We retrain the paper's base models, BERT-base and RoBERTa-base (Liu et al., 2019), with and without labels. We use the authors' code, data and settings, on the free T4 GPUs that Kaggle offers. A result counts as reproduced when the mean of three training runs (three random seeds) is within 1.0 point of the paper. We also repeat the paper's dropout experiment on BERT-base: seven dropout rates, and one setting where both copies share the same dropout pattern.
2. **Does the dropout trick still work for a model pretrained with almost no dropout?** BERT was pretrained with dropout 0.1 throughout. ModernBERT (Warner et al., 2024) was pretrained with dropout 0.1 only on the attention output and none anywhere else. If SimCSE depends on noise that the model already knows from pretraining, it may work less well on ModernBERT, or need a different rate. We run the same dropout experiment on ModernBERT-base, train it three times at its best rate, and compare it with BERT-base trained by the same code. We found no published answer to this question.

## Our results in short

- **Three of the four base models are reproduced,** each over three seeds: supervised BERT-base (81.61 against 81.57), unsupervised RoBERTa-base (76.51 against 76.57) and supervised RoBERTa-base (82.08 against 82.52).
- **Unsupervised BERT-base is not reproduced** with the authors' original code: 74.49 against 76.25. Our update of the same code to current libraries reaches 76.20 on the same kind of GPU. We have not found the reason for this difference.
- **Our dropout curve for BERT-base has the same shape as the paper's.** Sharing one dropout pattern between the two copies gives by far the lowest score. This supports the paper's claim that the gain comes from the difference between the two dropout patterns.
- **ModernBERT:** pending.

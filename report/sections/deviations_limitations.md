# Deviations and limitations

What we did differently from the paper, what went differently from our own plan, and what our results cannot show.

## Deviations from the paper

- **The code is the authors' own, with two options added.** Every reproduction row runs their repository at commit `102d450` with `--dropout_p` and `--same_dropout_mask` added for the dropout experiments. `simcse_orig/CHANGES.md` lists every file that differs, and with no dropout option given the code behaves as it always did.
- **Checkpoints are chosen every 125 steps.** The paper's appendix says 250, but the authors' published scripts use 125, and we follow the scripts. The development split of STS-B decides, and the test sets are never used to choose anything.
- **A batch of 512 runs over two GPUs.** The total batch, the learning rate and the epochs are the paper's. Splitting the batch into 256 per GPU with DDP and gradient checkpointing keeps every negative in the batch, so it is the same experiment, run on hardware that cannot hold 512 on one card.
- **Seeds are 42, 43 and 44.** The authors set no seed, so their runs use the library default of 42.
- **Two runs share one session.** Each run gets its own copy of the code and data folders and sees one GPU. Kaggle counts a two-GPU session's hours once, so this halves the GPU hours without changing the experiment.
- **Scoring uses the authors' SentEval copy at commit `102d450`,** with our own model loading, because the 2021 checkpoints and ModernBERT have to load in current libraries. The conversion happens in memory and stops with an error if any weight is missing or left over.

## Deviations from our plan

- **Our main unsupervised row misses the paper.** Unsupervised BERT-base with the original code averages 74.49 against 76.25, which is 1.76 below and outside the 1.0-point limit. We report it as not reproduced, and the port's 76.20 is shown next to it without replacing it.
- **The two versions of the code do not agree within 1 point.** The proposal asked for that. The port is 0.05 below the paper but 1.71 above the original code. Data, settings, scoring and the type of GPU were ruled out as causes, and the cause has not been found. Because of it, ModernBERT is compared only with BERT-base models trained with the port.
- **We added two runs that were not in the proposal,** seeds 43 and 44 of BERT-base with the port. Seed 42 alone could have been luck, and we decided before running them to report the mean whatever it turned out to be.
- **A batch of 512 does not fit on one free GPU without help.** The plan assumed a single card. We split the batch over two GPUs and turned on gradient checkpointing, which costs speed but keeps the experiment comparable.
- **RoBERTa-large is not run.** The go or no-go rule was fixed in advance, and the answer is no: at about 15 hours per run it is over Kaggle's 12-hour session limit, and supervised does not fit a batch of 512 even on two GPUs. We did not shrink the batch to make it fit, because the other sentences in a batch are the negatives in the loss and a smaller batch would be a different experiment. The released RoBERTa-large models stay in the report as the evaluation check.
- **The ModernBERT dropout sweep is partial.** Two of the eight dropout settings have runs so far, and each is a single seed.

## Limitations

- **Three seeds per model.** The spread over seeds is small, 0.04 to 0.25 across the reproduced rows, but a difference of less than about 1 point between two models trained on the same data would not be meaningful at this sample size. At dropout 0.1 the BERT-base seeds alone differ by up to 0.95 points.
- **Every point of the dropout curve is a single run** with seed 42, so small differences between rates mean little, and no best rate can be named for BERT-base: the rates from 0.05 to 0.2 lie within 0.61 points of each other.
- **RoBERTa-large was not run,** so nothing here says whether the picture holds at the larger size. Its rows say not run rather than pending: about 15 hours per run is over the 12-hour session limit, and supervised does not fit a batch of 512 on two GPUs. The released models of that size are scored, which checks the evaluation but says nothing about our training.
- **The scores cover seven English STS test sets.** Sentences are cut at 32 tokens, which affects about 31% of a sample of the Wikipedia sentences, so longer inputs and other languages are not measured.
- **The gap between the original code and the port is unexplained.** Until it is understood, results from the two code paths are not directly comparable, and the ModernBERT comparison rests on the port alone.
- **Per-task differences are larger than the averages suggest.** Two rows are within 0.44 of the paper on the average while a single task is up to 1.52 away, so the average is the right summary only for the reproduction claim, not for a task-level comparison.
- **The evaluation is a snapshot of one library version.** The released models reproduce the paper within 0.01 on it, which is what makes the other numbers credible, but a different SentEval version could shift scores slightly.

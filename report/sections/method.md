# Method

## The contrastive objective

SimCSE trains an encoder with a contrastive loss (Gao et al., 2021). A training batch holds $N$ sentences $x_1, \dots, x_N$. Each sentence $x_i$ gets two vectors, $\mathbf{h}_i$ and $\mathbf{h}_i^{+}$, which should be close. The second vectors of the other sentences in the batch are the negatives. The loss for sentence $i$ is

$$\ell_i = -\log \frac{e^{\mathrm{sim}(\mathbf{h}_i, \mathbf{h}_i^{+})/\tau}}{\sum_{j=1}^{N} e^{\mathrm{sim}(\mathbf{h}_i, \mathbf{h}_j^{+})/\tau}}$$

Here $\mathrm{sim}$ is the cosine similarity and $\tau = 0.05$ is the temperature, which sets how sharply the loss separates close pairs from distant ones. The loss is a cross-entropy over the batch: for each sentence, the model has to pick its partner out of $N$ candidates.

The sentence vector is the last-layer vector of the first token, `[CLS]`. During training, one extra layer (a linear layer followed by tanh) is put on top of it. Unsupervised models drop this layer at test time, and supervised models keep it, as in the authors' setup.

## Dropout as data augmentation

In unsupervised SimCSE, both vectors come from the same sentence. Transformer encoders use dropout during training: each value in the embeddings, the attention weights and the outputs of the fully connected layers is set to zero with probability $p$, and the remaining values are scaled up by $1/(1-p)$. The pattern of zeros, the dropout mask, is drawn anew on every pass, so the same sentence passed twice gives two different vectors, $\mathbf{h}_i = f(x_i, z_i)$ and $\mathbf{h}_i^{+} = f(x_i, z_i')$, where $z_i$ and $z_i'$ are two masks. In the authors' code the two copies are encoded in one forward pass as separate rows of the batch, so each copy gets its own mask. This noise is the only augmentation: the words of the sentence stay the same.

In supervised SimCSE, $\mathbf{h}_i^{+}$ is the vector of a sentence that follows from $x_i$ in the NLI data. The vector $\mathbf{h}_i^{-}$ of a sentence that contradicts $x_i$ is added as an extra negative (a hard negative):

$$\ell_i = -\log \frac{e^{\mathrm{sim}(\mathbf{h}_i, \mathbf{h}_i^{+})/\tau}}{\sum_{j=1}^{N} \left( e^{\mathrm{sim}(\mathbf{h}_i, \mathbf{h}_j^{+})/\tau} + e^{\mathrm{sim}(\mathbf{h}_i, \mathbf{h}_j^{-})/\tau} \right)}$$

## The dropout experiments

The experiments follow the paper's Table 3. Only the dropout setting changes. The data, the seed (42) and all other training settings are those of unsupervised BERT-base (see Setup and compute).

- **Rates:** 0.0, 0.01, 0.05, 0.1, 0.15, 0.2 and 0.5. For BERT-base we set `hidden_dropout_prob` and `attention_probs_dropout_prob` to the rate. ModernBERT-base names its dropout settings differently, so we set `attention_dropout`, `embedding_dropout` and `mlp_dropout`. The rate is set in the model's configuration before the model is built, because dropout layers read it only when they are created.
- **Same mask for both copies** (the paper's "fixed 0.1"): the rate is 0.1, but each sentence is encoded once and the result is used for both copies, so $\mathbf{h}_i = \mathbf{h}_i^{+}$. This is the same as giving both copies one mask.
- **Code:** the authors' code has no switch for either setting, so we added the options `--dropout_p` and `--same_dropout_mask` to the original code and to our version for current libraries. Without them the original code behaves as before: 50 training steps gave the same loss at every step as the unchanged code, to the four decimals printed. We also checked that every dropout layer gets the rate and that the same-mask option gives identical vectors.
- **Scoring:** as in the paper, settings are compared on the development split of STS-B, using the best checkpoint of each run. Our GPU budget allows one seed per setting.
- **ModernBERT's best rate** is chosen by the development score alone: the highest score wins, and if two rates are within 0.2 points, the one closer to 0.1 is taken. This rule was fixed before the runs. ModernBERT is then trained with two more seeds at that rate and compared on the seven test sets with BERT-base trained by the same code, three seeds each.

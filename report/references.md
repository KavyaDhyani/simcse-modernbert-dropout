# References

## The paper we reproduce

- **SimCSE.** Tianyu Gao, Xingcheng Yao and Danqi Chen. 2021. *SimCSE: Simple Contrastive Learning of Sentence Embeddings.* EMNLP 2021, pages 6894–6910. [arXiv 2104.08821](https://arxiv.org/abs/2104.08821)

## Code

- **SimCSE code**, by the paper's authors, MIT licence. https://github.com/princeton-nlp/SimCSE, commit `102d450`.
- **SentEval**, the evaluation toolkit included in the SimCSE code. Alexis Conneau and Douwe Kiela. 2018. *SentEval: An Evaluation Toolkit for Universal Sentence Representations.* LREC 2018. [L18-1269](https://aclanthology.org/L18-1269/)
- **Transformers.** Thomas Wolf et al. 2020. *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020: System Demonstrations, pages 38–45. [2020.emnlp-demos.6](https://aclanthology.org/2020.emnlp-demos.6/)
- **PyTorch.** Adam Paszke et al. 2019. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019. [arXiv 1912.01703](https://arxiv.org/abs/1912.01703)

## Models

- **BERT.** Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova. 2019. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019, pages 4171–4186. [N19-1423](https://aclanthology.org/N19-1423/). Weights: [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)
- **RoBERTa.** Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer and Veselin Stoyanov. 2019. *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* [arXiv 1907.11692](https://arxiv.org/abs/1907.11692). Weights: [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base), [FacebookAI/roberta-large](https://huggingface.co/FacebookAI/roberta-large)
- **ModernBERT.** Benjamin Warner, Antoine Chaffin, Benjamin Clavié, Orion Weller, Oskar Hallström, Said Taghadouini, Alexis Gallagher, Raja Biswas, Faisal Ladhak, Tom Aarsen, Nathan Cooper, Griffin Adams, Jeremy Howard and Iacopo Poli. 2024. *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference.* [arXiv 2412.13663](https://arxiv.org/abs/2412.13663). Weights: [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)
- **Released SimCSE models**, used to check our scoring: [princeton-nlp on Hugging Face](https://huggingface.co/princeton-nlp)

## Data

All training and test files come from the SimCSE authors' release, [princeton-nlp/datasets-for-simcse](https://huggingface.co/datasets/princeton-nlp/datasets-for-simcse). Licences are listed in `data/README.md`. The release is built from:

- **Wikipedia**, English, CC BY-SA. The 1,000,000 sentences for unsupervised training.
- **SNLI.** Samuel R. Bowman, Gabor Angeli, Christopher Potts and Christopher D. Manning. 2015. *A large annotated corpus for learning natural language inference.* EMNLP 2015, pages 632–642. [D15-1075](https://aclanthology.org/D15-1075/)
- **MultiNLI.** Adina Williams, Nikita Nangia and Samuel R. Bowman. 2018. *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference.* NAACL 2018, pages 1112–1122. [N18-1101](https://aclanthology.org/N18-1101/)
- **STS12.** Eneko Agirre, Daniel Cer, Mona Diab and Aitor Gonzalez-Agirre. 2012. *SemEval-2012 Task 6: A Pilot on Semantic Textual Similarity.* Pages 385–393. [S12-1051](https://aclanthology.org/S12-1051/)
- **STS13.** Eneko Agirre, Daniel Cer, Mona Diab, Aitor Gonzalez-Agirre and Weiwei Guo. 2013. *\*SEM 2013 shared task: Semantic Textual Similarity.* Pages 32–43. [S13-1004](https://aclanthology.org/S13-1004/)
- **STS14.** Eneko Agirre et al. 2014. *SemEval-2014 Task 10: Multilingual Semantic Textual Similarity.* Pages 81–91. [S14-2010](https://aclanthology.org/S14-2010/)
- **STS15.** Eneko Agirre et al. 2015. *SemEval-2015 Task 2: Semantic Textual Similarity, English, Spanish and Pilot on Interpretability.* Pages 252–263. [S15-2045](https://aclanthology.org/S15-2045/)
- **STS16.** Eneko Agirre et al. 2016. *SemEval-2016 Task 1: Semantic Textual Similarity, Monolingual and Cross-Lingual Evaluation.* Pages 497–511. [S16-1081](https://aclanthology.org/S16-1081/)
- **STS-B.** Daniel Cer, Mona Diab, Eneko Agirre, Iñigo Lopez-Gazpio and Lucia Specia. 2017. *SemEval-2017 Task 1: Semantic Textual Similarity Multilingual and Crosslingual Focused Evaluation.* Pages 1–14. [S17-2001](https://aclanthology.org/S17-2001/)
- **SICK-R.** Marco Marelli, Stefano Menini, Marco Baroni, Luisa Bentivogli, Raffaella Bernardi and Roberto Zamparelli. 2014. *A SICK cure for the evaluation of compositional distributional semantic models.* LREC 2014, pages 216–223. [L14-1314](https://aclanthology.org/L14-1314/)

## Methods we use

- **Gradient checkpointing.** Tianqi Chen, Bing Xu, Chiyuan Zhang and Carlos Guestrin. 2016. *Training Deep Nets with Sublinear Memory Cost.* [arXiv 1604.06174](https://arxiv.org/abs/1604.06174)
- **Alignment and uniformity.** Tongzhou Wang and Phillip Isola. 2020. *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere.* ICML 2020. [arXiv 2005.10242](https://arxiv.org/abs/2005.10242)

## Compute

- **Kaggle Notebooks**, free Tesla T4 GPUs. https://www.kaggle.com

# Neural Collaborative Filtering on MovieLens 1M

I implemented and evaluated a deep learning movie recommender based on Neural Matrix Factorization (NeuMF), using the MovieLens 1M dataset. This project compares sampled ranking evaluation with full-catalog evaluation to examine how performance changes under a more demanding candidate set.

## Dataset and methodology

- 1,000,209 ratings from 6,040 users across 3,706 rated movies.
- Implicit feedback: every observed rating is treated as a positive interaction, not as a rating-regression target.
- Chronological leave-one-out split: 988,129 training interactions, 6,040 validation interactions, and 6,040 test interactions.
- Four sampled negatives per positive training interaction, regenerated each epoch with deterministic seeds.
- NeuMF combines Generalized Matrix Factorization (GMF) and a Multi-Layer Perceptron (MLP), using separate embeddings for each branch.

| Component | Configuration |
| --- | --- |
| GMF embedding dimensions | 16 |
| MLP embedding dimensions | 32 |
| MLP hidden layers | 32, 16, 8 (ReLU) |
| Output | Sigmoid |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Binary cross-entropy |
| Batch size | 1,024 |
| Model selection | Validation NDCG@10; best epoch: 8 |

## Experimental results

The selected model achieved validation NDCG@10 of 0.429398 and HR@10 of 0.719040. The following test metrics are taken from the supplied experiment outputs.

| Evaluation protocol | Precision@10 | HR@10 / Recall@10 | NDCG@10 | MRR | Mean positive rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sampled (1 positive + 99 negatives) | 0.067930 | 0.679305 | 0.401708 | 0.331816 | 11.17 |
| Full catalog | 0.007616 | 0.076159 | 0.038567 | 0.038753 | 358.53 |

The average candidate set increases from 100 to approximately 3,541 items in the full-catalog evaluation. The substantial drop highlights how evaluation design affects measured ranking performance. With one relevant test item per user, recall and hit rate are identical at the same cutoff.

![Training loss and validation ranking metrics](results/neumf_training_history.png)

![Sampled versus full-catalog ranking metrics](results/neumf_evaluation_comparison.png)

## Repository contents

```text
notebooks/  Original experiment notebook
models/     Saved NeuMF model (.keras)
results/    CSV metrics, training history, and figures
docs/       Academic report (public copy; student ID removed)
```

- [Experiment notebook](notebooks/Project_1_NCF_MovieLens_1M.ipynb)
- [Project report](docs/project_report.pdf)
- [Complete test metrics](results/final_test_metrics.csv)
- [Ranking summary](results/ranking_summary.csv)

## Reproducing the experiment

The original notebook was run in Google Colab using Python 3.13.15 and an NVIDIA T4 GPU. Open the notebook in Colab, select a GPU runtime and run its cells in order from a fresh session. It downloads MovieLens 1M from GroupLens and extracts it under `/content`. The dataset is not redistributed in this repository.

The recorded NumPy, pandas, TensorFlow and Keras versions are listed in `requirements.txt`. Matplotlib is listed without a version because its exact original version was not recorded. If your environment differs, install the dependencies in a compatible Python environment with `pip install -r requirements.txt`. The notebook uses Colab-specific paths; local execution requires adapting those paths and a notebook environment. The stored model and CSV outputs are included as experiment artifacts; the notebook saves weights and figures during execution. Numerical results may vary across hardware and library versions.

## Scope and limitations

This is an implementation study, not an exact reproduction of the original NCF paper. It uses implicit feedback, random initialization, sampled negatives and a temporal holdout per user. The notebook's epoch training sampler draws negatives with replacement, although the report describes unique negatives; the notebook is the authoritative record of the implementation. Full-catalog ranking is harder than ranking a sampled candidate set. No production deployment or baseline superiority is claimed.

## References

- He et al. (2017). Neural Collaborative Filtering. Proceedings of WWW 2017. [Paper](https://doi.org/10.1145/3038912.3052569).
- GroupLens Research. [MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/). Refer to the dataset provider's usage conditions.

## Author

Hossein Jandaghi

Academic research project — NeuMF implementation and evaluation.

No open-source license has been selected for this repository.

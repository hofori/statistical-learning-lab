# Statistical learning laboratory

New implementations inspired by selected exercises from [Machine-Learning](https://github.com/aries-source/Machine-Learning) and [Streamlit-Demo](https://github.com/aries-source/Streamlit-Demo). No unsupported historical performance claims.

![ROC comparison](results/cancer_roc.png)
![Bandit simulation](results/bandit_regret.png)

- **Classification:** logistic regression, KNN, RBF SVM, random forest, and majority baseline on the Wisconsin diagnostic dataset supplied by scikit-learn. Malignant is positive. This differs from the old nine-feature exercise.
- **Sentiment:** optional restaurant review TSV (`Review`, `Liked`), bag-of-words multinomial Naive Bayes and logistic regression. Fit vocabulary inside training folds, use probability-based ROC.
- **Churn:** optional CSV (`Exited` and complete predictors); drop identifiers, encode/scale within folds, compare logistic regression and MLP.
- **Bandits:** simulated independent Bernoulli rewards for 10 arms; compare random, UCB1 and Thompson sampling over repeated trials using cumulative pseudo-regret.

```sh
pip install -r requirements.txt
python benchmark.py
python bandits.py
python -m pytest -q
streamlit run app.py
# Supply locally obtained, permitted datasets for optional experiments:
python benchmark.py --task sentiment --csv data/Restaurant_Reviews.tsv
python benchmark.py --task churn --csv data/Churn_Modelling.csv
```

Stratified 75/25 split reserves test observations; five-fold stratified CV uses training observations only. Fixed settings are demonstration choices. Do not select models using test metrics. Original scripts had course-style examples, hard-coded paths and some unresolved merge markers; the new code is not a wholesale migration of tutorials or datasets. [Dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html). Not a medical or HR decision tool. Synthetic bandit experiments are not evidence of real advertising performance.

## Reproduced result

The held-out diagnostic dataset benchmark yielded ROC AUC 0.996 for logistic regression, 0.986 for KNN, 0.997 for RBF SVM and 0.995 for random forest. These are single-split illustrative metrics, not clinical validation. See `results/cancer_metrics.csv`. In the separate simulated bandit experiment, mean cumulative pseudo-regret over 1,000 rounds (30 replications) was 75.73 for random, 67.22 for UCB1 and 46.86 for Thompson sampling; results depend on the simulated probabilities and seed.

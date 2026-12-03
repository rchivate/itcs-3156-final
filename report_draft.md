# Predicting Credit Card Default with Logistic Regression, Random Forest, Gradient Boosting, and a Neural Network

**Author:** YOUR NAME  |  **Course:** ITCS XXXX  |  **Instructor:** Dr. YOUR INSTRUCTOR  |  **Date:** December 2026

> **How to use this draft.** Numbers below come from my run of the notebook (seed 42, scikit-learn 1.9). Your run should match closely, but copy the exact values from your own `results/*.csv` files before submitting. Figure names refer to files in `figures/`. Replace every `YOUR ...` placeholder. Delete this box.

---

## 1. Introduction

Credit-card issuers must decide whom to approve and how much risk to accept. Approving a customer who later defaults causes a direct financial loss, while rejecting a reliable customer loses revenue. Machine learning can rank customers by default risk using demographics, credit history, and transaction behaviour.

This project builds and compares several classifiers on a Kaggle credit-card customer dataset (10,000 customers, 22 predictors) to predict the binary target `Defaulted`. The goals are to (1) explore and clean the data, (2) compare at least two ML algorithms with a clear rationale, (3) evaluate them with metrics suited to an imbalanced problem, and (4) analyse whether the models behave as expected and how they could be improved.

Credit risk with class imbalance has been studied with logistic regression, SVMs, tree ensembles, and deep networks, and results often show that simple models stay competitive on tabular data (Hosmer et al.; Breiman). This project follows that line, adding a cost-sensitive analysis, because the cost of a missed defaulter is typically higher than the cost of a rejected good customer (Elkan).

## 2. Data

### 2.1 Description

| Property | Value |
|---|---|
| Source | Kaggle, *Credit Card Dataset* (YOUR DATASET URL, AUTHOR, YEAR) |
| Samples | 10,000 customers |
| Features | 22 (18 numeric, 4 categorical) after dropping `Customer_ID` |
| Target | `Defaulted` (1 = default): 3,451 defaults (34.5%), 6,549 non-defaults |
| Missing values | none |
| Duplicate rows / IDs | none |

Feature groups: **demographics** (Age, Gender, Marital_Status, Education_Level, Employment_Status, Annual_Income); **credit history** (Credit_Score, Number_of_Credit_Lines, Credit_Utilization_Ratio, Debt_To_Income_Ratio, Number_of_Late_Payments, Tenure_in_Years); **transaction behaviour** (Total_Transactions_Last_Year, Total_Spend_Last_Year, Total_Transactions, Avg/Max/Min_Transaction_Amount, Fraud_Transactions, Unique_Merchant_Categories, Unique_Transaction_Cities); and **value** (CLV).

### 2.2 Exploratory analysis

*(Insert Figures 01–06.)*

- **Class balance (Fig. 01).** About 35% of customers default, so a model that always predicts "no default" reaches 65.5% accuracy. Accuracy is therefore a misleading metric; ROC-AUC, PR-AUC, precision, recall, and F1 are used instead.
- **Distributions (Fig. 02).** Most numeric features are roughly uniform or bell-shaped. Spend and transaction-amount variables are right-skewed.
- **Categorical features (Fig. 03).** Default rates are almost identical across gender, marital status, education, and employment status, so demographics carry little signal.
- **Feature vs. target (Fig. 04, Mann-Whitney tests).** `Credit_Utilization_Ratio` stands out: the mean is 0.62 for defaulters vs. 0.44 for non-defaulters (p < 10^-190). `Number_of_Late_Payments` (0.96 vs. 1.09 mean, p < 10^-4) and `Credit_Score` (649.8 vs. 646.6, p < 10^-3) differ significantly but modestly. The other 15 numeric features show no significant difference (p > 0.2).
- **Utilization (Fig. 05).** Default rate rises steadily with utilization, from about 18% in the lowest quintile to about 54% in the highest.
- **Correlations (Fig. 06).** Features are nearly uncorrelated with each other (no multicollinearity problem). Only utilization has a notable correlation with the target (r ≈ 0.30).
- **Quality checks.** No logically impossible values (min ≤ avg ≤ max for transactions; ratios within [0, 1]). However, **2,286 customers have `Tenure_in_Years` greater than `Age − 18`**, which is implausible for real customers and suggests the data are synthetic or simulated. Tenure is not predictive, so these rows were kept, and this is noted as a limitation.

### 2.3 Preprocessing

| Step | Decision | Reason |
|---|---|---|
| Drop `Customer_ID` | Yes | Identifier with no predictive meaning |
| Missing values | None present; a median / most-frequent imputer is still in the pipeline | Makes the pipeline safe for new data |
| Categorical encoding | One-hot (binary features as a single column) | No natural order; at most 4 levels |
| Scaling | `StandardScaler` on numeric features | Needed for logistic regression and the MLP; harmless for trees |
| Outliers | Kept | Extreme values (e.g., very high spend) are plausible, not errors; tree models are robust |
| Feature engineering | 5 ratio features tested (spend per transaction, spend-to-income, late payments per year, utilization × DTI, credit score × (1 − utilization)) | Did not improve results (Section 4.2), so the final models use the raw features |
| Split | Stratified 80/20 train/test (8,000 / 2,000), then 5-fold stratified CV inside the training set | Preserves the 34.5% default rate; test set untouched until the end |
| Leakage control | All transformers inside a scikit-learn `Pipeline` | Fit on training folds only |

## 3. Methods

All models were implemented with scikit-learn (Pedregosa et al.).

1. **Dummy classifier (prior).** A sanity-check floor (ROC-AUC = 0.5).
2. **Logistic Regression.** The standard credit-scoring baseline. It models P(default) = 1 / (1 + e^-(β₀ + Σβᵢxᵢ)) and is fit by maximum likelihood with L2 regularization. Its coefficients are directly interpretable as odds ratios, and its probabilities tend to be well calibrated (Hosmer et al.).
3. **Random Forest.** An ensemble of decision trees, each trained on a bootstrap sample with random feature subsets, averaged by vote. It captures non-linearities and interactions, is robust to outliers and unscaled data, and provides feature importance (Breiman).
4. **Histogram Gradient Boosting.** Trees are added sequentially, each fitting the errors of the ensemble so far (Friedman). It is typically the strongest family on tabular data, so it is the natural "challenger".
5. **Multi-layer perceptron (MLP).** A feed-forward network (ReLU hidden layers, early stopping, Adam) to test whether a flexible non-linear learner helps at this sample size.

**Class imbalance.** Handled by `class_weight="balanced"` (LR, RF, GB), by decision-threshold tuning, and by a cost-sensitive analysis. (The scikit-learn MLP has no class-weight option.)

**Hyper-parameter tuning.** Randomised search with 3-fold CV optimising ROC-AUC (LR: C; RF: trees, depth, leaf size, max features; GB: learning rate, depth, leaves, leaf size, L2, iterations; MLP: layer sizes, alpha, learning rate).

**Metrics.** ROC-AUC and PR-AUC (threshold-free ranking quality), plus accuracy, precision, recall, F1 at a threshold, and the Brier score for probability quality.

## 4. Results

### 4.1 Cross-validation with default settings (5-fold, training set)

| Model | Weights | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Dummy | none | 0.500 | 0.345 | 0.655 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | none | 0.690 | 0.507 | 0.675 | 0.547 | 0.335 | 0.416 |
| Random Forest | none | 0.684 | 0.493 | 0.663 | 0.528 | 0.228 | 0.318 |
| Gradient Boosting | none | 0.668 | 0.477 | 0.658 | 0.508 | 0.308 | 0.383 |
| MLP | none | 0.683 | 0.495 | 0.668 | 0.538 | 0.291 | 0.376 |
| Logistic Regression | balanced | 0.690 | 0.507 | 0.640 | 0.485 | 0.657 | 0.558 |
| Random Forest | balanced | 0.685 | 0.492 | 0.641 | 0.485 | 0.630 | 0.548 |
| Gradient Boosting | balanced | 0.667 | 0.483 | 0.635 | 0.477 | 0.588 | 0.527 |

*(Insert Fig. 07.)* Fold-to-fold standard deviation of ROC-AUC is about 0.01, so differences smaller than about 0.01 between models are not meaningful.

Balanced weights leave the ranking quality (AUC) unchanged but shift the operating point: recall rises from about 0.2–0.3 to about 0.6–0.65 while accuracy drops slightly (for logistic regression, 67.5% → 64.0%).

### 4.2 Feature engineering and ablation

Adding the five engineered features changed CV ROC-AUC by less than 0.001 for LR (0.6898 → 0.6896) and RF (0.6846 → 0.6839) and lowered it for Gradient Boosting (0.667 → 0.660). They were not retained.

Ablation with logistic regression (5-fold CV ROC-AUC):

| Feature set | ROC-AUC |
|---|---|
| Utilization only | 0.689 |
| Credit-history features (5) | 0.694 |
| Demographics only | 0.498 |
| Transaction behaviour only | 0.491 |
| All features | 0.690 |

**Almost all of the predictive power comes from `Credit_Utilization_Ratio`.** Demographic and transaction features perform at chance level on their own.

### 4.3 Tuned models on the held-out test set (threshold 0.5)

| Model | Best CV AUC | Test ROC-AUC | Test PR-AUC | Accuracy | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|---|---|
| Dummy | 0.500 | 0.500 | 0.345 | 0.655 | 0.000 | 0.000 | 0.000 | 0.226 |
| Logistic Regression | 0.690 | 0.657 | 0.481 | 0.613 | 0.454 | 0.614 | 0.522 | 0.231 |
| Random Forest | 0.695 | 0.662 | 0.487 | 0.567 | 0.424 | 0.710 | 0.531 | 0.232 |
| Gradient Boosting | 0.694 | **0.663** | 0.486 | 0.586 | 0.435 | 0.670 | 0.527 | 0.231 |
| MLP | 0.681 | 0.649 | 0.454 | 0.651 | 0.491 | 0.335 | 0.398 | 0.215 |

Tuned hyper-parameters: LR C = 0.0013 (strong regularization); RF max_depth = 4, min_samples_leaf = 46, 369 trees, max_features = 0.5; GB learning rate 0.047, max_depth 3, 83 iterations, min_samples_leaf 165; MLP (128, 64) units. *(Insert Figs. 08–09.)*

Test AUCs (0.649–0.663) are about 0.03 lower than CV AUCs (0.68–0.695). This is within what a 2,000-sample test set can produce by chance, and not a sign of serious overfitting (Fig. 15 learning curve: the train/validation gap closes as data grow).

### 4.4 Threshold tuning

Choosing the F1-optimal threshold on out-of-fold training predictions (not on the test set) gave thresholds of 0.43–0.45 and test results:

| Model | Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.43 | 0.415 | 0.764 | 0.538 | 0.548 |
| Random Forest | 0.45 | 0.424 | 0.755 | 0.543 | 0.562 |
| Gradient Boosting | 0.43 | 0.419 | 0.772 | 0.544 | 0.553 |

### 4.5 Cost-sensitive analysis

Total test-set cost = (cost ratio × missed defaulters) + wrongly rejected good customers, with the threshold chosen on out-of-fold training predictions. The two trivial policies cost: approve everyone = 690 × ratio; reject everyone = 1,310. *(Insert Fig. 10.)*

| FN:FP cost | Best trivial policy | Logistic Regression | Random Forest | Gradient Boosting |
|---|---|---|---|---|
| 1:1 | 690 | 677 | 670 | 667 |
| 2:1 | 1,310 | 1,065 | 1,046 | 1,052 |
| 5:1 | 1,310 | 1,282 | 1,292 | 1,317 |
| 10:1 | 1,310 | 1,306 | 1,311 | 1,309 |

Compared with the default 0.5 threshold, tuning the threshold cuts cost sharply at high cost ratios (e.g., LR at 10:1: 3,169 → 1,306). But the models beat the best trivial policy by only about 19% at 2:1, and not meaningfully at 5:1 and 10:1. At 1:1 the saving is also small.

### 4.6 Interpretation

*(Insert Figs. 11–14.)*

- **Logistic regression.** One standard deviation increase in utilization multiplies the odds of default by about 1.63. Late payments have an odds ratio of about 1.10. All other coefficients are close to 1.
- **Permutation importance (test set).** Utilization dominates (AUC drop ≈ 0.146–0.148 for RF/GB), followed by late payments (≈ 0.016–0.019). Everything else is about 0.
- **Partial dependence.** The effect of utilization on predicted default risk is increasing and smooth.
- **Calibration / error analysis.** Because of the balanced class weights, predicted probabilities are inflated (e.g., mean predicted probability 0.51 in the middle utilization quintile vs. an observed default rate of 0.33). The error rate at 0.5 is highest in the middle and upper-middle quintiles (52% and 60%), where predicted risk and actual risk are least separable. The MLP, trained without weights, has the best Brier score (0.215).

## 5. Discussion

**Does the model perform as expected?** Partly. All models beat the dummy baseline and agree on the main driver of default (utilization), which is consistent with domain knowledge. But the overall predictive power is modest (test ROC-AUC ≈ 0.65–0.66), lower than many published credit-scoring studies report on real portfolios (verify with your own cited sources before claiming a number).

**Why do all models perform alike?** The ablation shows that one feature carries essentially all the signal. When the relationship is mostly monotone in one variable, a regularized logistic regression captures it as well as a gradient-boosted ensemble; more flexible models mostly fit noise. Tuning pushed RF and GB toward shallow, heavily regularized trees, a sign that complexity does not help. The MLP offers no benefit either.

**Which model should be chosen?** Differences in AUC (≤ 0.006) are smaller than the CV noise (≈ 0.01). Logistic regression is therefore the most defensible choice for a lender: it is as accurate as the alternatives within noise, interpretable, and easy to audit. If maximum recall is required, Gradient Boosting at a lowered threshold is a valid alternative.

**Class imbalance.** With 35% positives, imbalance is moderate. Class weights and threshold tuning change the operating point, not the underlying ranking ability.

**Limitations.** The data appear to be synthetic (implausible tenure values, near-zero correlations between features, near-uniform distributions). Many "realistic" signals (income, credit score, DTI, fraud counts) are unrelated to default, so conclusions may not transfer to real portfolios. Single train/test split; test set of 2,000 customers gives an AUC uncertainty of about ±0.015. No fairness audit.

**Potential improvements.**
- Richer data: payment history over time, bureau data, bank-account behaviour.
- Imbalance methods such as SMOTE or under-sampling, compared against class weights.
- Gradient boosting libraries (XGBoost / LightGBM) with Bayesian optimization; stacking.
- Repeated CV and confidence intervals (bootstrap) for model comparison.
- Fairness checks across gender and marital status.
- Probability calibration (Platt scaling / isotonic) after class weighting.

## 6. Conclusions

I built a complete pipeline for credit-card default prediction on 10,000 customers and compared four learners plus a baseline. Credit utilization is by far the dominant predictor; late payments add a little; demographic and transaction features add nothing detectable. All learners reach a similar test ROC-AUC of about 0.65–0.66, so a regularized logistic regression is the preferred model for its simplicity and interpretability. Class weighting and threshold tuning raise recall to about 0.76–0.77, and the cost analysis shows the models help mainly when a missed default is not much more expensive than a wrongful rejection.

**What I learned.** (1) Always compare against a trivial baseline and look at accuracy together with recall and precision. (2) EDA and ablation reveal *why* models behave as they do. More complex models do not help when the signal is concentrated in one feature. (3) Thresholds should be chosen using out-of-fold predictions and business costs, not defaults. (4) Pipelines prevent data leakage. (5) Data-quality checks can expose that a dataset is synthetic, which limits real-world conclusions. *(Add one or two personal learnings, e.g., team/time management.)*

## 7. Acknowledgement

*(Edit to match how you actually worked; follow your instructor's example slides.)* I used the Kaggle Credit Card Dataset by YOUR DATASET AUTHOR. The scikit-learn, pandas, NumPy, Matplotlib, and Seaborn libraries were used for modelling and plotting. I used an AI assistant (Claude, Anthropic) to help draft the Jupyter notebook pipeline, outline the report, and suggest analyses, and GitHub Copilot to create repository files. I reviewed, ran, and verified all code and results and wrote the final interpretation myself.

## 8. Source Code

GitHub: https://github.com/YOUR-USERNAME/YOUR-REPO  *(make sure the repository is public)*

## References (MLA 9)

Breiman, Leo. "Random Forests." *Machine Learning*, vol. 45, no. 1, 2001, pp. 5–32.

Elkan, Charles. "The Foundations of Cost-Sensitive Learning." *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, vol. 2, Morgan Kaufmann, 2001, pp. 973–978.

Friedman, Jerome H. "Greedy Function Approximation: A Gradient Boosting Machine." *The Annals of Statistics*, vol. 29, no. 5, 2001, pp. 1189–1232.

Harris, Charles R., et al. "Array Programming with NumPy." *Nature*, vol. 585, 2020, pp. 357–362.

Hosmer, David W., et al. *Applied Logistic Regression*. 3rd ed., Wiley, 2013.

Hunter, John D. "Matplotlib: A 2D Graphics Environment." *Computing in Science & Engineering*, vol. 9, no. 3, 2007, pp. 90–95.

McKinney, Wes. "Data Structures for Statistical Computing in Python." *Proceedings of the 9th Python in Science Conference*, 2010, pp. 56–61.

Pedregosa, Fabian, et al. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research*, vol. 12, 2011, pp. 2825–2830.

Saito, Takaya, and Marc Rehmsmeier. "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, vol. 10, no. 3, 2015, e0118432.

Waskom, Michael L. "seaborn: Statistical Data Visualization." *Journal of Open Source Software*, vol. 6, no. 60, 2021, p. 3021.

YOUR DATASET AUTHOR. *Credit Card Dataset*. Kaggle, YEAR, YOUR DATASET URL. Accessed DATE.

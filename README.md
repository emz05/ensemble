> Documentation written with AI assistance. All analysis, code, and results are the author's own work.

# Decision Tree and Ensemble Classification

Supervised learning analysis across two datasets, Titanic survival prediction and food category classification. The project examines how decision tree depth, training set size, pruning, bagging, and random forests each affect model accuracy and generalization.

---

## Project Structure

```
.
├── P1.ipynb       # Titanic: full tree feature selection, data split tradeoffs, pruning
├── P2.ipynb       # Food: bagged tree and random forest accuracy and feature importance
├── Titanic-Dataset.csv     # Titanic passenger records with survival labels
├── foods_train.csv         # Nutritional features of food items (training split)
├── foods_val.csv           # Nutritional features of food items (validation split)
├── foods_test.csv          # Held-out test set for final prediction submission
└── README.md
```

---

## Datasets

### Titanic (`Titanic-Dataset.csv`)
Passenger records from the Titanic disaster. Target variable is `Survived` (0 = did not survive, 1 = survived).

Key preprocessing steps performed in the notebook:
- Title extracted from the `Name` field using `nameparser` (Mr., Miss., Mrs., Master., Dr., Rev., Misc)
- Deck letter extracted from `Cabin`; missing values filled with `'U'` (unknown)
- Missing `Age` values imputed with the column median
- `PassengerId`, `Ticket`, `Cabin`, and `Name` dropped
- Categorical columns (`Deck`, `Title`, `Sex`, `Embarked`) label-encoded with `sklearn.preprocessing.LabelEncoder`

### Food Nutrition (`foods_train.csv`, `foods_val.csv`, `foods_test.csv`)
Per-100g nutritional profiles of USDA food items. Target variable is `FdGrp_CD` (food group category code).

Key preprocessing steps performed in the notebook:
- Identifier and description columns dropped: `Unnamed: 0`, `FdGrp_CD`, `FdGrp_Desc`, `NDB_No`, `Shrt_Desc`, `GmWt_Desc1`, `GmWt_Desc2`
- All remaining numerical features z-score standardized using `StandardScaler` fit on training data only; same scaler applied to validation and test sets

---

## Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn nameparser scipy
```

| Package | Usage |
|---|---|
| `scikit-learn` | `DecisionTreeClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `LabelEncoder`, `StandardScaler`, `train_test_split`, `accuracy_score` |
| `nameparser` | Parsing passenger titles from the Titanic `Name` field |
| `numpy` / `pandas` | Data manipulation |
| `matplotlib` / `seaborn` | Visualization |
| `scipy` | Not used directly in these notebooks but listed as an import in P1 |

Python ≥ 3.8 required.

---

## Notebooks

### P1 — Titanic Decision Trees (`P1.ipynb`)

#### Part 1 — Feature Selection via Full Tree at Varying Depths

A full `DecisionTreeClassifier` is trained on the entire preprocessed dataset at depths 1 through 9 (matching the number of features). The feature selected at each split is tracked to observe what the model prioritizes as complexity increases.

Key findings by depth:

| Depth | New feature(s) introduced | Training accuracy |
|---|---|---|
| 1 | Sex | 79% |
| 2 | Pclass (female branch), Deck (male branch) | 79% (no gain) |
| 3 | Age, Fare, Title | 82% |
| 4–9 | Additional splits including Title (encodes gender, rank, marital status) | 84% → 92% |

The stagnation at depth 2 is notable: Pclass and Deck are highly correlated with Sex and add no information gain on the misclassified samples. At depth 3, the pure-survival node for young male children (survival probability 100%) corroborates historical evacuation priority of women and children. Beyond depth 5, accuracy increments shrink while node count grows exponentially — a textbook signal of memorization over generalization.

#### Part 2 — Tradeoffs across Data Splits

An unpruned `DecisionTreeClassifier` is trained across 19 training/validation split ratios ranging from 5/95 to 95/4. Each ratio is repeated 100 times with different random seeds; training and validation accuracy distributions are visualized as boxplots.

Training accuracy: near 1.0 across all ratios, as expected for an unpruned tree that memorizes its training set. Slight median decrease at larger training fractions reflects the greater diversity of data being harder to fully memorize.

Validation accuracy: starts around 0.71 median at 5/95 with a wide IQR (high variance from small, unrepresentative training sets). Stabilizes and narrows between roughly 30/70 and 65/35 as the training set becomes more representative. Above 65/35, variance increases again — this time because the shrinking validation set makes the accuracy estimate itself unreliable (a single misclassification has a larger proportional impact).

#### Part 3 — Pruning Effects on Accuracy

Cost-complexity pruning (`ccp_alpha`) is applied across 100 repetitions of a 50/50 split. For each alpha, the resulting tree's node count, training accuracy, and validation accuracy are recorded. Results are averaged per unique node count.

Validation accuracy peaks at approximately 10–15 nodes, identifying the bias-variance optimum for this dataset. Training accuracy continues increasing monotonically. The growing gap beyond 15 nodes confirms overfitting. The pruning curve is saved as `acc.svg`.

---

### P2 — Food Ensemble Methods (`P2.ipynb`)

Compares `BaggingClassifier` and `RandomForestClassifier` for multi-class food category prediction. Ensemble sizes range from 1 to 100 trees in steps of 5 (plus n=1). A held-out test set is used for final submission.

#### Part 1 — Bagged Tree Accuracy

`BaggingClassifier` wrapping a `DecisionTreeClassifier` (default depth, no pruning).

- Training accuracy: starts at 0.93 with 1 tree and saturates near 1.0 by ~20 trees
- Validation accuracy: rises from 0.79 to ~0.87 by 25 trees, then plateaus and fluctuates in the high 0.80s
- No downward trend is observed as ensemble size grows, demonstrating bagging's variance-reduction property without inducing overfitting

The persistent ~13% gap between training and validation reflects irreducible bias — bagging averages out high-variance trees but cannot correct systematic errors shared across all trees.

#### Part 2 — Bagged Tree Feature Importance

Gini-based feature importance is averaged across the ensemble at each tree count and visualized as a heatmap (features × number of trees).

With a single tree, importance scores are unstable (Folate DFE appears dominant by chance). By 10–20 trees, scores converge to a stable ranking. Stabilized top features: **Carbohydrate, Vitamin C, Sodium, Energy Kcal, Water**. Carbohydrate is the most dominant: it cleanly separates carb-heavy categories (Baked Products, Sweets, Fruits, Breakfast Cereals) from meat-heavy categories (Beef, Pork, Poultry, Finfish) in a single split, eliminating half the class possibilities immediately. Bottom-ranked features (Lycopene, Alpha Carotene) are carotenoids present only in a small subset of colorful plants and contribute negligible discriminating power across the full dataset.

#### Part 3 — Random Forest Accuracy and Feature Importance

`RandomForestClassifier` uses the same tree count schedule. At each split, only a random subset of features is considered (sklearn default: √n_features for classification).

- Validation accuracy: peaks at ~0.93 at 38 trees, compared to 0.87 for bagging — a meaningful improvement (~6 percentage points)
- The improvement comes from decorrelating the trees: when Carbohydrate is excluded from a given split by the feature subsample, other informative features (Lipid Tot, FA Mono) must be used, revealing structure bagging misses
- Feature importances: Carbohydrate remains dominant but its score is lower than in bagging; Lipid Tot and FA Mono rise in rank. Convergence occurs at ~25 trees, same as bagging

**Final model:** `RandomForestClassifier(n_estimators=38, random_state=42)` trained on the combined train+validation set and evaluated on `foods_test.csv`. Predictions saved to `c3_pred.csv`.

---

## Key Findings Summary

| Analysis | Finding |
|---|---|
| Single decision tree | Sex is the dominant Titanic survival predictor (Gini impurity minimized at root); training accuracy 79% from this split alone |
| Tree depth vs. accuracy | Depth 2 adds no accuracy gain (Pclass/Deck correlated with Sex); meaningful gains start at depth 3 |
| Overfitting | Full unpruned tree reaches 92% training accuracy at depth 9 via memorization |
| Pruning optimum | Validation accuracy peaks at ~10–15 nodes; beyond this, overfitting dominates |
| Data split tradeoffs | Low training ratios → high variance; high training ratios → unreliable validation estimate |
| Bagging | Reduces variance vs. single tree; validation saturates ~0.87, no overfitting as trees increase |
| Random Forest vs. Bagging | +~6pp validation accuracy; feature subsampling forces tree diversity and surfaces secondary predictors |
| Top food predictors | Carbohydrate (primary), Vitamin C, Sodium, Energy Kcal, Water (stable after ~20 trees) |

---

## Reproducing the Analysis

1. Place `Titanic-Dataset.csv`, `foods_train.csv`, `foods_val.csv`, and `foods_test.csv` in the project root.
2. Install dependencies (see above).
3. Run `ji_emily_p1.ipynb` for the Titanic analysis. Tree visualizations are saved as `{depth}.svg`, boxplots as `train_box.svg` and `validation_box.svg`, and the pruning curve as `acc.svg`.
4. Run `ji_emily_p2.ipynb` for the food ensemble analysis. The final test predictions are written to `c3_pred.csv`.

Notebooks are independent of each other and can be run in either order.

---

## Limitations

- **Label encoding introduces ordinal artifacts.** `LabelEncoder` assigns integers arbitrarily to nominal categories (e.g., Sex, Deck, Embarked). Decision trees are invariant to monotone feature transformations, so the ordering does not affect split logic, but the encoded values would be misleading for any linear model. This is not an issue here, but worth noting if the preprocessed data is reused.
- **Age imputation with global median.** Missing ages are replaced with the single dataset-wide median. This ignores the known correlation between title (e.g., Master. vs. Mr.) and age, which could be exploited for a more accurate imputation.
- **Training accuracy on full dataset (Part 1).** The full-tree analysis in P1 Part 1 trains and evaluates on the same data with no held-out set. The reported accuracy figures (79%–92%) are training accuracies, not generalization estimates.
- **Food scaler fitted on training data only.** This is methodologically correct. The same `StandardScaler` is applied to validation and test sets via `.transform()` (not `.fit_transform()`), preventing data leakage.
- **Fixed `random_state=42` for tree fitting.** Ensemble results in P2 are deterministic given the fixed seed. The 100-repetition experiment in P1 uses `random_state=i` across iterations, which correctly samples different splits.

---

## References

- Buitinck, L., et al. (2013). API design for machine learning software: experiences from the scikit-learn project. *ECML PKDD Workshop*. https://arxiv.org/abs/1309.0238
- Hunter, J. (2003). Matplotlib API Reference. https://matplotlib.org/stable/api/index.html
- Waskom, M. (2013). Seaborn API Reference. https://seaborn.pydata.org/api.html
- Allen, D. (2021). Using pandas' `contains()` method to filter a DataFrame column. https://deallen7.medium.com/using-pandas-contains-method-to-filter-a-dataframe-column-for-specific-words-or-phrases-7567e7dcebb8
- Pulse, M. (2024). Handling categorical features in decision trees. https://medium.com/@jangdaehan1/handling-categorical-features-in-decision-trees-a-comprehensive-guide-to-supervised-learning-with-c1bfa1783ea7
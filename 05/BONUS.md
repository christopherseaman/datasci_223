# Week 05 optional material

The original notebooks are supplemental explorations. They use additional datasets and may download packages or data. The three notebooks linked in the lecture teach the assignment workflow.

- [Forest cover](demo/01_forest_cover_classification.ipynb) compares logistic regression across stratified folds. Randomly sampled patches do not test generalization to a new forest.
- [Simpsons classification](demo/01_simpsons_classification.ipynb) adds LightGBM and pixel attribution. Run from the local demo folder so the requirements file is available.
- [PneumoniaMNIST](demo/02_pneumonia_classification.ipynb) illustrates ROC plots on archived chest radiographs. As an exercise, identify which rows influence scaling and model choice and refactor both decisions to use the validation protocol.
- [DermaMNIST](demo/03_dermamnist_imbalanced.ipynb) explores SMOTE and compares accuracy with macro F1. If you use resampling for model selection, apply it inside the training folds.

The additional notebooks illustrate boosted trees, synthetic oversampling and feature attribution. Their image results are educational benchmark results. They do not establish clinical performance.

## Boosted trees

A forest averages trees fit on different samples. Gradient boosting fits a sequence of trees, adding each tree to improve the current model's loss. Smaller learning rates give each new tree less influence. Compare the resulting pipeline with logistic regression and a forest on the same validation cases. Choose settings before test evaluation.

![Diagram of a sequence of boosted trees](media/xgboost.png)

| Estimator | Example settings | What to check |
| :--- | :--- | :--- |
| `XGBClassifier` | `n_estimators=100, learning_rate=0.1, max_depth=3` | Validation ranking and time to fit |
| `LGBMClassifier` | `n_estimators=100, learning_rate=0.1, num_leaves=15` | Validation ranking and behavior on rare examples |

## Pixel importance

The Simpsons notebook reshapes fitted weights or tree importances into an image so you can compare them with actual examples. Importance measures describe the fitted model's reliance on inputs. When nearby pixels vary together, they can share or substitute for importance. Before assigning a story to an importance map, inspect several errors and change one input region on validation to check whether the scores respond.

| Method | Question |
| :--- | :--- |
| Logistic coefficients | Which scaled inputs move the score toward a class under the fitted linear model? |
| Permutation importance on validation | How does the chosen metric change if one input is shuffled? |
| SHAP | Which feature contributions explain a specific prediction relative to a reference? |

## Synthetic oversampling

SMOTE adds examples by interpolating between nearby minority examples in feature space. An interpolated pixel vector can look unlike any actual image. Compare against class weighting and report per-class recall and support.

![A synthetic sample between neighboring minority examples](media/smote.png)

Use an imbalanced-learn pipeline when comparing with cross-validation. Its sampler runs on each training fold before fitting the model. Keep validation and test at their original class proportions so their alert and error counts remain interpretable.

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier

candidate = make_pipeline(
    SMOTE(random_state=42),
    RandomForestClassifier(n_estimators=100, random_state=42),
)
```

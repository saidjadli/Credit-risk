# Credit Risk — Data Understanding Report

## 1. Business Objective

The objective of this project is to develop an end-to-end machine learning system that estimates the probability of payment difficulties associated with credit applications.

The system is intended as an educational and explainable decision-support prototype rather than an autonomous lending decision system.

## 2. Dataset Overview

**Source:** Home Credit Default Risk

- Labeled applications: 307,511
- Unlabeled applications: 48,744
- Total columns: 122
- Candidate input features: 120
- Numerical features: 104
- Text-based categorical features: 16
- Binary features: 36

The main application table will be enriched with historical credit information during the feature engineering phase.

## 3. Data Quality Assessment

The preliminary data audit identified 9,152,465 explicit missing values, representing approximately 24.40% of all dataset cells.

A total of 67 columns contain missing values, including 41 columns with a missing rate greater than 50%.

No duplicate rows or duplicate application identifiers were detected. No violations were detected for the seven exploratory business consistency rules.

### Key Findings

- Missing car age is primarily structural because non-car owners do not have a corresponding vehicle age.
- Missing occupation information is strongly associated with income type.
- The employment duration variable contains 55,374 occurrences of the special value 365243.
- Several housing-related variables exhibit substantial missingness.
- Financial variables contain extreme observations that require further analysis.
- Statistical outliers are not automatically considered invalid observations.

## 4. Target Understanding

The target variable represents payment difficulties according to the definition provided by Home Credit.

| Class | Count | Percentage |
|---|---:|---:|
| 0 — Other cases | 282,686 | 91.93% |
| 1 — Payment difficulties | 24,825 | 8.07% |

The imbalance ratio is approximately 11.39:1.

A descriptive majority-class baseline achieved 91.93% accuracy but failed to identify any positive observations.

Consequently, accuracy alone is insufficient for evaluating model performance.

The evaluation strategy will prioritize ROC-AUC and Average Precision, complemented by recall, precision, calibration metrics and simulated business costs.

## 5. Data Leakage Assessment

The prediction time is defined as the point at which the credit application and proposed financing conditions are available, before the final credit decision and disbursement.

The target variable and application identifier must be excluded from model inputs.

The preliminary leakage audit produced the following results:

- Likely available: 11 columns
- Requires verification: 36 columns
- Pending review: 73 columns
- Excluded from model inputs: 2 columns

External scores, historical features and financing conditions require further assessment of their availability at prediction time.

All learned preprocessing parameters will be fitted exclusively on training data, including within cross-validation folds.

## 6. Data Splitting Strategy

A reproducible stratified random split was implemented using random state 42.

| Partition | Observations | Positive Rate |
|---|---:|---:|
| Training | 215,257 | 8.0727% |
| Validation | 46,127 | 8.0734% |
| Internal Test | 46,127 | 8.0734% |

All recorded partition integrity checks passed.

A split manifest was generated to maintain consistent application assignments throughout future experiments.

The external Kaggle test dataset remains separate and will be used for inference or competition submission.

## 7. Proposed Preprocessing Strategies

The following strategies will be evaluated using training data:

- Conditional imputation for structural missing values.
- Semantic treatment of unknown and non-applicable categories.
- Replacement of invalid employment duration codes.
- Missing-value indicators.
- Numerical transformations where justified.
- Categorical encoding.
- Feature selection and redundancy analysis.
- Class weighting and threshold optimization.

No definitive preprocessing transformation has been applied to the original application dataset at this stage.

## 8. Limitations

- Limited information about the original data collection process.
- Incomplete verification of feature availability at prediction time.
- No sufficiently documented absolute application dates for reliable temporal validation.
- Potential fairness concerns involving demographic and geographic variables.
- The target definition is not necessarily equivalent to a regulatory probability of default.
- Business costs used in simulations are hypothetical.
- Preliminary descriptive analysis was performed before the internal data split.

## 9. Conclusion

The data understanding phase established the main characteristics, quality issues, modeling challenges and evaluation strategy of the project.

The next phase will focus on exploratory data analysis using the training partition to investigate feature distributions, statistical relationships and potential predictors of payment difficulties.

All proposed preprocessing strategies will be assessed experimentally before final implementation.
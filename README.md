# Predicting Interest Rates and Loan Charge-Offs

**Author:** Seema Kumari Poudel

In this project, I compare machine-learning models for two tasks using 2012 LendingClub peer-to-peer loans and associated macroeconomic data:

1. **Regression:** predict a loan's interest rate (`int_rate`).
2. **Binary classification:** predict whether an eligible loan is `Fully Paid` or `Charged Off`, treating `Charged Off` as the positive class.

I document my analysis, experiments, charts, and saved results in the Jupyter notebook and `outputs/`.

## Research paper

I wrote the accompanying paper, **“Predicting Interest Rates and Loan Charge-Offs in Peer-to-Peer Lending: A Comparative Machine Learning Study of 2012 LendingClub Loans.”**

- [Read the paper (PDF)](./Seema_Kumari_Poudel_Graduate_Paper.pdf)

## Data

I use a dataset of 25,615 LendingClub loans issued from August through December 2012, with 195 columns that include loan and macroeconomic variables. For classification, I use the 24,607 records whose outcomes are `Fully Paid` or `Charged Off`; I exclude other loan statuses.

- **Dataset used:** [`data/P2P_Macro_Data_2012.csv`](./data/P2P_Macro_Data_2012.csv)
- **Data dictionary:** [`Data_Dictionary.pdf`](./Data_Dictionary.pdf)
- **Original dataset source:** [LendingClub dataset with macroeconomic variables, Mendeley Data, Version 3](https://data.mendeley.com/datasets/wb3ndt69gf/3)

I included the CSV for convenience. Anyone reusing the data should refer to the original source and its terms.

## Methods

I compare four model families for each task, along with a dummy baseline:

| Task | Models |
| --- | --- |
| Interest-rate regression | Elastic Net, K-Nearest Neighbors, Random Forest, Histogram-based Gradient Boosting |
| Loan-status classification | Logistic Regression, K-Nearest Neighbors, Random Forest, Histogram-based Gradient Boosting |

I use a 60/20/20 train/validation/test split, with stratified splits for classification. I fit preprocessing on the training data: I impute missing numeric values with medians, represent missing categorical values separately, scale numerical features, and one-hot encode categorical features. I select hyperparameters on validation data using **MAE** for regression and **F1 for Charged Off** for classification. I then evaluate the selected models and baselines on the reserved test set.

## Results and interpretation

I include exploratory analysis, tuning experiments, evaluation tables, and plots in the notebook. In the eligible classification subset, charge-offs account for about 15.92% of records, so accuracy alone does not describe how well a model detects charge-offs.

**Important:** I updated the predictor screen, but I have not verified the saved outputs with a complete rerun using the updated feature set. The current CSV results and embedded notebook outputs are provisional, not final verified findings. I also note that I still need to check when some predictors became available. I recommend rerunning the full notebook before relying on or citing the reported model scores.

## Repository contents

```text
.
├── README.md
├── Data_Dictionary.pdf
├── Seema_Kumari_Poudel_Graduate_Paper.pdf
├── Seema_Kumari_Poudel_Graduate_Project.ipynb
├── data/
│   ├── P2P_Macro_Data_2012.csv
│   └── data_subset.py
└── outputs/
    ├── EDA and model comparison figures
    ├── final test summaries and confusion matrix
    ├── validation comparisons and model tuning results
    ├── train/validation/test split records
    └── cleaning and missing-value logs
```

## Running the notebook

Install Jupyter and the libraries used in the notebook:

```bash
python -m pip install jupyter pandas numpy scikit-learn matplotlib seaborn tqdm
```

To run my analysis, open `Seema_Kumari_Poudel_Graduate_Project.ipynb` in Jupyter and execute the cells in order. I currently set `data_path` to `../data/P2P_Macro_Data_2012.csv`; when running the notebook with this repository root as the working directory, change that path to `data/P2P_Macro_Data_2012.csv`. The notebook writes experiment logs and figures to `outputs/`.

I included the existing outputs so readers can review my analysis, but a fresh complete run is needed to validate them against the current predictor screen. I have not pinned package versions in a requirements file.



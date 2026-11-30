You are given a tabular dataset. It is already loaded in a pandas DataFrame called `df`. Do not read any files. Use only pandas, numpy, matplotlib, seaborn and scikit-learn.

Do an exploratory data analysis (EDA) of this dataset with visualizations, and recommend a machine learning model and an evaluation metric for predicting `sleep_debt_category`.

Your analysis must cover at least: the target variable, numeric features vs the target, categorical features vs the target, relationships between features, and the model recommendation.

Work in four steps:
1. Questions: write 3-5 analytical questions about this data that matter for understanding and predicting `sleep_debt_category`.
2. Visualizations: for each question, make the visualization(s) that answer it best.
3. Model: recommend an ML model and an evaluation metric.
4. Self-critique: for each figure and each decision you made, say what could be wrong, misleading or missing, and what you would change. Then apply those changes in the final code.

Format:
- Number every visualization (Figure 1, Figure 2, ...).
- Put ALL your final Python code (after the self-critique changes) in ONE code block at the end of your answer.
- Inside that code, put a comment `# Figure N` before the code of each figure, and call `plt.show()` after each figure.

{DATA_DESCRIPTION}

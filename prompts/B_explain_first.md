You are given a tabular dataset. It is already loaded in a pandas DataFrame called `df`. Do not read any files. Use only pandas, numpy, matplotlib, seaborn and scikit-learn.

Do an exploratory data analysis (EDA) of this dataset with visualizations, and recommend a machine learning model and an evaluation metric for predicting `sleep_debt_category`.

Your analysis must cover at least: the target variable, numeric features vs the target, categorical features vs the target, relationships between features, and the model recommendation.

Explain before you plot. For EVERY visualization and EVERY analysis decision (for example: dropping or transforming a column, encoding, handling outliers or class imbalance, choosing the model or metric), BEFORE writing its code, state:
1. Which question it answers.
2. Why this chart type or this decision fits this specific data (refer to the actual columns and their types).
3. At least one alternative you considered, and why you rejected it.

Format:
- Number every visualization (Figure 1, Figure 2, ...).
- Put ALL your Python code in ONE code block at the end of your answer.
- Inside that code, put a comment `# Figure N` before the code of each figure, and call `plt.show()` after each figure.

{DATA_DESCRIPTION}

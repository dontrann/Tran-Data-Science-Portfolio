# Interactive Supervised Machine Learning Explorer

## 1. Project Overview

This interactive Streamlit application trains supervised decision tree models. Users can upload a CSV or choose an included Iris sample, select a target column, choose classification or regression, and adjust the model's settings.

This project demonstrates preprocessing, model training, train/test splitting, evaluation and visualization using scikit-learn.

**Data source:** [Iris — OpenML dataset 61](https://www.openml.org/d/61), included as [data/iris_openml.csv](data/iris_openml.csv).

## 2. Live App

[Launch the Supervised Machine Learning Explorer](https://tran-data-science-portfolio-af9wyjpd5sg2ngj4gypecp.streamlit.app)

## 3. How to Run Locally

1. Clone or download [my portfolio repository](https://github.com/dontrann/Tran-Data-Science-Portfolio).
2. Open the main repository folder in VS Code and open its terminal.
3. Install the dependencies:

   ```bash
   python -m pip install -r MLStreamlitApp/requirements.txt
   ```

4. Start the app:

   ```bash
   python -m streamlit run MLStreamlitApp/app.py
   ```

5. Open http://localhost:8501 in your browser and configure the model.

## 4. Required Libraries

The dependencies in [requirements.txt](requirements.txt) are:

| Library | Version |
|---|---|
| Streamlit | >=1.35, <2.0 |
| pandas | >=2.0, <3.0 |
| NumPy | >=1.24, <3.0 |
| scikit-learn | >=1.3, <2.0 |
| Matplotlib | >=3.7, <4.0 |

## 5. Methods and Interactive Settings

| Model | Purpose | Outputs |
|---|---|---|
| Decision Tree Classifier | Predict categories | Accuracy, weighted F1, confusion matrix |
| Decision Tree Regressor | Predict numeric values | MAE, R², residual plot |

Users can adjust the maximum tree depth, minimum samples per leaf, and test-set percentage. The model automatically retrains after changes. The preprocessing pipeline imputes missing values and one-hot encodes categorical features, and evaluation uses held-out test rows.

## 6. References

- [Streamlit Documentation](https://docs.streamlit.io/get-started)
- [Scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [OpenML Iris Dataset](https://www.openml.org/d/61)

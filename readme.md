# 🏥 Diabetic Patient Readmission Analysis & Prediction

A comprehensive data engineering, exploratory data analysis (EDA), and machine learning project investigating hospital readmission rates among diabetic patients. This project leverages **PySpark** for distributed data processing and **Scikit-Learn / Seaborn** for statistical visualization and predictive modeling.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset Description](#dataset-description)
- [Tech Stack](#tech-stack)
- [Key Features & Workflow](#key-features--workflow)
- [Key Findings & Model Performance](#key-findings--model-performance)
- [Getting Started](#getting-started)
- [Future Improvements](#future-improvements)

---

## 🔍 Overview
Hospital readmissions—especially within 30 days—are a critical metric for healthcare quality and cost management. Using a dataset of over **101,000 hospital encounters**, this notebook explores patient demographics, medication regimens, clinical diagnoses (ICD-9 codes), and hospital utilization metrics to predict whether a patient will be readmitted.

---

## 📊 Dataset Description
The analysis uses the **`diabetic_data.csv`** dataset (101,766 records across 50 features), representing 10 years of clinical care at 130 US hospitals.
- **Unique Patients:** 71,518 (`patient_nbr`)
- **Total Encounters:** 101,766 (`encounter_id`)
- **Target Variable (`readmitted`):** 
  - `NO`: No readmission (54,864 records)
  - `>30`: Readmitted after 30 days (35,545 records)
  - `<30`: Readmitted within 30 days (11,357 records)
- **Key Features:** Demographics (`race`, `gender`, `age`), admission/discharge details, lab/medication counts, 23 diabetic medications (e.g., `insulin`, `metformin`), and primary/secondary/tertiary diagnoses (`diag_1`, `diag_2`, `diag_3`).

---

## 🛠️ Tech Stack
- **Big Data & Distributed Processing:** Apache Spark (`PySpark`, `Spark SQL`, `Spark MLlib`)
- **Data Manipulation:** `Pandas`, `NumPy`
- **Machine Learning:** `Scikit-Learn` (`RandomForestClassifier`, `LogisticRegression`, `ColumnTransformer`, `Pipeline`)
- **Data Visualization:** `Matplotlib`, `Seaborn`
- **Environment:** Google Colab / Jupyter Notebook (OpenJDK 8/11, Spark 3.5.1)

---

## ⚙️ Key Features & Workflow

1. **Environment Setup & Distributed Ingestion:**
   - Automated setup of Java (OpenJDK) and Apache Spark 3.5.1 in a Colab environment.
   - Schema inference, DataFrame caching, and distributed SQL aggregations using PySpark.
2. **Exploratory Data Analysis (EDA):**
   - **Demographics:** Age distribution analysis (peaking in the `[70-80)` age bracket with 26,068 encounters) and gender breakdowns.
   - **Medication Usage:** Frequency analysis across 23 diabetes medications, identifying **Insulin** as the most prescribed treatment (54,383 encounters), followed by **Metformin** (19,988 encounters).
   - **Hospital Utilization:** Correlation analysis between length of stay (`time_in_hospital`) and number of medications (`r = 0.466`), visualized via heatmaps and boxplots.
3. **Clinical Feature Engineering:**
   - **ICD-9 Diagnosis Grouping:** Mapped hundreds of raw ICD-9 codes across `diag_1`, `diag_2`, and `diag_3` into 18 clinically meaningful disease categories (e.g., *Circulatory*, *Respiratory*, *Diabetes*, *Neoplasms*) using both Python and native Spark SQL functions.
   - **Interaction & Binary Features:** Created `on_combination_drug` flags, `is_elderly` indicators, and binarized the target variable (`readmitted_binary`).
   - **Data Cleaning:** Handled missing/invalid placeholders (`?`, `Unknown/Invalid`) and removed sparse/redundant columns (`weight`, `examide`, `citoglipton`).
4. **Predictive Modeling & Evaluation:**
   - **PySpark MLlib:** Built a `RandomForestClassifier` pipeline with `StringIndexer` and `VectorAssembler` to predict patient age groups, as well as a conceptual `GBTClassifier` pipeline with cross-validation.
   - **Scikit-Learn:** Built end-to-end preprocessing and classification pipelines comparing `LogisticRegression` and `RandomForestClassifier` (with `class_weight='balanced'` to handle target imbalance).

---

## 📈 Key Findings & Model Performance

### Model Evaluation (Binary Readmission Prediction)
| Model | Accuracy | ROC-AUC | F1-Score (Readmitted) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** (Baseline) | ~65.8% | — | 0.32 |
| **Random Forest Classifier** (Engineered Features + Balanced Weights) | ~63.0% | **0.6854** | **0.6046** |

### Top Predictors of Readmission
Feature importance extraction from the Random Forest model revealed that historical hospital utilization is the strongest driver of readmission:
1. `number_inpatient` (Prior inpatient visits — **22.9%** importance)
2. `number_emergency` (Prior emergency visits — **9.5%** importance)
3. `number_diagnoses` (Total diagnoses recorded — **7.0%** importance)
4. `discharge_disposition_id` (**6.4%** importance)
5. `number_outpatient` (Prior outpatient visits — **6.2%** importance)

---

## 🚀 Getting Started

### Prerequisites
To run this notebook locally or in Google Colab, you will need:
- Python 3.8+
- Java 8 or 11 (required for PySpark)
- `diabetic_data.csv` (Available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008))

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/diabetic-readmission-analysis.git
   cd diabetic-readmission-analysis
   ```
2. Install the required Python libraries:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn pyspark findspark
   ```
3. Open the Jupyter Notebook (`.ipynb`), ensure `diabetic_data.csv` is in your working directory, and run the cells sequentially.

---

## 🔮 Future Improvements
- **Target Granularity:** Extend the model to specifically isolate early readmissions (`<30` days vs. `>30` and `NO`), as `<30` days carries the highest clinical penalty.
- **Hyperparameter Tuning:** Implement `RandomizedSearchCV` or `Optuna` on XGBoost/LightGBM models to push ROC-AUC beyond `0.70`.
- **Full PySpark Execution:** Execute the full `GBTClassifier` cross-validation grid on a multi-node Spark cluster and export the trained pipeline model.
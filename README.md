# 🎓 Student Performance Prediction

> A machine learning project to predict students' final academic scores using demographic, behavioral, and academic features — helping educators identify at-risk students early and take proactive action.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset Description](#-dataset-description)
- [Project Workflow](#-project-workflow)
- [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
- [Data Preprocessing](#-data-preprocessing)
- [Model Building & Evaluation](#-model-building--evaluation)
- [Key Findings](#-key-findings)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)

---

## 📖 Project Overview

This project analyzes academic, demographic, and lifestyle data of **5,000 students** to predict their **Final Score** using supervised machine learning. Two regression models — **Linear Regression** and **Random Forest Regressor** — are trained, evaluated, and compared.

**Goal:** Build an accurate predictive model that can help institutions identify students likely to underperform, so timely interventions can be made.

---

## 📊 Dataset Description

**File:** `Students_Performance_Dataset.csv`
**Records:** 5,000 students | **Features:** 23 columns

### 🗂️ Feature Overview

| Category | Features |
|---|---|
| **Identity** | Student_ID, First_Name, Last_Name, Email |
| **Demographics** | Gender, Age, Department |
| **Academic** | Attendance (%), Midterm_Score, Final_Score, Assignments_Avg, Quizzes_Avg, Participation_Score, Projects_Score, Total_Score, Grade |
| **Lifestyle** | Study_Hours_per_Week, Extracurricular_Activities, Sleep_Hours_per_Night, Stress_Level (1–10) |
| **Socioeconomic** | Internet_Access_at_Home, Parent_Education_Level, Family_Income_Level |

### 📈 Dataset Statistics

| Feature | Min | Mean | Max |
|---|---|---|---|
| Age | 18 | 21.05 | 24 |
| Attendance (%) | 50.01 | 75.36 | 100 |
| Study Hours/Week | 0 | — | — |
| Stress Level | 1 | 5.51 | 10 |
| Sleep Hours/Night | 4.0 | 6.51 | 9.0 |

### 🎓 Grade Distribution

| Grade | Count |
|---|---|
| C | 2,307 (46.1%) |
| D | 1,760 (35.2%) |
| B | 638 (12.8%) |
| F | 279 (5.6%) |
| A | 16 (0.3%) |

### 🏛️ Department Distribution

| Department | Count |
|---|---|
| Engineering | 1,274 |
| Business | 1,264 |
| CS | 1,239 |
| Mathematics | 1,223 |

---

## 🔄 Project Workflow

```
Raw Dataset
    │
    ▼
Data Loading & Inspection
    │
    ▼
Exploratory Data Analysis (EDA)
    │
    ▼
Data Cleaning & Preprocessing
    │
    ▼
Feature Engineering & Encoding
    │
    ▼
Train / Test Split (80/20)
    │
    ▼
Feature Scaling (StandardScaler)
    │
    ▼
Model Training
    ├── Linear Regression
    └── Random Forest Regressor
    │
    ▼
Model Evaluation (MAE, MSE, R²)
    │
    ▼
Results & Insights
```

---

## 🔍 Exploratory Data Analysis (EDA)

### Univariate Analysis
- **Histograms with KDE** were plotted for: Attendance (%), Midterm_Score, Final_Score, Projects_Score, Total_Score, Grade, Study_Hours_per_Week
- **Box plots** were used to detect outliers across all key numeric columns
- **Count plots** were generated for categorical features: Gender, Extracurricular_Activities, Stress_Level, Parent_Education_Level

### Multivariate Analysis
- A **correlation heatmap** was generated for all numeric features to identify strong positive/negative relationships with Final Score

---

## 🧹 Data Preprocessing

### 1. Missing Value Treatment
- `Parent_Education_Level` had null values — filled with the **mode** value (`"Bachelor's"`)

### 2. Outlier Clipping
- `Attendance (%)` — clipped at **upper bound of 100** (values > 100 are invalid)
- `Study_Hours_per_Week` — clipped at **lower bound of 0** (no negative study hours)

### 3. Feature Engineering
- Dropped non-predictive columns: `Email`, `First_Name`, `Last_Name`
- Converted `Student_ID` from string format (`"S1000"`) to integer (`1000`)
- Applied **One-Hot Encoding** (`pd.get_dummies`) on: `Gender`, `Family_Income_Level`, and remaining categorical columns
- All numeric columns cast to `int64` for consistency

### 4. Train-Test Split
- **80% Training / 20% Testing** using `train_test_split(random_state=42)`

### 5. Feature Scaling
- Applied **StandardScaler** on training data (`fit_transform`) and test data (`transform`) to normalize feature ranges for Linear Regression

---

## 🤖 Model Building & Evaluation

### Model 1 — Linear Regression

```python
from sklearn.linear_model import LinearRegression
model_LR = LinearRegression()
model_LR.fit(X_train_scaled, y_train)
```

- Trained on **scaled features**
- Captures linear relationships between input features and Final Score

### Model 2 — Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
```

- Uses **200 decision trees** (ensemble approach)
- Trained on **unscaled features** (tree-based models don't require scaling)
- More robust to non-linear patterns and feature interactions

### Evaluation Metrics

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error — average prediction error in score units |
| **MSE** | Mean Squared Error — penalizes large prediction errors heavily |
| **R² Score** | Coefficient of Determination — proportion of variance explained (1.0 = perfect) |

---

## 💡 Key Findings

- The dataset is **imbalanced in grade distribution** — most students score in the C and D range, with very few achieving A grades
- **Attendance, Midterm Score, and Study Hours** are expected to be strong predictors of Final Score based on correlation analysis
- **Random Forest** generally outperforms Linear Regression for this type of tabular, mixed-feature data due to its ability to capture non-linear relationships
- **Stress Level** and **Sleep Hours** provide behavioral context that can help flag at-risk students
- **Parent Education Level** and **Family Income** serve as socioeconomic proxies that may influence student outcomes

---

## 🛠️ Tech Stack

| Tool / Library | Purpose |
|---|---|
| `Python 3.x` | Core programming language |
| `pandas` | Data loading, manipulation, preprocessing |
| `numpy` | Numerical operations |
| `matplotlib` | Data visualization |
| `seaborn` | Statistical plots (histplots, boxplots, heatmaps, countplots) |
| `scikit-learn` | Model training, scaling, evaluation |

---

## 📁 Project Structure

```
student-performance-prediction/
│
├── Students_Performance_Dataset.csv     # Raw dataset (5000 students, 23 features)
├── Student_Performance_Prediction.ipynb # Main Jupyter Notebook
└── README.md                            # Project documentation (this file)
```

---

## ▶️ How to Run

### Prerequisites

Make sure you have Python 3.x installed along with the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Steps

```bash
# 1. Clone or download the repository
git clone <your-repo-url>
cd student-performance-prediction

# 2. Ensure the dataset is in the same directory as the notebook
#    File: Students_Performance_Dataset.csv

# 3. Launch Jupyter Notebook
jupyter notebook Student_Performance_Prediction.ipynb

# 4. Run all cells in order (Kernel → Restart & Run All)
```

---

## 📬 Contact

For questions, suggestions, or collaborations, feel free to open an issue or reach out via GitHub.

---

*Built with 💡 to support data-driven education interventions.*

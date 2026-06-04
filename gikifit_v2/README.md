# 🏋️ GIKI-Fit Nutrition Optimizer: Comprehensive Project Report

**Team:** Muhammad Jaffer Khan (2024417) | Muhammad Hamzah Hammad (2024393)  
**Course:** DS-211 — Data Science | GIKI  

*This README serves as the complete documentation and report for the DS211 Term Project, structured to address all evaluation rubrics.*

---

## 1. Problem Definition & Motivation
**The Problem:** Students at the GIKI campus face significant challenges in managing their nutrition and fitness goals. They have limited dining options restricted to specific locations (Mess, TUC, Cafe) and specific time schedules (e.g., Mess food is only available during specific 2-hour windows). Furthermore, students have varying budgets and physical goals (bulk, cut, maintain).
**Motivation:** Existing nutrition apps are generic and do not account for hyper-local campus constraints. We aim to build a data-driven Machine Learning pipeline that not only predicts a student's macro-nutritional needs based on physical metrics but also recommends an optimal, budget-aware daily meal plan sourced *exclusively* from available campus food, respecting real-time schedule locks.

## 2. Data Collection & Understanding
Our project relies on two distinct datasets, ensuring relevance to the local problem:
1.  **`survey.xlsx` (User Data):** Collected via campus surveys. Contains 90 responses detailing student gender, height, weight, activity level (gym days/duration), and stated fitness goal. This serves as the ground truth for our models.
2.  **`master_food.csv` (Campus Food Data):** A curated dataset of 315 food items available at GIKI (Mess, TUC, Cafe). It includes precise nutritional info (Calories, Protein, Carbs, Fat), Price (PKR), and availability constraints (Day of week, Meal type).

## 3. Data Preprocessing & Cleaning
Real-world data is inherently messy. Our `preprocess.py` module handles this rigorously:
*   **Standardizing Inputs:** Students input height as "5'7", "169cm", or "5.8". We use **Regex (Regular Expressions)** to parse all variations into a standard `height_cm` float. Weight is similarly parsed into `weight_kg`.
*   **Handling Missing Values:** Rows with unresolvable missing core metrics are dropped to maintain data integrity, yielding 74 highly accurate real user profiles.
*   **Feature Engineering:** We compute derived features crucial for ML:
    *   `BMI` (Body Mass Index)
    *   `TDEE` (Total Daily Energy Expenditure) using the industry-standard **Mifflin-St Jeor Equation**, modified by an `activity_factor` derived from gym frequency.
    *   `Target Macros` (Calories, Protein, Carbs, Fat) based on TDEE and stated goals.
*   **Data Augmentation (Synthetic Data):** 74 users is small for ML. We use **Gaussian Noise** to generate 500 synthetic users centered around real users (e.g., `real_weight + np.random.normal(0, 3)`). *Crucially, synthetic data is strictly isolated to the training set to prevent Data Leakage.*

## 4. Methodology & Model Selection (Concepts Explained)
We implemented 5 distinct Machine Learning models to analyze our data from different angles, transitioning from baseline approaches to advanced ensembles.

### Model 1: K-Nearest Neighbors (KNN) Regressor & Classifier
*   **Concept:** Instance-based "lazy" learning. It assumes similar inputs have similar outputs. To predict a user's needs, it finds the 'K' most similar students in the training data (using Euclidean distance) and averages their targets.
*   **StandardScaler:** Because KNN is distance-based, features with large ranges (weight) will dominate small ranges (goal_encoded). We apply `StandardScaler` to ensure mean=0, std=1 across all features.
*   **Application:** We use `KNeighborsRegressor` to predict continuous macro targets and `KNeighborsClassifier` to predict the fitness goal category.

### Model 2: Linear Regression (The Baseline)
*   **Concept:** Fits a linear equation ($y = wx + b$) to the data, minimizing the Sum of Squared Errors (OLS). 
*   **Why we use it:** It serves as a strong baseline. If complex models (like KNN) don't significantly outperform Linear Regression, the underlying data relationships are primarily linear.
*   **Metrics:** Evaluated using **MAE** (Mean Absolute Error - average error in exact units, e.g., kcal) and **R²** (Coefficient of Determination - variance explained by the model, where 1.0 is perfect).

### Model 3: Random Forest Classifier (The Ensemble)
*   **Concept:** An ensemble learning method. A single Decision Tree is prone to overfitting (memorizing training data). Random Forest uses **Bagging**: it builds hundreds of Decision Trees, each trained on a random subset of data and a random subset of features. The final prediction is a majority vote. This drastically reduces variance and improves generalization.
*   **Feature Importance:** RF naturally calculates which features were most useful in making splits across all trees, providing great interpretability.

### Model 4: Decision Tree Classifier (Interpretability)
*   **Concept:** Splits data hierarchically based on feature thresholds (e.g., `if BMI < 24`). 
*   **Gini Impurity:** At each node, the tree chooses the split that minimizes Gini Impurity (making the resulting child nodes as homogenous/pure as possible regarding the target class).
*   **Why we use it:** While slightly less accurate than Random Forest, it is 100% interpretable. You can print the exact `if/else` rules the model learned.

### Model 5: K-Means Clustering (Unsupervised Learning)
*   **Concept:** Discovers hidden patterns without using labels (goals). It places 'K' centroids, assigns points to the nearest centroid, and recalculates the centroid's position iteratively until convergence.
*   **Why we use it:** We wanted to test a core hypothesis: *Do students' physical body metrics naturally group them into bulk/cut categories?* 
*   **Metrics:** Evaluated via **Silhouette Score** (cluster tightness/separation) and **Adjusted Rand Index (ARI)** (how well the unsupervised clusters match the actual goal labels).

### The Recommendation Engine (Greedy Knapsack)
Once ML predicts targets, we must build a meal plan.
*   **Time-Lock Constraints:** The engine first checks the system clock against `MESS_TIME_SLOTS`. If it's Tuesday at 3 PM, Tuesday Mess Lunch is locked out.
*   **Greedy Algorithm:** It scores all available food items using a weighted formula (Prioritizing Protein, Calorie match, and Price Value). It then greedily selects the highest-scoring items until the calorie/PKR budget is full.

## 6. Implementation & Technical Execution
*   **Pipeline Architecture:** `main.py` orchestrates the flow: Data Load $\rightarrow$ Preprocess $\rightarrow$ Train Models $\rightarrow$ User Input $\rightarrow$ Predict Targets $\rightarrow$ Filter Menu by Time $\rightarrow$ Assemble Knapsack $\rightarrow$ Output Plan.
*   **Robust Evaluation:** We avoid single train/test splits, which are noisy on small datasets. We implemented **Stratified K-Fold Cross-Validation (CV=5)**. This trains the model 5 times on different 80/20 splits (preserving class ratios) and averages the accuracy, yielding a highly reliable performance metric.

## 7. Results Analysis & Interpretation

*Models were trained on 74 clean real users (augmented with 500 synthetic users for training only). Evaluated on a 25% stratified holdout set.*

| Model Type | Algorithm | Primary Metric | Score | Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **Classifier** | **Random Forest** | **CV Mean Accuracy** | **79.7%** | **Best Classifier.** The ensemble approach successfully prevented overfitting, outperforming a single Decision Tree (77.0%) and KNN (77.0%). Test Acc reached 89.5%. |
| Classifier | Decision Tree | CV Mean Accuracy | 77.0% | Strong baseline classifier, highly interpretable rules. |
| Classifier | KNN Classifier | CV Mean Accuracy | 77.0% | Matches DT performance, effective at finding local neighborhood patterns. |
| **Regressor** | **Linear Regression** | **Calories R²** | **0.920** | **Excellent fit.** Explains 92% of variance. MAE is 134.3 kcal. This proves macro targets have a strong linear correlation with our engineered physical features. |
| Regressor | KNN Regressor | Calories MAE | ~0.0 kcal | KNN fits the deterministic TDEE formula perfectly by finding exact neighbor matches. |
| **Clustering** | **K-Means (k=2)** | **Silhouette Score** | **0.552** | Good cluster separation. It found two distinct natural body types. |
| Clustering | K-Means | Adjusted Rand Index | -0.019 | **Crucial Insight:** ARI near zero means the clusters do *not* align with stated fitness goals. Conclusion: Physical metrics don't define a student's goal; intent is subjective. |

---

## 8. Presentation & Communication (VIVA Prep Guide)

*Use this guide to confidently explain your technical decisions during the Viva.*

**Q: Why use Machine Learning instead of just hardcoding the TDEE formulas?**
*A:* While we use TDEE as a base, our Classifiers (Random Forest) learn complex patterns to predict what goal a user *should* have based on historical student data. Furthermore, ML (K-Means) allowed us to perform data discovery to see if body types naturally clustered into goal categories (they didn't, proving goals are subjective intent).

**Q: Your dataset only has ~90 rows. Isn't that too small for ML? How did you solve this?**
*A:* Yes, small datasets lead to overfitting. We solved this via **Synthetic Data Generation**. We added Gaussian Noise to real users to create 500 realistic variations. *Crucially, we completely isolated synthetic data from our validation and test sets to prevent Data Leakage.* Our reported CV accuracy is strictly on real student data.

**Q: Explain how your Random Forest model works and why it beat the Decision Tree.**
*A:* A single Decision Tree is prone to high variance (overfitting). Random Forest uses **Bagging**—it trains hundreds of trees on random data subsets and random feature subsets, then averages their votes. This ensemble approach drastically reduced variance, bumping our CV accuracy to nearly 80%.

**Q: What is Stratified K-Fold Cross-Validation?**
*A:* A single 80/20 train/test split might get "lucky" or "unlucky" on small data. K-Fold CV splits the data 5 ways, testing on each chunk once while training on the rest. "Stratified" ensures the ratio of bulk/cut/maintain classes is identical in every fold, which is critical for imbalanced datasets.

**Q: How does your Recommendation Engine work? Is it ML?**
*A:* The recommender uses an optimization algorithm called the **Greedy Knapsack**. It is not ML; it is operational research. It scores every campus food item against the ML-predicted macro targets, then greedily picks the highest-scoring items until the daily Calorie or PKR budget constraint is met.

**Q: Explain the Mess Time-Lock constraint implementation.**
*A:* Realism was our priority. In `preprocess.py`, `get_available_food()` checks the system clock. If a user runs the app at 4 PM, all Mess food items (which only serve at 7-9am, 12-2pm, 7-9pm) are hard-filtered out of the scoring dataframe. The knapsack algorithm is forced to build the meal plan entirely from TUC and Cafe options.

---
### File Index
*   `src/main.py` -> Run the full pipeline
*   `run_all_models.py` -> Train and compare all 5 ML models
*   `src/preprocess.py` -> Data cleaning & Feature Engineering
*   `src/recommender.py` & `src/budget_planner.py` -> Greedy Knapsack logic

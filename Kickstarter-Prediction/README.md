# UE23CS352A-Mini-Project-Crowdfunding: Predicting Kickstarter Project Success
#  Kickstarter Success Prediction – UE23CS352A Mini Project

##  Overview
This project predicts the **success or failure of Kickstarter campaigns** using both **structured data** (like category, goal amount, launch dates) and **textual data** (campaign blurbs).  
We engineered features from multiple sources and trained machine learning models to classify campaigns as successful or not.

This mini project was developed as part of **UE23CS352A – Machine Learning**, and focuses on applying concepts learned in class to a real-world dataset.

---

##  Dataset
- **Source:** Kickstarter datasets (July & August 2020) from https://webrobots.io/kickstarter-datasets/  
- **Target Variable:** `outcome`  
  - `1` → Successful campaign  
  - `0` → Failed campaign  
- Data was **unzipped**, **merged**, and **cleaned** using `data_loader.py`.

---

##  Feature Engineering
- **Category Parsing:** Extracted category names from JSON strings.  
- **Target Mean Encoding:** Captured historical success rates for each category.  
- **Date/Time Features:** Derived campaign duration (in days) and launch month.  
- **Text Features:**  
  - Applied TF-IDF vectorization on campaign blurbs.  
  - Trained a Naive Bayes model to get a text-based probability score (`blurb_nb_score`).  
- **Goal Amount:** Used original campaign goal amount as a numeric feature.

---

##  Models
We experimented with multiple models:

| Model                  | Role             | Accuracy | ROC AUC |
|-------------------------|------------------|----------|---------|
| Naive Bayes            | Text feature gen | —        | —       |
| Logistic Regression    | Baseline         | 0.79     | —       |
| LightGBM (Boosted Tree)| Final model      | 0.84     | 0.89    |

- **Naive Bayes** was used to generate a text-based feature.  
- **Logistic Regression** provided a strong baseline on structured + text features.  
- **LightGBM** outperformed other models, achieving the highest accuracy and ROC AUC.

We also plotted confusion matrices and ROC curves for evaluation, and analyzed feature importances.

---

##  How to Run

### 1 Clone the Repository 
```bash
git clone https://github.com/<your-username>/Kickstarter_Mini_Project.git
cd Kickstarter_Mini_Project
2 Install Dependencies
pip install -r requirements.txt

3 Run the Notebook

Open the notebook in Jupyter or Colab and run all cells:

jupyter notebook ML_mini_project.ipynb


The trained models and predictions will be saved in the models/ folder and as test_predictions.csv.

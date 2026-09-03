Inurance Smoker Prediction — Logistic Regression
1. Project Overview
This project uses Machine Learning and Logistic Regression to predict whether an insurance customer is a smoker or non-smoker.
This is a binary classification problem because there are only two possible outcomes:
0 → Non-Smoker
1 → Smoker
The dataset contains 1,338 records and 7 columns.
2. Objective of the Project
The main objective is:
To build a binary classification model using Logistic Regression that can predict whether an insurance customer is a smoker based on available customer information.
The model learns patterns from existing insurance customer data and then predicts the smoking status of new/test customers.
3. Dataset Description
The project uses an insurance.csv dataset.
It contains these columns:
Column	Type	Description
age	Numerical	Age of the customer
sex	Categorical	Male/Female
bmi	Numerical	Body Mass Index
children	Numerical	Number of children
smoker	Categorical	Target — smoker/non-smoker
region	Categorical	Customer's region
charges	Numerical	Medical insurance charges
The uploaded project specifies that the dataset contains 1,338 rows and 7 columns, with no missing values.
4. Step 1 — Import and Understand the Dataset
First, the dataset is loaded and examined.
The purpose of this step is to understand:
How many records are present?
How many columns are present?
What type of data does each column contain?
What do the first few records look like?
Are there missing values?
The dataset contains:
1,338 rows × 7 columns
So there are 1,338 insurance customers in the dataset.
Why is this step important?
Before building a Machine Learning model, we need to understand the data.
For example
age contains numbers.
sex contains categories.
bmi contains numbers.
smoker contains the answer we want to predict.
5. Step 2 — Check Missing Values
Next, we check whether any values are missing.
The result from your project shows:
age → 0 missing
sex → 0 missing
bmi → 0 missing
children → 0 missing
smoker → 0 missing
region → 0 missing
charges → 0 missing
Therefore:
There are no missing values in the dataset.
So we don't need to perform missing-value imputation.
Why is this important?
Machine Learning algorithms generally need complete input data.
If missing values existed, we might need techniques such as:
Mean imputation
Median imputation
Mode imputation
But in this dataset, that step isn't necessary.
6. Step 3 — Identify the Target Variable
The target variable is:
smoker
It contains two categories:
yes
no
Since Logistic Regression requires a numerical target, we convert these categories conceptually into:
yes → 1
no → 0
Your dataset contains:
1,064 non-smokers
274 smokers
Why do we convert them?
Machine Learning models work with numerical representations.
Therefore:
Smoker = 1
Non-Smoker = 0
This makes the problem a binary classification problem.
7. Step 4 — Separate Features and Target
Now we divide the dataset into two parts.
X — Features
The features are the information used by the model to make the prediction:
age
sex
bmi
children
region
charges
y — Target
The target is:
smoker
In other words:
X → Information given to the model
y → Answer the model needs to predict
Your project explicitly separates the smoker column from the input features.
8. Step 5 — Identify Numerical and Categorical Features
The features are divided into two groups.
Numerical Features
These contain numerical values:
age
bmi
children
charges
Categorical Features
These contain categories:
sex
region
This distinction is important because numerical and categorical data need different preprocessing techniques.
9. Step 6 — Train-Test Split
The dataset is divided into:
80% Training Data
Used to teach the Machine Learning model.
20% Testing Data
Used to evaluate how well the model performs on unseen data.
From 1,338 records:
1,070 → Training
268 → Testing
Your project uses stratification so that the smoker/non-smoker proportion is preserved between training and testing data.
Simple example
Think of it like studying for an exam:
Training data = Study material
Testing data = Final exam
The model learns from the training data and is tested using data it hasn't seen before.
10. Step 7 — Feature Scaling
The numerical features have very different ranges.
For example:
children might range from 0 to 5.
charges can be thousands of dollars.
If we directly provide these values to the model, features with larger numerical scales can have a disproportionate influence.
Therefore, we use StandardScaler.
What does StandardScaler do?
It transforms numerical features so that they are on a comparable scale.
Your project specifically applies standardization to:
age
bmi
children
charges
11. Step 8 — One-Hot Encoding
We also have categorical variables:
sex
region
Machine Learning algorithms cannot directly work with categories such as:
male
female
or:
northwest
southeast
Therefore, One-Hot Encoding is used.
It converts categories into numerical representations.
For example, conceptually
sex
female → 0
male → 1
The actual encoded representation depends on the categories and encoder settings.
Your project uses OneHotEncoder with drop="first" and handle_unknown="ignore".
12. Step 9 — Create the Machine Learning Pipeline
The project combines preprocessing and Machine Learning into a pipeline.
The process is:
Raw Data
↓
Numerical Feature Scaling
↓
Categorical Feature Encoding
↓
Logistic Regression
↓
Prediction
This is useful because the same preprocessing steps are automatically applied consistently during training and prediction.
13. Step 10 — Train the Logistic Regression Model
14. 
Now the Logistic Regression model is trained using the training dataset.
The model looks for relationships between the features and smoking status.
For example, it can learn patterns involving:
age
BMI
sex
children
region
insurance charges
The goal is to learn:
Based on these customer characteristics, how likely is this person to be a smoker?
Your project reports that the model was trained successfully.
14. Step 11 — Make Predictions
After training, the model makes predictions on the test data.
There are two important types of prediction.
Class Prediction
The model predicts:
0 → Non-Smoker
or
1 → Smoker
Probability Prediction
The model can also provide a probability.
For example:
0.12 → 12% probability
0.83 → 83% probability
0.94 → 94% probability
This probability is especially important when we want to change the classification threshold.
15. Step 12 — Accuracy
The first evaluation metric is Accuracy.
Your result:
Accuracy = 96.64%
This means the model correctly classified approximately 96.64% of the test observations.
Simple explanation
If we have 100 predictions, approximately 97 predictions are correct.
However, accuracy alone isn't enough, so we also use:
Confusion Matrix
Precision
Recall
ROC-AUC
16. Step 13 — Confusion Matrix
The confusion matrix gives a detailed view of the predictions.
Your result is:
	Predicted Non-Smoker	Predicted Smoker
Actual Non-Smoker	208	5
Actual Smoker	4	51
From this
TN = 208
FP = 5
FN = 4
TP = 51
What does this mean?
True Negative = 208
The model correctly predicted 208 non-smokers.
False Positive = 5
The model predicted 5 people as smokers when they were actually non-smokers.
False Negative = 4
The model predicted 4 people as non-smokers when they were actually smokers.
True Positive = 51
The model correctly identified 51 smokers.
17. Step 14 — Precision
Your model achieved:
Precision = 91.07%
Precision answers:
"When the model predicts someone is a smoker, how often is it correct?"
Approximately 91% of the people predicted as smokers were actually smokers.
When is precision important?
Precision is important when false positives are costly.
For example, if we don't want to incorrectly label non-smokers as smokers, we care about precision.
18. Step 15 — Recall
Your model achieved:
Recall = 92.73%
Recall answers:
"Out of all the actual smokers, how many did the model correctly identify?"
The model identifies approximately 92.73% of actual smokers.
Precision vs Recall
Easy way to remember:
Precision → When model says smoker, is it correct?
Recall → Did model find most of the actual smokers?
19. Step 16 — ROC-AUC
Your model achieved:
ROC-AUC = 0.9924
This is an excellent score according to the interpretation included in your project.
ROC-AUC measures how well the model can distinguish between:
Smoker vs Non-Smoker
A rough interpretation is:
AUC	Interpretation
0.50	Random
0.60–0.70	Poor
0.70–0.80	Fair
0.80–0.90	Good
0.90–1.00	Excellent
Therefore:
0.9924 → Excellent
20. Step 17 — Classification Report
The classification report combines several evaluation metrics.
Your project reports approximately:
Class	Precision	Recall	F1-score
Non-Smoker	0.98	0.98	0.98
Smoker	0.91	0.93	0.92
Overall accuracy is approximately:
0.97 / 97%.
This gives a more complete picture of the model's performance than accuracy alone.
21. Step 1 — Sigmoid Function
This is one of the most important concepts for your interview.
Logistic Regression first calculates a mathematical score:
z = b₀ + b₁x₁ + b₂x₂ + ... + bₙxₙ
Then this score is passed through the Sigmoid Function.
The sigmoid function converts the score into a probability between 0 and 1.
Examples from your project
z	Probability
-3	≈ 0.05
0	0.50
2	≈ 0.88
4	≈ 0.98
The default threshold is:
Probability ≥ 0.50 → Smoker
Probability < 0.50 → Non-Smoker
Interview answer
"Logistic Regression uses the sigmoid function to convert the model's output score into a probability between 0 and 1. We then use a classification threshold, commonly 0.5, to convert that probability into a binary class."
22. Step 19 — Threshold Tuning
The default threshold is 0.50.
But we don't always have to use 0.50.
We can change it depending on our business requirement.
Your project tests a threshold of 0.40.
At 0.40:
Precision = 91.67%
Recall = 100%
This means the model identifies all actual smokers in the test set at that threshold.
23. Step 20 — Compare Different Thresholds
Your project tests
0.50
0.60
0.70
The results are:
Threshold	Precision	Recall
0.30	0.887	1.000
0.40	0.917	1.000
0.50	0.911	0.927
0.60	0.915	0.782
0.70	0.923	0.655
Important observation
When we lower the threshold, the model becomes more willing to classify a customer as a smoker.
This generally increases the chance of catching actual smokers, improving recall, but can also increase false positives.
When we increase the threshold, the model becomes more strict about predicting "smoker."
24. Step 21 — ROC Curve
The final visualization is the ROC Curve.
The ROC curve shows the relationship between:
True Positive Rate
False Positive Rate
The closer the curve is to the top-left corner, the better the classifier.
Your model has:
ROC-AUC = 0.9924
which indicates excellent separation between smokers and non-smokers.
25. Overall Project Workflow
### This workflow is very useful ###
Insurance Dataset
↓
Data Exploration
↓
Check Missing Values
↓
Define Target Variable
↓
Separate X and y
↓
Identify Numerical & Categorical Features
↓
Train-Test Split
↓
Standardization
↓
One-Hot Encoding
↓
Logistic Regression
↓
Model Training
↓
Prediction
↓
Accuracy
↓
Confusion Matrix
↓
Precision & Recall
↓
ROC-AUC
↓
Threshold Tuning
↓
ROC Curve

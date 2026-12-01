import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn import metrics
import statsmodels.api as sm

path = "/Users/bradykim/Desktop/IOE 373/Final Data Analysis.xlsx"
df = pd.read_excel(path)
X = df.drop(columns=["CustomerID","PersonalLoan"])
y = df["PersonalLoan"]

#train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=101)

#fit logistic regression model for validation
lm2 = LogisticRegression(max_iter=10000)
lm2.fit(X_train, y_train)

#prediction using coefficients of model
cols = X_train.columns
coef_lg = lm2.coef_
coeff = pd.DataFrame(coef_lg,columns=cols).T.sort_values(by=0,ascending=False)
print(coeff)

#find odds ratio
odds = np.exp(lm2.coef_)
odds_ratio = pd.DataFrame(odds,columns=cols).T.sort_values(by=0,ascending=False)
predictions2 = lm2.predict(X_test)
print(odds_ratio)
print(classification_report(y_test, predictions2))

#creating test confusion matrix
cm = metrics.confusion_matrix(y_test, predictions2, labels=[0, 1])
TN, FP, FN, TP = cm.ravel()

#metrix for logistic regression continued
specificity = TN / (TN + FP) if (TN + FP) else 0
print("Specificity:", specificity)
print("Confusion matrix:",cm)

#displaying the confusion matrix
display_matrix = metrics.ConfusionMatrixDisplay(confusion_matrix=cm)
display_matrix.plot(cmap="Reds")
plt.show()

#training data confusion matrix for supplement analysis
train_pred = lm2.predict(X_train)
print(metrics.confusion_matrix(y_train, train_pred))
print(metrics.accuracy_score(y_train, train_pred))

probabilities = lm2.predict_proba(X_test)[:, 1]
#metrics for logistic regression
print(sm.Logit(y_train, sm.add_constant(X_train)).fit().summary())
print("ROC-AUC:", metrics.roc_auc_score(y_test, probabilities))
print("Precision:", metrics.precision_score(y_test, predictions2, zero_division=0))
print("Recall:", metrics.recall_score(y_test, predictions2, zero_division=0))
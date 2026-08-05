import pandas as pd

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)



#Under e oversampling, e treinamento do modelo
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3)


over = SMOTE(sampling_strategy=0.5)
under = RandomUnderSampler(sampling_strategy=1.0)
X_res, y_res = over.fit_resample(X_train, y_train)
X_res, y_res = under.fit_resample(X_res, y_res)


clf = RandomForestClassifier(class_weight="balanced")
clf.fit(X_res, y_res)


y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))



#ROC-AUC and PR-AUC
y_pred_proba = clf.predict_proba(X_test)[:, 1]

threshold = 0.2
y_pred_adj = (y_pred_proba >= threshold).astype(int)


#Scaler
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])



#confusionmatrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot()


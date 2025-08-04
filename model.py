import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("stress_detection_data.csv")
df.columns
df.info()
df.isnull().sum()
df = df.drop(['Wake_Up_Time', 'Bed_Time'], axis=1) 
from sklearn.preprocessing import LabelEncoder

cat_cols = df.select_dtypes(include='object').columns
le_dict = {col: LabelEncoder().fit(df[col]) for col in cat_cols}
df[cat_cols] = df[cat_cols].apply(lambda col: le_dict[col.name].transform(col))

correlation = df.corr()
important_features = correlation['Stress_Detection'].drop('Stress_Detection').abs().sort_values(ascending=False)
selected_features = important_features[important_features > 0.1].index.tolist()

X = df[selected_features]
y = df['Stress_Detection']

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

feat_importances = pd.Series(model.feature_importances_, index=selected_features)
feat_importances.nlargest(10).plot(kind='barh')
plt.title("Top 10 Feature Importances")
plt.show()
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")


import joblib

joblib.dump(model, 'stress_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(selected_features, 'features.pkl')
joblib.dump(le_dict, 'label_encoders.pkl')

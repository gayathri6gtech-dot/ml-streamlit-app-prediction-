from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
import joblib
df=pd.read_csv("data.csv")
df["target"]=(df["target"]>df["target"].median()).astype(int)
X=df.drop("target",axis=1)
y=df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
model=RandomForestClassifier(n_estimators=100)
model.fit(X_train,y_train)
joblib.dump(model,"model.pkl")
print("Model saved successfully")
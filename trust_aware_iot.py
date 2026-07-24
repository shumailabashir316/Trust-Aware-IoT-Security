import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

np.random.seed(42)
nodes=3
devices=100
data=[]

for node in range(nodes):
    df_temp=pd.DataFrame({
        "Node":node,
        "Response":np.random.normal(100,10,devices),
        "Behavior":np.random.uniform(0.5,1.0,devices),
        "Encryption":np.random.uniform(0.5,1.0,devices),
        "AccessControl":np.random.uniform(0.5,1.0,devices),
        "Security":np.random.uniform(0.5,1.0,devices)
    })
    data.append(df_temp)

df=pd.concat(data)

df["ResponseScore"]=1-((df["Response"]-df["Response"].min())/(df["Response"].max()-df["Response"].min()))

df["LocalTrust"]=0.30*df["Behavior"]+0.25*df["Encryption"]+0.25*df["AccessControl"]+0.20*df["ResponseScore"]

df["GlobalTrust"]=df.groupby("Node")["LocalTrust"].transform("mean")

df["FinalTrust"]=(df["LocalTrust"]+df["GlobalTrust"])/2

df["Label"]=np.where(df["FinalTrust"]>=0.70,1,0)

X=df[["Behavior","Encryption","AccessControl","Security","ResponseScore"]]
y=df["Label"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=RandomForestClassifier(n_estimators=50,max_depth=8,random_state=42,n_jobs=-1)
model.fit(X_train,y_train)
pred=model.predict(X_test)

acc=accuracy_score(y_test,pred)
precision=precision_score(y_test,pred)
recall=recall_score(y_test,pred)
f1=f1_score(y_test,pred)

cm=confusion_matrix(y_test,pred)

print("Accuracy:",round(acc*100,2),"%")
print("Precision:",round(precision*100,2),"%")
print("Recall:",round(recall*100,2),"%")
print("F1 Score:",round(f1*100,2),"%")
print("\nConfusion Matrix:\n",cm)
print("\nClassification Report:\n",classification_report(y_test,pred))

proba=model.predict_proba(X_test)
trust=np.max(proba,axis=1)

plt.hist(trust,bins=10)
plt.title("Trust Score Distribution")
plt.xlabel("Trust Score")
plt.ylabel("Devices")
plt.show()

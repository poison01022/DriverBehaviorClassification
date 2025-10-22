# assignment1_driver_behavior.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import random

random.seed(1)
np.random.seed(1)

# ---------- 1) Synthetic data generation ----------
def generate_trip(label, seq_len=100):
    """
    label: 'aggressive', 'normal', 'calm'
    returns: dict with speed_time_series and brake_time_series (0/1), and underlying accel series
    """
    t = np.linspace(0, seq_len/10, seq_len)  # time in seconds (sample ~10Hz)
    speed = np.zeros(seq_len)
    accel = np.zeros(seq_len)
    speed[0] = np.random.uniform(10, 15)  # initial speed m/s

    for i in range(1, seq_len):
        # base accel depends on label
        if label == 'aggressive':
            a = np.random.normal(0.3, 1.0)  # larger variance, spikes
            # occasional hard braking
            if np.random.rand() < 0.07:
                a -= np.random.uniform( -6.0, -3.0)  # negative decel (hard brake)
        elif label == 'normal':
            a = np.random.normal(0.1, 0.5)
            if np.random.rand() < 0.03:
                a -= np.random.uniform(-3.0, -1.5)
        else:  # calm
            a = np.random.normal(0.05, 0.2)
            if np.random.rand() < 0.01:
                a -= np.random.uniform(-2.0, -0.5)
        accel[i] = a
        speed[i] = max(0.0, speed[i-1] + a * 0.1)  # dt=0.1s

    # brake event when accel < threshold
    brake = (accel < -1.0).astype(int)
    return {'speed': speed, 'accel': accel, 'brake': brake}

# Create dataset
labels = ['aggressive', 'normal', 'calm']
rows = []
for label in labels:
    for _ in range(250):  # 250 samples per label -> 750 total
        trip = generate_trip(label, seq_len=150)
        sp = trip['speed']
        ac = trip['accel']
        br = trip['brake']
        # features
        mean_speed = sp.mean()
        std_speed = sp.std()
        max_speed = sp.max()
        min_speed = sp.min()
        max_decel = ac.min()
        avg_decel_when_brake = ac[br==1].mean() if br.sum()>0 else 0.0
        brake_count = br.sum()
        mean_acc = ac.mean()
        jerk = np.diff(ac, prepend=ac[0])
        mean_jerk = np.mean(np.abs(jerk))
        # pack
        rows.append({
            'mean_speed': mean_speed,
            'std_speed': std_speed,
            'max_speed': max_speed,
            'min_speed': min_speed,
            'max_decel': max_decel,
            'avg_decel_when_brake': avg_decel_when_brake,
            'brake_count': brake_count,
            'mean_acc': mean_acc,
            'mean_jerk': mean_jerk,
            'label': label
        })

df = pd.DataFrame(rows)
print("Dataset shape:", df.shape)
print(df.label.value_counts())

# ---------- 2) Train/test split ----------
X = df.drop(columns=['label'])
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)

# ---------- 3) Train classifier ----------
clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# ---------- 4) Evaluate ----------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred, labels=labels)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# Feature importance
importances = clf.feature_importances_
feat_names = X.columns
imp_df = pd.Series(importances, index=feat_names).sort_values(ascending=True)
imp_df.plot(kind='barh', title='Feature importances')
plt.tight_layout()
plt.show()

# Save model (optional)
import joblib
joblib.dump(clf, "driver_behavior_rf.joblib")
print("Model saved to driver_behavior_rf.joblib")

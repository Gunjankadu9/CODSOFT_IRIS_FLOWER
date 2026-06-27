from sklearn.datasets import load_iris
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target

print("Iris dataset loaded successfully.")
print(df.head())

from sklearn.model_selection import train_test_split

X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("Data split into training and testing sets successfully.")
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

from sklearn.svm import SVC

model = SVC(random_state=42)

model.fit(X_train, y_train)

print("Model training completed successfully.")

from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=iris.target_names)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(report)


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

class_names = iris.target_names

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix: Actual vs. Predicted Species')
plt.show()


import seaborn as sns
import matplotlib.pyplot as plt

df_plot = df.copy()
df_plot['species_name'] = df_plot['species'].map(lambda x: iris.target_names[x])

sns.pairplot(df_plot, hue='species_name', diag_kind='kde')
plt.suptitle('Pair Plot of Iris Features by Species', y=1.02)
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

plot_df = X_test.copy()
plot_df['actual_species'] = y_test
plot_df['predicted_species'] = y_pred

plot_df['actual_species_name'] = plot_df['actual_species'].map(lambda x: iris.target_names[x])
plot_df['predicted_species_name'] = plot_df['predicted_species'].map(lambda x: iris.target_names[x])

feature1 = 'petal length (cm)'
feature2 = 'petal width (cm)'

plt.figure(figsize=(15, 6))

plt.subplot(1, 2, 1)
sns.scatterplot(data=plot_df, x=feature1, y=feature2, hue='actual_species_name', palette='viridis', s=100, alpha=0.8)
plt.title('Actual Species (Test Data)')
plt.xlabel(feature1)
plt.ylabel(feature2)
plt.legend(title='Species')
plt.grid(True, linestyle='--', alpha=0.6)

plt.subplot(1, 2, 2)
sns.scatterplot(data=plot_df, x=feature1, y=feature2, hue='predicted_species_name', palette='viridis', s=100, alpha=0.8)
plt.title('Predicted Species (Test Data)')
plt.xlabel(feature1)
plt.ylabel(feature2)
plt.legend(title='Species')
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()




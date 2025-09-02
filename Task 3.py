import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt

df_bank = pd.read_csv('bank-full.csv', delimiter=';')

print("First 5 rows of bank-full.csv:")
print(df_bank.head().to_string())
print("\nDataFrame info:")
print(df_bank.info())

#Data Preprocessing
df_bank['y'] = df_bank['y'].apply(lambda x: 1 if x == 'yes' else 0)

categorical_cols = df_bank.select_dtypes(include='object').columns

df_encoded = pd.get_dummies(df_bank, columns=categorical_cols, drop_first=True)

X = df_encoded.drop('y', axis=1)
y = df_encoded['y']

# Model Building
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

dt_classifier = DecisionTreeClassifier(random_state=42, max_depth=5)

dt_classifier.fit(X_train, y_train)

y_pred = dt_classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy of the Decision Tree Classifier: {accuracy:.2f}\n")

print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# Visualization
plt.figure(figsize=(25, 15))
plot_tree(dt_classifier,
          feature_names=X.columns.tolist(),
          class_names=['No Purchase', 'Purchase'],
          filled=True,
          rounded=True,
          fontsize=10)
plt.title('Decision Tree Classifier', fontsize=20)
plt.tight_layout()
plt.savefig('decision_tree_classifier.png')
plt.show()

print("Decision tree visualization saved as 'decision_tree_classifier.png'")
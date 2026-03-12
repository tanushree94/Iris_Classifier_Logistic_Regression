#%%
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
#%%
class IrisClassifier:
    def __init__(self):
        self.model = None

    def train(self, X_train, y_train, c_value):
        self.model = LogisticRegression(C=c_value, max_iter=200)
        self.model.fit(X_train, y_train)

    def test(self, X_test, y_test):
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        return acc, preds

def print_result(c_value, accuracy):
    print("Tested C:", c_value, "| Accuracy:", round(accuracy, 4))

def load_features_and_target_from_csv(csv_path):
    df = pd.read_csv(csv_path)

    X = df.drop(columns=["target","flower_name"])
    y = df["target"]
    return X, y
#%%
def main():

    csv_path = "iris_clean.csv"
    X, y = load_features_and_target_from_csv(csv_path)

    print("\nColumns:", list(X.columns))
    print("X shape:", X.shape, "| y length:", len(y))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    print("X_train")
    print(X_train)
    print("\nX_test")
    print(X_test)
    print("\ny_train")
    print(y_train)
    print("\ny_test")
    print(y_test)

    clf = IrisClassifier()

    c_values = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
    best_c = None
    best_acc = -1.0

    for c in c_values:
        clf.train(X_train, y_train, c)
        acc, preds = clf.test(X_test, y_test)
        print_result(c, acc)

        if acc > best_acc:
            best_acc = acc
            best_c = c

    printed = 0
    while printed < 1:
        print("Best C:", best_c)
        print("Best Accuracy:", round(best_acc, 2))
        printed += 1

if __name__ == "__main__":
    main()
# %%

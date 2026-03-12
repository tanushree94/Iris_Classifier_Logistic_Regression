#%%
import pandas as pd
from sklearn.datasets import load_iris
#%%
def main():

    iris = load_iris()

    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target

    df["flower_name"] = df["target"].apply(lambda x: iris.target_names[x])

    print(df.head())

    print(df.info())

    print(df.describe())

    counts = df["target"].value_counts().sort_index()
    for label, cnt in counts.items():
        print("Class", label, ":", cnt)

    iris_output_csv = "iris_clean.csv"
    df.to_csv(iris_output_csv, index=False)
    print("\nData saved in:", iris_output_csv)

if __name__ == "__main__":
    main()
# %%

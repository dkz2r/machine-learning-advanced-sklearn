import seaborn as sns

penguins = sns.load_dataset("penguins")
penguins.to_csv("episodes/data/penguins.csv", index=False)

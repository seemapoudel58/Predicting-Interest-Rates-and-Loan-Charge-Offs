import pandas as pd

df = pd.read_csv("data/P2P_Macro_Data.csv")

df_subset = df[df["issue_year"].isin([2012])]

df_subset.to_csv("data/P2P_Macro_Data_2012.csv", index=False)
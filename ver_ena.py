import pandas as pd
df = pd.read_excel("dados/ENA_DIARIO_SUBSISTEMA_2005.xlsx", nrows=3)
print(df.columns.tolist())
print(df.head(3).to_string())
import pandas as pd
import glob
import os

arquivos = sorted(glob.glob("dados/CVU_USINA_TERMICA_*.xlsx"))
print(f"Arquivos encontrados: {len(arquivos)}")
for f in arquivos:
      df = pd.read_excel(f, nrows=2)
      print(f"{os.path.basename(f)}: {list(df.columns)}")
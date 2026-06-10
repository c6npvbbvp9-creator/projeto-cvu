import os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
      "cod_usinaplanejamento", "id_subsistema_enc", "tipo_combustivel_enc",
      "usina_target_enc", "semana_do_ano", "mes", "ano", "cambio_usd_brl",
      "ipca", "cvu_lag_1", "cvu_lag_4", "cvu_lag_52", "flag_cvu_zero",
      "preco_brent", "preco_gas_intl", "preco_carvao",
      "preco_combustivel_relevante", "pld_semanal",
  ]

modelo = XGBRegressor()
modelo.load_model(os.path.join(BASE_DIR, "modelo_cvu.json"))

val = pd.read_csv(os.path.join(BASE_DIR, "validacao.csv"), sep=";", decimal=",", encoding="utf-8-sig")
val = val.replace([np.inf, -np.inf], np.nan).dropna(subset=["val_cvu"])
val = val[val["val_cvu"] >= 10]

val["pred"] = modelo.predict(val[FEATURES])
val["erro_abs"] = (val["val_cvu"] - val["pred"]).abs()
val["mape"] = val["erro_abs"] / val["val_cvu"] * 100

resumo = (
      val.groupby(["cod_usinaplanejamento", "nom_usina", "tipo_combustivel"])
      .agg(
          mape_medio=("mape", "mean"),
          mae=("erro_abs", "mean"),
          cvu_medio=("val_cvu", "mean"),
          n_semanas=("val_cvu", "count"),
      )
      .reset_index()
      .sort_values("mape_medio", ascending=False)
  )

print("=== TOP 20 USINAS COM MAIOR ERRO (Validação 2025) ===\n")
print(resumo.head(20).to_string(index=False))

print("\n=== MAPE MÉDIO POR COMBUSTÍVEL ===\n")
print(val.groupby("tipo_combustivel")["mape"].mean().sort_values(ascending=False).to_string())
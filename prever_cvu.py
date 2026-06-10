import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from xgboost import XGBRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
      "cod_usinaplanejamento", "id_subsistema_enc", "tipo_combustivel_enc",
      "usina_target_enc", "semana_do_ano", "mes", "ano", "cambio_usd_brl",
      "ipca", "cvu_lag_1", "cvu_lag_4", "cvu_lag_52", "flag_cvu_zero",
      "preco_brent", "preco_gas_intl", "preco_carvao",
      "preco_combustivel_relevante", "pld_semanal",
      "cvu_lag_2", "cvu_lag_8", "cvu_lag_26",
      "cvu_rolling_mean_4", "cvu_rolling_mean_12", "cvu_rolling_std_4",
      "cvu_delta_1", "cvu_desvio_regime",
      "ena_bruta_pct_mlt", "ena_arm_pct_mlt",
  ]

print("Carregando modelos (Ensemble XGBoost + LightGBM)...")
xgb = XGBRegressor()
xgb.load_model(os.path.join(BASE_DIR, "modelo_cvu.json"))
booster = lgb.Booster(model_file=os.path.join(BASE_DIR, "modelo_lgbm.txt"))
print("  Modelos carregados.")

print("\nCarregando conjunto de teste...")
teste = pd.read_csv(os.path.join(BASE_DIR, "teste.csv"), sep=";", decimal=",", encoding="utf-8-sig")
teste = teste.replace([np.inf, -np.inf], np.nan).dropna(subset=["val_cvu"])

X = teste[FEATURES]
pred_xgb   = xgb.predict(X)
pred_lgbm  = booster.predict(X)
pred_final = (pred_xgb + pred_lgbm) / 2

resultado = teste[["dat_iniciosemana", "nom_usina", "id_subsistema", "tipo_combustivel", "val_cvu"]].copy()
resultado["cvu_previsto"] = pred_final
resultado["erro_abs"]     = (resultado["val_cvu"] - resultado["cvu_previsto"]).abs()
resultado["erro_pct"]     = resultado["erro_abs"] / resultado["val_cvu"] * 100

resultado = resultado.sort_values("dat_iniciosemana").reset_index(drop=True)

saida = os.path.join(BASE_DIR, "previsoes_teste.csv")
resultado.to_csv(saida, index=False, sep=";", decimal=",", encoding="utf-8-sig")

print(f"\nPrevisões salvas em: previsoes_teste.csv")
print(f"\nAmostra:")
print(resultado[resultado["val_cvu"] >= 10].head(10).to_string(index=False))

mask = resultado["val_cvu"] >= 10
print(f"\nMAPE final (teste 2026): {resultado[mask]['erro_pct'].mean():.2f}%")
print(f"MAE  final (teste 2026): {resultado[mask]['erro_abs'].mean():.2f} R$/MWh")
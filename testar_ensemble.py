import os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
      "cod_usinaplanejamento", "id_subsistema_enc", "tipo_combustivel_enc",
      "usina_target_enc", "semana_do_ano", "mes", "ano", "cambio_usd_brl",
      "ipca", "cvu_lag_1", "cvu_lag_4", "cvu_lag_52", "flag_cvu_zero",
      "preco_brent", "preco_gas_intl", "preco_carvao",
      "preco_combustivel_relevante", "pld_semanal",
      "cvu_lag_2", "cvu_lag_8", "cvu_lag_26",
      "cvu_rolling_mean_4", "cvu_rolling_mean_12", "cvu_rolling_std_4",
      "cvu_delta_1", "cvu_desvio_regime","ena_bruta_pct_mlt",
      "ena_arm_pct_mlt",
  ]
TARGET = "val_cvu"

treino = pd.read_csv(os.path.join(BASE_DIR, "treino.csv"), sep=";", decimal=",", encoding="utf-8-sig")
val    = pd.read_csv(os.path.join(BASE_DIR, "validacao.csv"), sep=";", decimal=",", encoding="utf-8-sig")
teste  = pd.read_csv(os.path.join(BASE_DIR, "teste.csv"), sep=";", decimal=",", encoding="utf-8-sig")

for df in [treino, val, teste]:
      df.replace([np.inf, -np.inf], np.nan, inplace=True)
treino = treino.dropna(subset=[TARGET])
val    = val.dropna(subset=[TARGET])
teste  = teste.dropna(subset=[TARGET])

X_treino, y_treino = treino[FEATURES], treino[TARGET]
X_val,    y_val    = val[FEATURES],    val[TARGET]
X_teste,  y_teste  = teste[FEATURES],  teste[TARGET]

print("Treinando XGBoost...")
xgb = XGBRegressor(
      n_estimators=1000, learning_rate=0.05, max_depth=6,
      subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
      random_state=42, n_jobs=-1, early_stopping_rounds=50, eval_metric="rmse",
  )
xgb.fit(X_treino, y_treino, eval_set=[(X_val, y_val)], verbose=False)

print("Treinando LightGBM...")
lgbm = LGBMRegressor(
      n_estimators=2000, learning_rate=0.02, max_depth=7, num_leaves=63,
      subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
      random_state=42, n_jobs=-1, verbose=-1,
  )
lgbm.fit(X_treino, y_treino,
      eval_set=[(X_val, y_val)],
      callbacks=[__import__("lightgbm").early_stopping(50, verbose=False)])

def avaliar(nome, y_real, y_pred):
      mask = y_real >= 10
      mape = mean_absolute_percentage_error(y_real[mask], y_pred[mask]) * 100
      rmse = np.sqrt(mean_squared_error(y_real, y_pred))
      mae  = mean_absolute_error(y_real, y_pred)
      print(f"  {nome}: MAPE {mape:.2f}%  RMSE {rmse:.2f}  MAE {mae:.2f}")

print("\n=== Resultados ===")
pred_xgb_val  = xgb.predict(X_val)
pred_lgbm_val = lgbm.predict(X_val)
pred_xgb_test  = xgb.predict(X_teste)
pred_lgbm_test = lgbm.predict(X_teste)

print("\nValidação 2025:")
avaliar("XGBoost", y_val, pred_xgb_val)
avaliar("LightGBM", y_val, pred_lgbm_val)
avaliar("Ensemble 50/50", y_val, (pred_xgb_val + pred_lgbm_val) / 2)
avaliar("Ensemble 60xgb/40lgbm", y_val, pred_xgb_val * 0.6 + pred_lgbm_val * 0.4)

print("\nTeste 2026:")
avaliar("XGBoost", y_teste, pred_xgb_test)
avaliar("LightGBM", y_teste, pred_lgbm_test)
avaliar("Ensemble 50/50", y_teste, (pred_xgb_test + pred_lgbm_test) / 2)
avaliar("Ensemble 60xgb/40lgbm", y_teste, pred_xgb_test * 0.6 + pred_lgbm_test * 0.4)

print("\nEnsemble alternativo:")
avaliar("20xgb/80lgbm - Val",   y_val,   pred_xgb_val  * 0.2 + pred_lgbm_val  * 0.8)
avaliar("20xgb/80lgbm - Teste", y_teste, pred_xgb_test * 0.2 + pred_lgbm_test * 0.8)

xgb.save_model(os.path.join(BASE_DIR, "modelo_cvu.json"))
print("Modelo XGBoost salvo em: modelo_cvu.json")

lgbm._Booster.save_model(os.path.join(BASE_DIR, "modelo_lgbm.txt"))
print("\nModelo LightGBM salvo em: modelo_lgbm.txt")
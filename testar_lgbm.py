import os
import pandas as pd
import numpy as np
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

print("Treinando LightGBM...")
modelo = LGBMRegressor(
      n_estimators=2000,
      learning_rate=0.02,
      max_depth=7,
      num_leaves=63,
      subsample=0.8,
      colsample_bytree=0.8,
      min_child_samples=20,
      random_state=42,
      n_jobs=-1,
      verbose=-1,
  )
modelo.fit(
      X_treino, y_treino,
      eval_set=[(X_val, y_val)],
      callbacks=[__import__("lightgbm").early_stopping(50, verbose=False),
                 __import__("lightgbm").log_evaluation(100)],
  )

def avaliar(nome, y_real, y_pred):
      mask = y_real >= 10
      mape = mean_absolute_percentage_error(y_real[mask], y_pred[mask]) * 100
      rmse = np.sqrt(mean_squared_error(y_real, y_pred))
      mae  = mean_absolute_error(y_real, y_pred)
      print(f"\n  [{nome}]")
      print(f"    MAPE : {mape:.2f}%")
      print(f"    RMSE : {rmse:.2f} R$/MWh")
      print(f"    MAE  : {mae:.2f} R$/MWh")

print("\nAvaliando LightGBM...")
avaliar("Validação 2025", y_val,   modelo.predict(X_val))
avaliar("Teste 2026",     y_teste, modelo.predict(X_teste))

print("\nImportância das features:")
imp = pd.Series(modelo.feature_importances_, index=FEATURES).sort_values(ascending=False)
for feat, v in imp.items():
      print(f"  {feat:<30} {v}")
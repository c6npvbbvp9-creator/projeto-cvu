import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_percentage_error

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

mask_val  = y_val   >= 10
mask_test = y_teste >= 10

grid = {
      "num_leaves":        [31, 63, 95, 127],
      "min_child_samples": [10, 20, 50],
      "learning_rate":     [0.01, 0.02, 0.05],
  }

resultados = []
total = len(grid["num_leaves"]) * len(grid["min_child_samples"]) * len(grid["learning_rate"])
i = 0

for nl in grid["num_leaves"]:
      for mcs in grid["min_child_samples"]:
          for lr in grid["learning_rate"]:
              i += 1
              modelo = lgb.LGBMRegressor(
                  n_estimators=3000, learning_rate=lr,
                  num_leaves=nl, min_child_samples=mcs,
                  max_depth=7, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, n_jobs=-1, verbose=-1,
              )
              modelo.fit(
                  X_treino, y_treino,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False)],
              )
              pred_val  = modelo.predict(X_val)
              pred_test = modelo.predict(X_teste)
              mape_val  = mean_absolute_percentage_error(y_val[mask_val],   pred_val[mask_val])  * 100
              mape_test = mean_absolute_percentage_error(y_teste[mask_test], pred_test[mask_test]) * 100
              resultados.append({
                  "num_leaves": nl, "min_child_samples": mcs, "learning_rate": lr,
                  "mape_val": round(mape_val, 3), "mape_test": round(mape_test, 3),
                  "best_iter": modelo.best_iteration_,
              })
              print(f"[{i:2d}/{total}] nl={nl:3d} mcs={mcs:2d} lr={lr:.2f} → val {mape_val:.2f}%  test {mape_test:.2f}%")

res = pd.DataFrame(resultados).sort_values("mape_val")
print("\n=== TOP 5 por MAPE Validação ===")
print(res.head(5).to_string(index=False))
print("\n=== TOP 5 por MAPE Teste ===")
print(res.sort_values("mape_test").head(5).to_string(index=False))
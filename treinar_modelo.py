import os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
      "cod_usinaplanejamento",
      "id_subsistema_enc",
      "tipo_combustivel_enc",
      "usina_target_enc",
      "semana_do_ano",
      "mes",
      "ano",
      "cambio_usd_brl",
      "ipca",
      "cvu_lag_1",
      "cvu_lag_4",
      "cvu_lag_52",
      "flag_cvu_zero",
      "preco_brent",
      "preco_gas_intl",
      "preco_carvao",
      "preco_combustivel_relevante", 
      "pld_semanal",
      "cvu_lag_2",
      "cvu_lag_8",
      "cvu_lag_26",
      "cvu_rolling_mean_4",
      "cvu_rolling_mean_12",
      "cvu_rolling_std_4",
  ]
TARGET = "val_cvu"

  # ── 1. Carregar conjuntos ─────────────────────────────────────────────────────
print("Carregando conjuntos...")
treino = pd.read_csv(os.path.join(BASE_DIR, "treino.csv"),    sep=";", decimal=",", encoding="utf-8-sig")
val    = pd.read_csv(os.path.join(BASE_DIR, "validacao.csv"), sep=";", decimal=",", encoding="utf-8-sig")
teste  = pd.read_csv(os.path.join(BASE_DIR, "teste.csv"),     sep=";", decimal=",", encoding="utf-8-sig")

print(f"  Treino:    {treino.shape}")
print(f"  Validação: {val.shape}")
print(f"  Teste:     {teste.shape}")

  # Remover linhas com target inválido
treino = treino.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])
val    = val.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])
teste  = teste.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])

X_treino = treino[FEATURES]
y_treino = treino[TARGET]
X_val    = val[FEATURES]
y_val    = val[TARGET]
X_teste  = teste[FEATURES]
y_teste  = teste[TARGET]

print(f"\nApós limpeza:")
print(f"  Treino:    {X_treino.shape}")
print(f"  Validação: {X_val.shape}")
print(f"  Teste:     {X_teste.shape}")


  # ── 2. Treinar modelo ─────────────────────────────────────────────────────────
print("\nTreinando XGBoost...")
modelo = XGBRegressor(
      n_estimators=1000,
      learning_rate=0.05,
      max_depth=6,
      subsample=0.8,
      colsample_bytree=0.8,
      min_child_weight=5,
      random_state=42,
      n_jobs=-1,
      early_stopping_rounds=50,
      eval_metric="rmse",
  )

modelo.fit(
      X_treino, y_treino,
      eval_set=[(X_val, y_val)],
      verbose=100,
  )
print(f"  Melhor iteração: {modelo.best_iteration}")


  # ── 3. Avaliar ────────────────────────────────────────────────────────────────
def avaliar(nome, y_real, y_pred):
      mask = y_real >= 10
      mape = mean_absolute_percentage_error(y_real[mask], y_pred[mask]) * 100
      rmse = np.sqrt(mean_squared_error(y_real, y_pred))
      mae  = mean_absolute_error(y_real, y_pred)
      print(f"\n  [{nome}]")
      print(f"    MAPE : {mape:.2f}%  (filtrando CVU < 10 R$/MWh)")
      print(f"    RMSE : {rmse:.2f} R$/MWh")
      print(f"    MAE  : {mae:.2f} R$/MWh")
      return mape

print("\nAvaliando modelo...")
avaliar("Validação 2025", y_val,   modelo.predict(X_val))
avaliar("Teste 2026",     y_teste, modelo.predict(X_teste))


  # ── 4. Importância das features ───────────────────────────────────────────────
print("\nImportância das features:")
importancia = pd.Series(modelo.feature_importances_, index=FEATURES)
importancia = importancia.sort_values(ascending=False)
for feat, imp in importancia.items():
      barra = "█" * int(imp * 50)
      print(f"  {feat:<25} {barra} {imp:.4f}")


  # ── 5. Salvar modelo ──────────────────────────────────────────────────────────
modelo.save_model(os.path.join(BASE_DIR, "modelo_cvu.json"))
print("\nModelo salvo em: modelo_cvu.json")
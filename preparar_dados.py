import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

  # ── 1. Carregar dataset ───────────────────────────────────────────────────────
print("Carregando dataset...")
df = pd.read_csv(
      os.path.join(BASE_DIR, "dataset_cvu_v2.csv"),
      sep=";", decimal=",", encoding="utf-8-sig"
  )
df["dat_iniciosemana"] = pd.to_datetime(df["dat_iniciosemana"])
print(f"  → {len(df):,} linhas × {df.shape[1]} colunas")


  # ── 2. Remover colunas auxiliares ─────────────────────────────────────────────
print("\nRemovendo colunas auxiliares...")
df = df.drop(columns=["nom_norm", "dat_fimsemana", "nom_semanaoperativa",
                         "ano_referencia", "mes_referencia", "num_revisao"])
print(f"  → {df.shape[1]} colunas restantes")

# ── Remover usinas fictícias (blocos DECOMP, não são usinas reais) ─────────────
print("\nRemovendo usinas fictícias (blocos DECOMP)...")
antes = len(df)
sufixos = ("_F", "_TC", "_L22", "_L_7", "_L1", "_L13", "_L15", "_VL22", "_VL_7", "_PCS")
mask_ficticia = df["nom_usina"].str.endswith(sufixos, na=False)
df = df[~mask_ficticia].reset_index(drop=True)
print(f"  → Removidas: {antes - len(df):,} linhas | Restantes: {len(df):,}")
  
 # ── Lags adicionais e médias móveis ───────────────────────────────────────────
print("\nComputando lags adicionais e médias móveis...")
df = df.sort_values(["cod_usinaplanejamento", "dat_iniciosemana"]).reset_index(drop=True)
g = df.groupby("cod_usinaplanejamento")["val_cvu"]
df["cvu_lag_2"]           = g.shift(2)
df["cvu_lag_8"]           = g.shift(8)
df["cvu_lag_26"]          = g.shift(26)
df["cvu_rolling_mean_4"]  = g.transform(lambda x: x.shift(1).rolling(4, min_periods=2).mean())
df["cvu_rolling_mean_12"] = g.transform(lambda x: x.shift(1).rolling(12, min_periods=4).mean())
df["cvu_rolling_std_4"]   = g.transform(lambda x: x.shift(1).rolling(4, min_periods=2).std()) 

df["cvu_delta_1"]       = df["cvu_lag_1"] - df["cvu_lag_2"]
df["cvu_desvio_regime"] = (df["cvu_lag_1"] - df["cvu_rolling_mean_12"]) / (df["cvu_rolling_mean_12"] + 1)

  # ── 3. Tratar zeros em val_cvu ────────────────────────────────────────────────
print("\nTratando zeros em val_cvu...")
zeros = (df["val_cvu"] == 0).sum()
print(f"  → {zeros:,} registros com CVU = 0")

  # Criar flag para zeros (pode ser informativo para o modelo)
df["flag_cvu_zero"] = (df["val_cvu"] == 0).astype(int)

  # Substituir zero pela mediana da própria usina
mediana_por_usina = df[df["val_cvu"] > 0].groupby("cod_usinaplanejamento")["val_cvu"].median()
df["val_cvu"] = df.apply(
      lambda r: mediana_por_usina.get(r["cod_usinaplanejamento"], np.nan)
      if r["val_cvu"] == 0 else r["val_cvu"],
      axis=1
  )
print(f"  → Zeros substituídos pela mediana de cada usina")


  # ── 4. Tratar tipo_combustivel ausente ────────────────────────────────────────
print("\nTratando tipo_combustivel ausente...")
sem_comb = df["tipo_combustivel"].isna().sum()
print(f"  → {sem_comb:,} registros sem combustível → classificados como 'Desconhecido'")
df["tipo_combustivel"] = df["tipo_combustivel"].fillna("Desconhecido")


  # ── 5. Tratar NaN nos lags ────────────────────────────────────────────────────
print("\nTratando NaN nos lags...")

  # Para cada usina, preenche lags faltantes com a mediana da usina
for lag_col in ["cvu_lag_1", "cvu_lag_2", "cvu_lag_4", "cvu_lag_8", "cvu_lag_26", "cvu_lag_52",
                  "cvu_rolling_mean_4", "cvu_rolling_mean_12", "cvu_rolling_std_4"]:
      mediana = df.groupby("cod_usinaplanejamento")["val_cvu"].transform("median")
      df[lag_col] = df[lag_col].fillna(mediana)

nans_restantes = df[["cvu_lag_1", "cvu_lag_4", "cvu_lag_52"]].isna().sum().sum()
print(f"  → NaN restantes nos lags: {nans_restantes}")

# ── Tratar NaN nos preços de combustível ──────────────────────────────────────
print("\nTratando NaN em preços de combustível...")
for col in ["preco_brent", "preco_gas_intl", "preco_carvao", "preco_combustivel_relevante"]:
      if col in df.columns:
          df[col] = df[col].fillna(0)
print("  → NaN preenchidos com 0 para usinas sem preço de mercado (nuclear, biomassa)")

 # ── Tratar NaN no PLD ─────────────────────────────────────────────────────────
print("\nTratando NaN no PLD...")
mediana_pld = df.groupby("id_subsistema")["pld_semanal"].transform("median")
df["pld_semanal"] = df["pld_semanal"].fillna(mediana_pld)
print(f"  → NaN restantes: {df['pld_semanal'].isna().sum()}")
  # ── 6. Codificar variáveis categóricas ────────────────────────────────────────
print("\nCodificando variáveis categóricas...")

# ── Padronizar nomes de combustível ───────────────────────────────────────────
print("\nPadronizando categorias de combustível...")
mapa_padronizacao = {
      "Gás natural":             "Gás Natural",
      "Carvão":                  "Carvão Mineral",
      "Carvão Mineral Nacional": "Carvão Mineral",
      "Óleo Combustível B1":     "Óleo Combustível",
  }
df["tipo_combustivel"] = df["tipo_combustivel"].replace(mapa_padronizacao)
print(f"  Categorias finais: {sorted(df['tipo_combustivel'].unique())}")

  # ── Corrigir NaN restantes nos lags com mediana global ────────────────────────
media_global_lag = df["val_cvu"].median()
for lag_col in ["cvu_lag_1", "cvu_lag_4", "cvu_lag_52"]:
      df[lag_col] = df[lag_col].fillna(media_global_lag)
print(f"\n  NaN nos lags após correção: {df[['cvu_lag_1','cvu_lag_4','cvu_lag_52']].isna().sum().sum()}")
  
  # Label encoding para subsistema e combustível
le_sub  = LabelEncoder()
le_comb = LabelEncoder()

df["id_subsistema_enc"]    = le_sub.fit_transform(df["id_subsistema"])
df["tipo_combustivel_enc"] = le_comb.fit_transform(df["tipo_combustivel"])

print(f"  Subsistemas: {dict(zip(le_sub.classes_, le_sub.transform(le_sub.classes_)))}")
print(f"  Combustíveis: {list(le_comb.classes_)}")


  # ── 7. Target encoding para usina ────────────────────────────────────────────
print("\nAplicando target encoding nas usinas...")

  # Calculado apenas no conjunto de treino (2023-2024) para evitar data leakage
treino_mask = df["ano"] <= 2024
target_enc  = df[treino_mask].groupby("cod_usinaplanejamento")["val_cvu"].mean()
df["usina_target_enc"] = df["cod_usinaplanejamento"].map(target_enc)

  # Usinas sem histórico no treino recebem a média global
media_global = df[treino_mask]["val_cvu"].mean()
df["usina_target_enc"] = df["usina_target_enc"].fillna(media_global)
print(f"  → Média global de CVU (treino): {media_global:.2f} R$/MWh")


  # ── 8. Divisão treino / validação / teste ─────────────────────────────────────
print("\nDividindo em treino / validação / teste...")

treino = df[df["ano"] <= 2024].copy()
val    = df[df["ano"] == 2025].copy()
teste  = df[df["ano"] == 2026].copy()

print(f"  Treino  (2005-2024): {len(treino):,} linhas")
print(f"  Validação    (2025): {len(val):,} linhas")
print(f"  Teste        (2026): {len(teste):,} linhas")


  # ── 9. Definir features e target ──────────────────────────────────────────────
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
        "cvu_delta_1",
        "cvu_desvio_regime",
      "ena_bruta_pct_mlt",
      "ena_arm_pct_mlt",
  ]
TARGET = "val_cvu"

X_treino = treino[FEATURES]
y_treino = treino[TARGET]
X_val    = val[FEATURES]
y_val    = val[TARGET]
X_teste  = teste[FEATURES]
y_teste  = teste[TARGET]

print(f"\nFeatures selecionadas ({len(FEATURES)}):")
for f in FEATURES:
      print(f"  - {f}")


  # ── 10. Salvar conjuntos ──────────────────────────────────────────────────────
print("\nSalvando conjuntos...")
treino.to_csv(os.path.join(BASE_DIR, "treino.csv"), index=False, sep=";", decimal=",", encoding="utf-8-sig")
val.to_csv(   os.path.join(BASE_DIR, "validacao.csv"), index=False, sep=";", decimal=",", encoding="utf-8-sig")
teste.to_csv( os.path.join(BASE_DIR, "teste.csv"), index=False, sep=";", decimal=",", encoding="utf-8-sig")

print(f"  treino.csv    → {len(treino):,} linhas")
print(f"  validacao.csv → {len(val):,} linhas")
print(f"  teste.csv     → {len(teste):,} linhas")
print("\nPasso 2 concluído.")
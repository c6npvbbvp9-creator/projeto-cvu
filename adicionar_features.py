import os
import pandas as pd
import numpy as np
import requests
import glob
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Carregando dataset base...")
df = pd.read_csv(
      os.path.join(BASE_DIR, "dataset_cvu.csv"),
      sep=";", decimal=",", encoding="utf-8-sig"
  )
df["dat_iniciosemana"] = pd.to_datetime(df["dat_iniciosemana"])
print(f"  → {len(df):,} linhas")


  # ── 1. PLD semanal por submercado ─────────────────────────────────────────────
def coletar_pld_local():
      print("\nCarregando PLD semanal (arquivos locais)...")
      arquivos = sorted(glob.glob(os.path.join(BASE_DIR, "dados", "pld_media_semanal_*.csv")))
      dfs = []
      for arq in arquivos:
          if os.path.exists(arq):
              d = pd.read_csv(arq, sep=None, engine="python")
              dfs.append(d)
              print(f"  → {os.path.basename(arq)}: {len(d):,} registros")

      pld = pd.concat(dfs, ignore_index=True)

      # Padronizar data
      pld["dat_iniciosemana"] = pd.to_datetime(pld["SEMANA"], dayfirst=True)

      # Mapear submercado para o padrão do ONS
      mapa_sub = {
          "NORDESTE":   "NE",
          "NORTE":      "N",
          "SUDESTE/CO": "SE",
          "SUDESTE":    "SE",
          "SUL":        "S",
      }
      pld["id_subsistema"] = pld["SUBMERCADO"].map(mapa_sub)
      pld = pld.rename(columns={"PLD_MEDIA_SEMANA": "pld_semanal"})

      # Manter só o que precisamos
      pld = pld[["dat_iniciosemana", "id_subsistema", "pld_semanal"]].dropna()
      print(f"  Total: {len(pld):,} registros | semanas: {pld['dat_iniciosemana'].nunique()}")
      return pld

 # ── ENA por Subsistema ────────────────────────────────────────────────────────
def coletar_ena():
      print("\nCarregando ENA diário por subsistema...")
      arquivos = sorted(glob.glob(os.path.join(BASE_DIR, "dados", "ENA_DIARIO_SUBSISTEMA_*.xlsx")))
      dfs = []
      for arq in arquivos:
          try:
              df = pd.read_excel(arq, engine="openpyxl")
              df.columns = df.columns.str.strip().str.lower()
              dfs.append(df)
          except Exception as e:
              print(f"  Aviso: {os.path.basename(arq)} → {e}")
      ena = pd.concat(dfs, ignore_index=True)
      ena["ena_data"] = pd.to_datetime(ena["ena_data"])
      ena = ena.sort_values(["id_subsistema", "ena_data"])
      ena = ena.set_index("ena_data")
      ena_semanal = (
          ena.groupby("id_subsistema")[
              ["ena_bruta_regiao_percentualmlt", "ena_armazenavel_regiao_percentualmlt"]
          ]
          .resample("W-SAT")
          .mean()
          .reset_index()
          .rename(columns={
              "ena_data": "dat_iniciosemana",
              "ena_bruta_regiao_percentualmlt":      "ena_bruta_pct_mlt",
              "ena_armazenavel_regiao_percentualmlt": "ena_arm_pct_mlt",
          })
      )
      print(f"  → {len(ena_semanal):,} registros | {ena_semanal['dat_iniciosemana'].nunique()} semanas")
      return ena_semanal

  # ── 2. Preços internacionais via Yahoo Finance ────────────────────────────────
def coletar_precos_mercado(inicio="2005-01-01"):
      print("\nColetando preços de combustíveis (Yahoo Finance)...")
      tickers = {
          "preco_brent":    "BZ=F",
          "preco_gas_intl": "NG=F",
          "preco_carvao":   "MTF=F",
      }
      resultado = pd.DataFrame()
      for nome, ticker in tickers.items():
          try:
              raw = yf.download(ticker, start=inicio, end="2026-12-31",
                                interval="1d", progress=False, auto_adjust=True)
              if isinstance(raw.columns, pd.MultiIndex):
                  raw.columns = raw.columns.get_level_values(0)
              serie = raw[["Close"]].rename(columns={"Close": nome})
              serie.index = pd.to_datetime(serie.index)
              serie = serie.resample("W-SAT").mean()
              resultado = serie if resultado.empty else resultado.join(serie, how="outer")
              print(f"  → {nome}: {len(serie)} semanas")
          except Exception as e:
              print(f"  Aviso: {nome} falhou ({e})")
      return resultado


  # ── 3. Mapear preço por tipo de combustível ───────────────────────────────────
def mapear_preco_combustivel(df, precos):
      print("\nMapeando preço por tipo de combustível...")
      mapa = {
          "Gás Natural":      "preco_gas_intl",
          "Petróleo":         "preco_brent",
          "Óleo Combustível": "preco_brent",
          "Diesel":           "preco_brent",
          "Carvão Mineral":   "preco_carvao",
      }
      df = df.set_index("dat_iniciosemana")
      if not precos.empty:
          df = df.join(precos, how="left")

      def get_preco(row):
          col = mapa.get(str(row.get("tipo_combustivel", "")))
          return row.get(col, np.nan) if col else np.nan

      df["preco_combustivel_relevante"] = df.apply(get_preco, axis=1)
      print(f"  → {df['preco_combustivel_relevante'].notna().sum():,} registros mapeados")
      return df.reset_index()


  # ── Main ──────────────────────────────────────────────────────────────────────
pld    = coletar_pld_local()
ena    = coletar_ena()
precos = coletar_precos_mercado()
df     = mapear_preco_combustivel(df, precos)

  # Join PLD pelo subsistema + semana
print("\nAdicionando PLD ao dataset...")
df = df.merge(pld, on=["dat_iniciosemana", "id_subsistema"], how="left")
preenchidos = df["pld_semanal"].notna().sum()
print(f"  → {preenchidos:,} registros com PLD ({preenchidos/len(df)*100:.1f}%)")
print("\nAdicionando ENA ao dataset...")
df = df.merge(ena, on=["dat_iniciosemana", "id_subsistema"], how="left")
print(f"  → {df['ena_bruta_pct_mlt'].notna().sum():,} registros com ENA ({df['ena_bruta_pct_mlt'].notna().mean()*100:.1f}%)")

saida = os.path.join(BASE_DIR, "dataset_cvu_v2.csv")
df.to_csv(saida, index=False, sep=";", decimal=",", encoding="utf-8-sig")

print(f"\nDataset v2 salvo: {saida}")
print(f"\nAmostra com PLD:")
cols = ["dat_iniciosemana", "nom_usina", "id_subsistema", "tipo_combustivel",
          "pld_semanal", "preco_combustivel_relevante", "val_cvu"]
print(df[cols].dropna(subset=["pld_semanal"]).head(5).to_string())
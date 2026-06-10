import os
import re
import unicodedata

import glob
import pandas as pd
import requests
import yfinance as yf

try:
      from rapidfuzz import fuzz, process
except ImportError:
      raise ImportError("Execute: pip install rapidfuzz")

  # ── Caminhos ──────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DADOS_DIR = os.path.join(BASE_DIR, "dados")

ARQUIVOS_ONS = sorted(glob.glob(os.path.join(DADOS_DIR, "CVU_USINA_TERMICA_*.xlsx")))
ARQ_CCEE = os.path.join(DADOS_DIR, "CUSTO_VARIAVEL_UNITARIO_CONJUNTURAL_2026.csv")
ARQ_SIGA = os.path.join(DADOS_DIR, "siga-empreendimentos-geracao.csv")

  # ── Mapeamento manual ─────────────────────────────────────────────────────────
MAPA_MANUAL = {
      "ANGRA 1":    "Urânio",
      "ANGRA 2":    "Urânio",
      "ST.CRUZ 34": "Gás Natural",
      "C.FURTADO":  "Gás Natural",
      "AUR.CHAVES": "Gás Natural",
      "PIRAT.12 O": "Petróleo",
      "CUIABA CC":  "Gás Natural",
      "SEROPEDICA": "Gás Natural",
      "N.VENECIA2": "Carvão Mineral",
      "J.LAC. A1":  "Carvão Mineral",
      "J.LAC. A2":  "Carvão Mineral",
      "LUIZORMELO": "Gás Natural",
      "CAMPOS":     "Gás Natural",
      "MARANHAOIV": "Gás Natural",
      "FIGUEIRA":   "Carvão Mineral",
      "TERMORIO":   "Gás Natural",
      "TERMOPE":    "Carvão Mineral",
      "CANDIOTA_3": "Carvão Mineral",
      "XAVANTES":   "Petróleo",
      "FGASPARIAN": "Gás Natural",
      "BAHIA_1":    "Gás Natural",
      "PARNAIB_IV": "Gás Natural",
      "PAU FERRO":  "Gás Natural",
      "P.PECEM1":   "Carvão Mineral",
      "P.PECEM2":   "Carvão Mineral",
      "MURICY":     "Gás Natural",
      "AREMBEPE":   "Gás Natural",
      "MADEIRA":    "Gás Natural",
      "MANAUARA":   "Gás Natural",
      "PONTA NEGR": "Gás Natural",
      "BARCARENA":  "Óleo Combustível",
      "TERMONE_F":  "Gás Natural",
      "S.TIARAJU":  "Carvão Mineral",
      "ATLAN_CSA":  "Carvão Mineral",
      "PSERGIPE I": "Gás Natural",
      "M.LAGO":     "Gás Natural",
      "PERNAMBU_3": "Carvão Mineral",
  }

  # Usinas fictícias (_F) herdam o combustível da usina base
SUFIXOS_FICTICIOS = ["_F", "_L22", "_L_7", "_VL22", "_VL_7", "_PCS"]


  # ── Auxiliar ──────────────────────────────────────────────────────────────────
def ler_csv(caminho):
      for enc in ["utf-8-sig", "utf-8", "latin-1", "cp1252"]:
          for sep in [";", ","]:
              try:
                  df = pd.read_csv(caminho, sep=sep, decimal=",", encoding=enc, low_memory=False)
                  if df.shape[1] > 1:
                      return df
              except Exception:
                  continue
      raise ValueError(f"Não foi possível ler: {caminho}")


def normalizar(nome):
      if pd.isna(nome):
          return ""
      nome = str(nome).upper().strip()
      nome = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode("ascii")
      return re.sub(r"\s+", " ", nome)


def combustivel_por_sufixo(nome_usina, mapa_completo):
      """Usinas fictícias herdam combustível removendo o sufixo."""
      for suf in SUFIXOS_FICTICIOS:
          if nome_usina.endswith(suf):
              base = nome_usina[: -len(suf)]
              if base in mapa_completo:
                  return mapa_completo[base]
      return None


  # ── 1. Carregar arquivos locais ───────────────────────────────────────────────
def carregar_ons():
      print("Carregando CVU ONS (2005-2026)...")
      dfs = []
      for caminho in ARQUIVOS_ONS:
          if not os.path.exists(caminho):
              print(f"  Aviso: não encontrado → {os.path.basename(caminho)}")
              continue
          try:
              df = pd.read_excel(caminho, engine="openpyxl")
              df.columns = df.columns.str.strip().str.lower()
              ano = os.path.basename(caminho).replace(".xlsx", "").split("_")[-1]
              print(f"  → {ano}: {len(df):,} registros")
              dfs.append(df)
          except Exception as e:
              print(f"  Erro ao ler {os.path.basename(caminho)}: {e}")

      df = pd.concat(dfs, ignore_index=True)
      df["dat_iniciosemana"] = pd.to_datetime(df["dat_iniciosemana"], dayfirst=True)
      df["dat_fimsemana"]    = pd.to_datetime(df["dat_fimsemana"],    dayfirst=True)
      df["val_cvu"]          = pd.to_numeric(df["val_cvu"], errors="coerce")

      df = (
          df.sort_values(["cod_usinaplanejamento", "dat_iniciosemana", "num_revisao"])
            .drop_duplicates(subset=["cod_usinaplanejamento", "dat_iniciosemana"], keep="last")
            .reset_index(drop=True)
      )
      print(f"  Total: {len(df):,} registros | {df['cod_usinaplanejamento'].nunique()} usinas")
      return df


def carregar_ccee():
      print("\nCarregando CVU Conjuntural CCEE...")
      df = ler_csv(ARQ_CCEE)
      df.columns = df.columns.str.strip()
      print(f"  → {len(df):,} registros | {df['SIGLA_PARCELA'].nunique()} usinas")
      return df


def carregar_siga():
      print("\nCarregando SIGA ANEEL...")
      df = ler_csv(ARQ_SIGA)
      df.columns = df.columns.str.strip()
      ute = df[
          df["SigTipoGeracao"].isin(["UTE", "UTN"]) &
          (df["DscFaseUsina"].str.contains("Opera", case=False, na=False))
      ].copy()
      print(f"  → {len(ute):,} usinas em operação (UTE + UTN)")
      return ute


  # ── 2. Crosswalk ──────────────────────────────────────────────────────────────
def montar_crosswalk(df_ons, df_ccee, df_siga):
      print("\nMontando crosswalk de combustível...")

      df_ons  = df_ons.copy()
      df_ccee = df_ccee.copy()
      df_siga = df_siga.copy()

      df_ons["nom_norm"]  = df_ons["nom_usina"].apply(normalizar)
      df_ccee["nom_norm"] = df_ccee["SIGLA_PARCELA"].apply(normalizar)
      df_siga["nom_norm"] = df_siga["NomEmpreendimento"].apply(normalizar)

      lookup_ccee = df_ccee[["nom_norm", "TIPO_COMBUSTIVEL"]].drop_duplicates("nom_norm")
      lookup_siga = df_siga[["nom_norm", "DscFonteCombustivel"]].drop_duplicates("nom_norm")

      nomes_ccee = lookup_ccee["nom_norm"].tolist()
      nomes_siga = lookup_siga["nom_norm"].tolist()

      def melhor_match(nome, candidatos, threshold=75):
          if not nome:
              return None
          res = process.extractOne(nome, candidatos, scorer=fuzz.token_sort_ratio)
          return res[0] if res and res[1] >= threshold else None

      usinas = df_ons[["cod_usinaplanejamento", "nom_usina", "nom_norm"]].drop_duplicates("cod_usinaplanejamento").copy()
      print(f"  Fuzzy match para {len(usinas)} usinas...")

      usinas["match_ccee"] = usinas["nom_norm"].apply(lambda x: melhor_match(x, nomes_ccee))
      usinas["match_siga"] = usinas["nom_norm"].apply(lambda x: melhor_match(x, nomes_siga))

      usinas = usinas.merge(
          lookup_ccee.rename(columns={"nom_norm": "match_ccee", "TIPO_COMBUSTIVEL": "comb_ccee"}),
          on="match_ccee", how="left"
      )
      usinas = usinas.merge(
          lookup_siga.rename(columns={"nom_norm": "match_siga", "DscFonteCombustivel": "comb_siga"}),
          on="match_siga", how="left"
      )

      # CCEE → SIGA → manual → sufixo fictício
      usinas["tipo_combustivel"] = usinas["comb_ccee"].fillna(usinas["comb_siga"])
      usinas["tipo_combustivel"] = usinas.apply(
          lambda r: MAPA_MANUAL.get(r["nom_usina"], r["tipo_combustivel"]), axis=1
      )

      # Montar mapa completo para resolver fictícias
      mapa_completo = dict(zip(usinas["nom_usina"], usinas["tipo_combustivel"]))
      usinas["tipo_combustivel"] = usinas.apply(
          lambda r: r["tipo_combustivel"]
          if pd.notna(r["tipo_combustivel"])
          else combustivel_por_sufixo(r["nom_usina"], mapa_completo),
          axis=1
      )

      total   = len(usinas)
      matched = usinas["tipo_combustivel"].notna().sum()
      sem     = usinas[usinas["tipo_combustivel"].isna()]["nom_usina"].tolist()
      print(f"  Combustível identificado: {matched}/{total} usinas")
      if sem:
          print(f"  Ainda sem match: {sem}")

      df_ons = df_ons.merge(
          usinas[["cod_usinaplanejamento", "tipo_combustivel"]],
          on="cod_usinaplanejamento", how="left"
      )
      return df_ons


  # ── 3. Dados externos ─────────────────────────────────────────────────────────
def coletar_cambio(inicio="2005-01-01"):
      print("\nColetando câmbio USD/BRL (Yahoo Finance)...")
      try:
          df = yf.download("BRL=X", start=inicio, end="2026-12-31",
                           interval="1d", progress=False, auto_adjust=True)
          if isinstance(df.columns, pd.MultiIndex):
              df.columns = df.columns.get_level_values(0)
          df = df[["Close"]].rename(columns={"Close": "cambio_usd_brl"})
          df.index = pd.to_datetime(df.index)
          df = df.resample("W-SAT").mean()
          print(f"  → {len(df)} semanas")
          return df
      except Exception as e:
          print(f"  Aviso: câmbio não coletado ({e})")
          return pd.DataFrame()


def coletar_ipca(inicio="01/01/2005"):
      print("Coletando IPCA mensal (BCB - série 433)...")
      url = (
          f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados"
          f"?formato=json&dataInicial={inicio}&dataFinal=31/12/2026"
      )
      headers = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}
      try:
          r = requests.get(url, headers=headers, timeout=30)
          r.raise_for_status()
          df = pd.DataFrame(r.json())
          df["data"]  = pd.to_datetime(df["data"], dayfirst=True)
          df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
          df = df.rename(columns={"valor": "ipca"}).set_index("data")
          df = df.resample("W-SAT").ffill()
          print(f"  → {len(df)} semanas")
          return df
      except Exception as e:
          print(f"  Aviso: IPCA não coletado ({e})")
          return pd.DataFrame()


  # ── 4. Montar dataset final ───────────────────────────────────────────────────
def montar_dataset(df_ons, cambio, ipca):
      print("\nMontando dataset final...")

      df = df_ons.set_index("dat_iniciosemana").sort_index()

      if not cambio.empty:
          cambio.index = pd.to_datetime(cambio.index)
          cambio = cambio[~cambio.index.duplicated()]
          df = df.join(cambio, how="left")

      if not ipca.empty:
          ipca.index = pd.to_datetime(ipca.index)
          ipca = ipca[~ipca.index.duplicated()]
          df = df.join(ipca, how="left")

      df["semana_do_ano"] = df.index.isocalendar().week.astype(int)
      df["mes"]           = df.index.month
      df["ano"]           = df.index.year

      df = df.reset_index().sort_values(["cod_usinaplanejamento", "dat_iniciosemana"])

      g = df.groupby("cod_usinaplanejamento")["val_cvu"]
      df["cvu_lag_1"]  = g.shift(1)
      df["cvu_lag_4"]  = g.shift(4)
      df["cvu_lag_52"] = g.shift(52)

      df = df.reset_index(drop=True)
      print(f"  → {len(df):,} linhas × {df.shape[1]} colunas")
      return df


  # ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
      df_ons  = carregar_ons()
      df_ccee = carregar_ccee()
      df_siga = carregar_siga()

      df_ons = montar_crosswalk(df_ons, df_ccee, df_siga)

      cambio = coletar_cambio()
      ipca   = coletar_ipca()

      dataset = montar_dataset(df_ons, cambio, ipca)

      saida = os.path.join(BASE_DIR, "dataset_cvu.csv")
      dataset.to_csv(saida, index=False, sep=";", decimal=",", encoding="utf-8-sig")

      print(f"\nDataset salvo em: {saida}")
      print(f"\nPrimeiras linhas:")
      print(dataset.head().to_string())
      print(f"\nColunas disponíveis:\n{list(dataset.columns)}")
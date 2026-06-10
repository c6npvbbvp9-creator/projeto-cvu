import pandas as pd

df = pd.read_csv('dados/siga-empreendimentos-geracao.csv', sep=';', encoding='latin-1', low_memory=False)
df.columns = df.columns.str.strip()

  # Sem filtro de tipo nem capacidade — busca geral
nomes = ['ANGRA', 'CUIABA', 'VENEZA', 'VENECIA', 'SEROPEDICA', 'ORMELINO', 'CAMPOS NOVOS']

filtro = df[
      df['NomEmpreendimento'].str.contains('|'.join(nomes), case=False, na=False)
  ]

print(filtro[['NomEmpreendimento', 'SigTipoGeracao', 'DscFonteCombustivel', 'SigUFPrincipal', 'MdaPotenciaFiscalizadaKw']].to_string())
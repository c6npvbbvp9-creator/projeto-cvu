import pandas as pd

df = pd.read_csv("previsoes_teste.csv", sep=";", decimal=",", encoding="utf-8-sig")
cuiaba = df[df["nom_usina"] == "CUIABA CC"].sort_values("dat_iniciosemana")

print("=== CUIABA CC - Todas as semanas de teste ===")
print(cuiaba[["dat_iniciosemana","val_cvu","cvu_previsto","erro_abs","erro_pct"]].to_string(index=False))
print(f"\nMAE medio:        {cuiaba['erro_abs'].mean():.2f} R$/MWh")
print(f"MAPE medio:       {cuiaba['erro_pct'].mean():.2f}%")
print(f"Max erro:         {cuiaba['erro_pct'].max():.2f}%")
print(f"CVU medio real:   {cuiaba['val_cvu'].mean():.2f}")
print(f"CVU medio previsto: {cuiaba['cvu_previsto'].mean():.2f}")
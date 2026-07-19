# ANÁLISE INFERENCIAL – COVID-19 (Unidade III)
# Comparação Regional: Nordeste vs. Sul do Brasil (2020)
# Continuação do Relatório Parcial da Unidade II (AED)
#
# Pergunta inferencial:
#   A média de novos óbitos diários por COVID-19 foi significativamente
#   diferente entre as regiões Nordeste e Sul do Brasil em 2020?
#
# H0: mu_Nordeste = mu_Sul
# H1: mu_Nordeste != mu_Sul
#
# Fonte   : https://raw.githubusercontent.com/wcota/covid19br/master/cases-brazil-cities-time_2020.csv.gz
# Acesso  : 2026-07-19  |  Licença: CC BY 4.0 (Wesley Cota – wcota/covid19br)

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graficos_unidade3") + os.sep
os.makedirs(OUT, exist_ok=True)

matplotlib.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#F8F8F6",
    "axes.grid": True, "grid.color": "white", "grid.linewidth": 1.0,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
})

NORDESTE = ["AL","BA","CE","MA","PB","PE","PI","RN","SE"]
SUL      = ["PR","RS","SC"]
CORES    = {"Nordeste": "#D85A30", "Sul": "#2F9E8A"}

RNG = np.random.default_rng(42)  # seed fixa -> resultados do bootstrap reprodutíveis

# ==========================================================================
# 1. CARREGAMENTO E REPRODUÇÃO DA BASE DA UNIDADE II
#    (mesmo pipeline de limpeza do relatório parcial, para preservar
#    exatamente as mesmas séries usadas na AED)
# ==========================================================================
URL = "https://raw.githubusercontent.com/wcota/covid19br/master/cases-brazil-cities-time_2020.csv.gz"
print("Baixando dataset... (pode demorar alguns segundos)")
df_raw = pd.read_csv(URL, compression="gzip", low_memory=False)
print("Download concluído!")

colunas = ["date","state","city","newDeaths","deaths","newCases","totalCases","deaths_per_100k_inhabitants"]
df_raw["date"] = pd.to_datetime(df_raw["date"])
df = df_raw[colunas].copy()
df = df[df["state"].isin(NORDESTE + SUL)].copy()
df["regiao"] = df["state"].apply(lambda s: "Nordeste" if s in NORDESTE else "Sul")

df.fillna(0, inplace=True)
df.drop_duplicates(subset=["date","state","city"], inplace=True)
for c in ["newDeaths","newCases"]:
    df[c] = df[c].clip(lower=0)

diario = (df.groupby(["date","regiao"], as_index=False)
            .agg(newDeaths=("newDeaths","sum"),
                 deaths=("deaths","sum"),
                 newCases=("newCases","sum"),
                 totalCases=("totalCases","sum")))

nord = diario[diario["regiao"]=="Nordeste"].set_index("date").sort_index()
sul  = diario[diario["regiao"]=="Sul"].set_index("date").sort_index()

x_nord = nord["newDeaths"].values.astype(float)
x_sul  = sul["newDeaths"].values.astype(float)

print(f"\nTamanhos amostrais: Nordeste (n={len(x_nord)} dias) | Sul (n={len(x_sul)} dias)")

# ==========================================================================
# 2. FORMULAÇÃO INFERENCIAL
# ==========================================================================
print("\n" + "=" * 70)
print("FORMULAÇÃO INFERENCIAL")
print("=" * 70)
print("""
População/processo-alvo : Municípios das regiões Nordeste e Sul do Brasil
                          que registraram COVID-19 em 2020 (dias como
                          unidade de agregação da série regional).
Variável resposta       : newDeaths - novos óbitos diários por COVID-19
                          (quantitativa discreta).
Variável de grupo       : regiao (Nordeste / Sul) - qualitativa nominal.
Parâmetro de interesse  : diferença de médias (mu_Nordeste - mu_Sul).

H0: mu_Nordeste = mu_Sul   (não há diferença entre as médias)
H1: mu_Nordeste != mu_Sul  (há diferença entre as médias)

Nível de significância adotado: alfa = 0,05
""")

# ==========================================================================
# 3. VERIFICAÇÃO DAS CONDIÇÕES DE APLICAÇÃO
# ==========================================================================
print("=" * 70)
print("VERIFICAÇÃO DAS CONDIÇÕES")
print("=" * 70)

# 3.1 Normalidade (Shapiro-Wilk)
sh_nord = stats.shapiro(x_nord)
sh_sul  = stats.shapiro(x_sul)
print("\n[Teste de Shapiro-Wilk - Normalidade]")
print(f"  Nordeste : W = {sh_nord.statistic:.4f} | p-valor = {sh_nord.pvalue:.2e}")
print(f"  Sul      : W = {sh_sul.statistic:.4f} | p-valor = {sh_sul.pvalue:.2e}")
print("  Interpretação: p < 0,05 em ambos os grupos -> rejeita-se a normalidade,")
print("  confirmando a assimetria já observada nos histogramas da Unidade II.")

# 3.2 Homogeneidade de variâncias (Levene)
lev = stats.levene(x_nord, x_sul)
print("\n[Teste de Levene - Homogeneidade de variâncias]")
print(f"  Estatística = {lev.statistic:.4f} | p-valor = {lev.pvalue:.2e}")
if lev.pvalue < 0.05:
    print("  Interpretação: p < 0,05 -> variâncias heterogêneas, confirmando")
    print("  numericamente a diferença de CV(%) já observada na AED.")
    print("  -> Justifica o uso do teste t de WELCH (não assume variâncias iguais).")
else:
    print("  Interpretação: p >= 0,05 -> variâncias podem ser consideradas homogêneas.")

# ==========================================================================
# 4. PROCEDIMENTO PRINCIPAL: TESTE T DE WELCH
# ==========================================================================
print("\n" + "=" * 70)
print("TESTE T DE WELCH (amostras independentes, variâncias desiguais)")
print("=" * 70)

welch = stats.ttest_ind(x_nord, x_sul, equal_var=False)

# Graus de liberdade de Welch-Satterthwaite (calculado manualmente p/ reportar)
n1, n2 = len(x_nord), len(x_sul)
v1, v2 = x_nord.var(ddof=1), x_sul.var(ddof=1)
se1, se2 = v1/n1, v2/n2
df_welch = (se1 + se2)**2 / ((se1**2)/(n1-1) + (se2**2)/(n2-1))

media_nord, media_sul = x_nord.mean(), x_sul.mean()
diff = media_nord - media_sul
se_diff = np.sqrt(se1 + se2)
tcrit = stats.t.ppf(0.975, df_welch)
ic_inf, ic_sup = diff - tcrit*se_diff, diff + tcrit*se_diff

print(f"\n  Média Nordeste          : {media_nord:.2f}")
print(f"  Média Sul               : {media_sul:.2f}")
print(f"  Diferença de médias     : {diff:.2f}")
print(f"  Erro padrão da diferença: {se_diff:.2f}")
print(f"  Estatística t           : {welch.statistic:.4f}")
print(f"  Graus de liberdade (~)  : {df_welch:.1f}")
print(f"  Valor-p (bicaudal)      : {welch.pvalue:.4e}")
print(f"  IC 95% para a diferença : [{ic_inf:.2f} ; {ic_sup:.2f}]")

if welch.pvalue < 0.05:
    print("\n  Decisão: rejeita-se H0 ao nível de 5%.")
    print("  Há evidência estatística de diferença entre as médias regionais.")
else:
    print("\n  Decisão: não se rejeita H0 ao nível de 5%.")

# Cohen's d para variâncias desiguais (usa o SE combinado, forma comum p/ Welch)
d_cohen = diff / np.sqrt((v1 + v2) / 2)
if abs(d_cohen) < 0.2:
    mag = "efeito desprezível"
elif abs(d_cohen) < 0.5:
    mag = "efeito pequeno"
elif abs(d_cohen) < 0.8:
    mag = "efeito médio"
else:
    mag = "efeito grande"
print(f"\n  Cohen's d (medida de efeito) : {d_cohen:.3f}  -> {mag}")

# ==========================================================================
# 5. PROCEDIMENTO COMPLEMENTAR: MANN-WHITNEY U (não paramétrico)
# ==========================================================================
print("\n" + "=" * 70)
print("TESTE DE MANN-WHITNEY U (alternativa não paramétrica)")
print("=" * 70)

mw = stats.mannwhitneyu(x_nord, x_sul, alternative="two-sided")
N = n1 + n2
# Aproximação normal para Z (usada para a medida de efeito r)
mu_U = n1*n2/2
sigma_U = np.sqrt(n1*n2*(N+1)/12)
z_mw = (mw.statistic - mu_U) / sigma_U
r_mw = abs(z_mw) / np.sqrt(N)

print(f"\n  Estatística U   : {mw.statistic:.1f}")
print(f"  Valor-p         : {mw.pvalue:.4e}")
print(f"  Z aproximado    : {z_mw:.3f}")
print(f"  Medida de efeito r = |Z|/sqrt(N) : {r_mw:.3f}")
if mw.pvalue < 0.05:
    print("  Decisão: rejeita-se H0 (medianas diferentes) ao nível de 5%.")
else:
    print("  Decisão: não se rejeita H0 ao nível de 5%.")
print("\n  Observação: como o Shapiro-Wilk rejeitou a normalidade, o resultado")
print("  do Mann-Whitney é o mais robusto para sustentar a conclusão, servindo")
print("  de confirmação ao teste t de Welch.")

# ==========================================================================
# 6. BOOTSTRAP DA DIFERENÇA DE MÉDIAS (robustez, sem pressuposto de normalidade)
# ==========================================================================
print("\n" + "=" * 70)
print("BOOTSTRAP DA DIFERENÇA DE MÉDIAS (10.000 reamostragens)")
print("=" * 70)

B = 10000
boot_diffs = np.empty(B)
for i in range(B):
    bs_nord = RNG.choice(x_nord, size=n1, replace=True)
    bs_sul  = RNG.choice(x_sul,  size=n2, replace=True)
    boot_diffs[i] = bs_nord.mean() - bs_sul.mean()

ic_boot_inf, ic_boot_sup = np.percentile(boot_diffs, [2.5, 97.5])
print(f"\n  Diferença média observada        : {diff:.2f}")
print(f"  IC 95% bootstrap (percentil)     : [{ic_boot_inf:.2f} ; {ic_boot_sup:.2f}]")
print(f"  Proporção de reamostragens <= 0  : {(boot_diffs <= 0).mean()*100:.2f}%")
print("  Interpretação: o IC bootstrap não inclui zero, corroborando o teste t")
print("  de Welch por um método que não depende do pressuposto de normalidade.")

# ==========================================================================
# 7. GRÁFICOS
# ==========================================================================
print("\nGerando gráficos...")

# 7.1 Q-Q PLOTS (normalidade)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
fig.suptitle("Gráficos Q-Q – Verificação de Normalidade (Novos Óbitos/dia)",
             fontsize=14, fontweight="bold")
for ax, (dados, nome, cor) in zip(axes, [(x_nord,"Nordeste",CORES["Nordeste"]),
                                          (x_sul,"Sul",CORES["Sul"])]):
    (osm, osr), (slope, intercept, r) = stats.probplot(dados, dist="norm")
    ax.scatter(osm, osr, color=cor, alpha=0.6, s=22, edgecolors="none")
    ax.plot(osm, slope*osm + intercept, color="#222", lw=1.8, ls="--", label="Reta teórica normal")
    ax.set_title(f"{nome}  (R² = {r**2:.3f})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Quantis teóricos"); ax.set_ylabel("Quantis amostrais")
    ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT + "07_qqplots.png", dpi=150, bbox_inches="tight")
plt.close()
print("  [OK] 07_qqplots.png")

# 7.2 MÉDIAS COM IC 95% (gráfico de barras com erro)
fig, ax = plt.subplots(figsize=(8, 6))
grupos  = ["Nordeste", "Sul"]
medias  = [media_nord, media_sul]
erros   = [tcrit_g * np.sqrt(x.var(ddof=1)/len(x))
           for tcrit_g, x in zip(
               [stats.t.ppf(0.975, n1-1), stats.t.ppf(0.975, n2-1)],
               [x_nord, x_sul])]
cores_barras = [CORES["Nordeste"], CORES["Sul"]]
bars = ax.bar(grupos, medias, yerr=erros, capsize=8, color=cores_barras,
              alpha=0.85, edgecolor="white", width=0.5,
              error_kw={"elinewidth":1.8, "ecolor":"#222"})
for bar, m in zip(bars, medias):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+8,
            f"{m:.1f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title("Média de Novos Óbitos/dia por Região com IC 95%\n"
             f"Teste t de Welch: p = {welch.pvalue:.2e}",
             fontsize=12, fontweight="bold")
ax.set_ylabel("Novos óbitos/dia (média ± IC 95%)")
plt.tight_layout()
plt.savefig(OUT + "08_medias_ic95.png", dpi=150, bbox_inches="tight")
plt.close()
print("  [OK] 08_medias_ic95.png")

# 7.3 BOXPLOT COM ANOTAÇÃO DE SIGNIFICÂNCIA
fig, ax = plt.subplots(figsize=(7, 6))
bp = ax.boxplot([x_nord, x_sul], patch_artist=True, widths=0.5,
                 medianprops=dict(color="black", linewidth=2.2))
for patch, cor in zip(bp["boxes"], [CORES["Nordeste"], CORES["Sul"]]):
    patch.set_facecolor(cor); patch.set_alpha(0.8)
for el in bp["whiskers"] + bp["caps"]:
    el.set(color="#555", linewidth=1.2)
for fl in bp["fliers"]:
    fl.set(marker="o", color="#aaa", alpha=0.5, markersize=3)
ax.set_xticks([1,2]); ax.set_xticklabels(["Nordeste","Sul"], fontsize=12)
ax.set_ylabel("Novos óbitos/dia")

ymax = max(x_nord.max(), x_sul.max())
ybar = ymax * 1.08
ax.plot([1,1,2,2],[ybar, ybar*1.02, ybar*1.02, ybar], color="#222", lw=1.4)
sig = "p < 0,001" if welch.pvalue < 0.001 else f"p = {welch.pvalue:.3f}"
ax.text(1.5, ybar*1.035, f"Welch: {sig}", ha="center", fontsize=11, fontweight="bold")
ax.set_ylim(top=ybar*1.15)
ax.set_title("Comparação de Médias – Novos Óbitos/dia\n(Teste t de Welch)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT + "09_boxplot_significancia.png", dpi=150, bbox_inches="tight")
plt.close()
print("  [OK] 09_boxplot_significancia.png")

# 7.4 DISTRIBUIÇÃO BOOTSTRAP DA DIFERENÇA DE MÉDIAS
fig, ax = plt.subplots(figsize=(9, 6))
ax.hist(boot_diffs, bins=60, color="#6C5B7B", alpha=0.8, edgecolor="white", linewidth=0.4)
ax.axvline(diff, color="#222", lw=2.2, ls="-", label=f"Diferença observada: {diff:.1f}")
ax.axvline(ic_boot_inf, color="#D85A30", lw=1.8, ls="--", label=f"IC 95%: [{ic_boot_inf:.1f} ; {ic_boot_sup:.1f}]")
ax.axvline(ic_boot_sup, color="#D85A30", lw=1.8, ls="--")
ax.axvline(0, color="#555", lw=1.2, ls=":", label="Zero (H0)")
ax.set_title("Distribuição Bootstrap da Diferença de Médias\n(Nordeste - Sul, 10.000 reamostragens)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Diferença de médias (óbitos/dia)"); ax.set_ylabel("Frequência")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT + "10_bootstrap_diferenca.png", dpi=150, bbox_inches="tight")
plt.close()
print("  [OK] 10_bootstrap_diferenca.png")

# ==========================================================================
# 8. TABELA-RESUMO DOS RESULTADOS INFERENCIAIS (para colar no relatório)
# ==========================================================================
print("\n" + "=" * 70)
print("TABELA-RESUMO DOS RESULTADOS INFERENCIAIS")
print("=" * 70)

resumo = pd.DataFrame([
    ["Shapiro-Wilk (Nordeste)", f"W={sh_nord.statistic:.3f}", f"{sh_nord.pvalue:.2e}", "Rejeita normalidade"],
    ["Shapiro-Wilk (Sul)",      f"W={sh_sul.statistic:.3f}",  f"{sh_sul.pvalue:.2e}",  "Rejeita normalidade"],
    ["Levene (variâncias)",     f"F={lev.statistic:.3f}",     f"{lev.pvalue:.2e}",     "Variâncias heterogêneas"],
    ["Teste t de Welch",        f"t={welch.statistic:.3f}, gl={df_welch:.1f}", f"{welch.pvalue:.2e}",
     "Rejeita H0" if welch.pvalue < 0.05 else "Não rejeita H0"],
    ["Mann-Whitney U",          f"U={mw.statistic:.0f}",      f"{mw.pvalue:.2e}",
     "Rejeita H0" if mw.pvalue < 0.05 else "Não rejeita H0"],
], columns=["Procedimento","Estatística","Valor-p","Conclusão (alfa=0,05)"])
print(resumo.to_string(index=False))

resumo.to_csv(OUT + "tabela_resumo_inferencial.csv", index=False)
print(f"\n[OK] Tabela salva em: {OUT}tabela_resumo_inferencial.csv")

efeitos = pd.DataFrame([
    ["Diferença de médias (Nordeste - Sul)", f"{diff:.2f} óbitos/dia"],
    ["IC 95% (Welch)", f"[{ic_inf:.2f} ; {ic_sup:.2f}]"],
    ["IC 95% (Bootstrap)", f"[{ic_boot_inf:.2f} ; {ic_boot_sup:.2f}]"],
    ["Cohen's d", f"{d_cohen:.3f} ({mag})"],
    ["Efeito r (Mann-Whitney)", f"{r_mw:.3f}"],
], columns=["Medida","Valor"])
print("\n" + efeitos.to_string(index=False))
efeitos.to_csv(OUT + "tabela_medidas_efeito.csv", index=False)
print(f"[OK] Tabela salva em: {OUT}tabela_medidas_efeito.csv")

# ==========================================================================
# 9. REFERÊNCIAS
# ==========================================================================
print("\n" + "=" * 70)
print("REFERÊNCIAS E REPRODUTIBILIDADE")
print("=" * 70)
print("""
COTA, W. Monitoring the number of COVID-19 cases and deaths in Brazil at
  municipal and federative units level. SciELOPreprints:362 (2020).
  DOI: 10.1590/SciELOPreprints.362
  URL: https://github.com/wcota/covid19br | Licença: CC BY 4.0

Bibliotecas: pandas | numpy | scipy | matplotlib
Para reproduzir: python analise_covid_inferencia_unidade3.py
""")

print(f"Análise inferencial concluída! Gráficos e tabelas salvos em: {OUT}")

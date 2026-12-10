# Prove dei numeri di serie-storiche.md

File generato da `scripts/check_time_series.py --out docs/serie-storiche`: non va modificato a mano. Dati di sviluppo dal 2006-12-01 al 2024-12-18 (4.585 sedute, 198 titoli), letti con `load_development`; l'holdout non è letto. Previsioni dell'LSTM: quelle già salvate in `artifacts/models_from_open/lstm/<impostazioni>/h5/`; nessuna rete è addestrata.

Ogni sezione dice dove il documento usa i numeri, come sono calcolati e il risultato di questa esecuzione. Rendimenti logaritmici della chiusura aggiustata; "acquistabili" sono i titoli con `tradable` vero quel giorno; test al 5%. I risultati di ogni titolo sono in [per_titolo.csv](per_titolo.csv), tutti i numeri in [risultati.json](risultati.json). Le statistiche scritte a mano (indice di Hill, GPH, differenze frazionarie, Newey-West, κ₂, quota del mercato, autovalori, persistenza dei ranghi) sono in `src/forest/series_checks.py`, verificate su dati simulati in `tests/test_series_checks.py`; gli altri test vengono da statsmodels e arch. Le derivazioni delle formule e le affermazioni sul codice sono nella [sezione 8](../serie-storiche.md#8-prove-delle-formule-e-delle-affermazioni-sul-codice) del documento.

<a id="p1"></a>

## P1. Universo

*Nel documento: sezioni 2 e 4.1.*

**Metodo.** Titoli con almeno un prezzo nell'anno; media giornaliera dei titoli acquistabili; data del primo prezzo. I test titolo per titolo usano i titoli con almeno 1.000 rendimenti (un rendimento a cavallo di un buco nei dati è scartato).

| Anno | Titoli con dati | Acquistabili, media giornaliera |
|---|---|---|
| 2006 | 110 | 0 |
| 2007 | 121 | 0 |
| 2008 | 122 | 5 |
| 2009 | 123 | 65 |
| 2010 | 124 | 69 |
| 2011 | 126 | 70 |
| 2012 | 128 | 63 |
| 2013 | 130 | 58 |
| 2014 | 135 | 79 |
| 2015 | 145 | 86 |
| 2016 | 151 | 77 |
| 2017 | 162 | 85 |
| 2018 | 166 | 104 |
| 2019 | 172 | 97 |
| 2020 | 175 | 103 |
| 2021 | 179 | 114 |
| 2022 | 187 | 123 |
| 2023 | 193 | 110 |
| 2024 | 198 | 122 |

- Titoli: 198; con almeno 1.000 rendimenti: 176, mediana 4.584 rendimenti.
- Primo prezzo dopo il 30 giugno 2007: 83 titoli.

<a id="p2"></a>

## P2. Sopravvivenza

*Nel documento: sezione 4.1 e lacuna 9.*

**Metodo.** Crescita composta annua = (ultimo / primo)^(365,25 / giorni) − 1. FTSE MIB: indice di prezzo (`benchmark.parquet`). CSMIB.MI: chiusura aggiustata dell'ETF, con i dividendi reinvestiti. Pesi uguali: media dei rendimenti semplici dei titoli acquistabili di ogni giorno, composta (ribilanciata ogni giorno, senza costi), dal primo giorno dell'ETF.

- FTSE MIB, prezzo, 2007-2024: -1,1% l'anno.
- ETF CSMIB dal 2010-03-09: 6,3% l'anno.
- Titoli acquistabili a pesi uguali, stesso periodo: 7,1% l'anno.

<a id="p3"></a>

## P3. Prezzi: radice unitaria

*Nel documento: sezione 4.2.*

**Metodo.** Per ogni titolo, sul log-prezzo: ADF con costante e trend e ritardi scelti con l'AIC (`statsmodels` `adfuller`); KPSS attorno al trend con ritardi automatici (`kpss`). Zivot-Andrews con una rottura in costante e trend (`arch.unitroot.ZivotAndrews`) sul log del FTSE MIB e sulla somma dei rendimenti medi dei titoli acquistabili (prima del 2009, quando quasi nessun titolo è acquistabile, di tutti i titoli).

| Test | Quota dei titoli che rifiuta al 5% |
|---|---|
| ADF sul log-prezzo (nulla: radice unitaria) | 8,0% |
| KPSS sul log-prezzo (nulla: stazionario attorno al trend) | 100,0% |

Zivot-Andrews: FTSE MIB statistica -3,88, p 0,58; pesi uguali -4,01, p 0,50. Con 176 titoli e tutti con radice unitaria ci si aspetta il 5% di rifiuti dell'ADF, con un errore standard di 1,6% se i titoli fossero indipendenti.

<a id="p4"></a>

## P4. Rendimenti: stazionarietà in media e in varianza

*Nel documento: sezione 4.3.*

**Metodo.** ADF con costante (ritardi con l'AIC) sui rendimenti; KPSS attorno a una costante sui rendimenti, sui loro quadrati e su log|r| (senza i rendimenti nulli). Volatilità annua = deviazione × √252; media annua = media × 252.

| Test | Quota dei titoli che rifiuta al 5% |
|---|---|
| ADF sui rendimenti | 100,0% |
| KPSS sui rendimenti | 8,5% |
| KPSS sui quadrati | 55,7% |
| KPSS su log\|r\| | 75,0% |

Titolo mediano: volatilità 35,4%, rendimento logaritmico medio 2,6% l'anno. Errore standard della media annua stimata su 5 anni: 35,4% / √5 = 15,8%.

<a id="p5"></a>

## P5. Dipendenza lineare

*Nel documento: sezione 4.4, prima tabella.*

**Metodo.** Autocorrelazione (`statsmodels` `acf`); significativa se fuori da ±2/√n. Ljung-Box a 10 ritardi. Rapporto di varianza robusto all'eteroschedasticità di Lo e MacKinlay (`arch.unitroot.VarianceRatio`, `robust=True`) sul log-prezzo; per gli indici sul livello logaritmico. Grandi e piccoli: terzili del controvalore giornaliero mediano (chiusura × volumi); rendimento medio dei titoli acquistabili di ogni gruppo; correlazione tra quello di ieri di un gruppo e quello di oggi dell'altro.

| Misura | Valore |
|---|---|
| Autocorrelazione al ritardo 1, mediana (10°-90° percentile) | -0,016 (-0,097 / 0,050) |
| Titoli con autocorrelazione al ritardo 1 significativa | 36,4% negativa, 21,0% positiva |
| Ljung-Box a 10 ritardi che rifiuta | 65,9% |
| Rapporto di varianza a 5 giorni che rifiuta; mediana | 27,8%; 0,989 |
| FTSE MIB: VR a 2, 5, 10, 20 giorni | 0,97 (p 0,216), 0,95 (p 0,413), 0,94 (p 0,511), 0,96 (p 0,751) |
| Pesi uguali: VR a 2, 5, 10, 20 giorni | 1,08 (p 0,001), 1,23 (p 0,000), 1,31 (p 0,000), 1,41 (p 0,000) |
| Pesi uguali: autocorrelazione ai ritardi 1 e 2 | 0,082, 0,073 |
| FTSE MIB: autocorrelazione ai ritardi 1 e 2 | -0,031, 0,008 |
| Grandi ieri, piccoli oggi | 0,101 |
| Piccoli ieri, grandi oggi | 0,025 |

<a id="p6"></a>

## P6. Liquidità ed eterogeneità

*Nel documento: sezione 4.4, seconda tabella, e lacuna 5.*

**Metodo.** Terzili dei titoli per controvalore giornaliero mediano; in ogni terzile la mediana di: autocorrelazione al ritardo 1, quota di giorni a rendimento zero, quota di giorni acquistabili, quota della varianza dovuta alla notte Var(notte) / Var(notte + giorno), gradi di libertà della t del GJR-GARCH. Apertura ferma: apertura uguale alla chiusura del giorno prima. Omogeneità: se tutti i titoli avessero la stessa autocorrelazione, con Var(ρ̂ᵢ) ≈ 1/nᵢ la statistica Q = Σ nᵢ (ρ̂ᵢ − ρ̄)² sarebbe un χ² con N − 1 gradi di libertà.

| Terzile | Autocorr. ritardo 1 | Giorni a rendimento zero | Giorni acquistabili | Varianza dovuta alla notte | Gradi di libertà t |
|---|---|---|---|---|---|
| basso | -0,045 | 12,5% | 2,5% | 50% | 3,2 |
| medio | 0,006 | 4,1% | 52,0% | 28% | 4,1 |
| alto | 0,005 | 1,9% | 89,0% | 24% | 5,2 |

- Aperture ferme: 17,5% dei giorni non acquistabili, 10,4% di quelli acquistabili.
- Rendimenti validi 2007-2024 in giorni non acquistabili: 46,8%.
- Omogeneità: Q = 2.721,6 con 175 gradi di libertà, p < 10⁻¹⁵.

<a id="p7"></a>

## P7. Volatilità

*Nel documento: sezione 4.5.*

**Metodo.** Autocorrelazione dei valori assoluti. ARCH-LM a 5 ritardi (`het_arch`). GJR-GARCH(1,1) con media costante e innovazioni t di Student su 100 × r (`arch_model(..., p=1, o=1, q=1, dist="t")`). Persistenza α + β + γ/2: con innovazioni simmetriche lo shock negativo capita metà delle volte. Emivita = ln 0,5 / ln(persistenza), per i titoli con persistenza minore di 1. ARCH-LM sui residui standardizzati del GARCH. d di GPH: regressione del log-periodogramma sulle prime √n frequenze. Effetto leva sul FTSE MIB: correlazione tra il rendimento di oggi e la somma dei valori assoluti dei 5 giorni dopo.

| Misura | Mediana | 10° percentile | 90° percentile |
|---|---|---|---|
| Autocorrelazione di \|r\| al ritardo 1 | 0,225 | 0,167 | 0,349 |
| Autocorrelazione di \|r\| al ritardo 5 | 0,135 | 0,088 | 0,193 |
| Autocorrelazione di \|r\| al ritardo 20 | 0,070 | 0,034 | 0,125 |
| Autocorrelazione di \|r\| al ritardo 60 | 0,046 | 0,001 | 0,086 |
| Autocorrelazione di \|r\| al ritardo 120 | 0,028 | -0,011 | 0,062 |
| Autocorrelazione di \|r\| al ritardo 250 | 0,002 | -0,020 | 0,030 |
| GJR-GARCH: α | 0,10 | 0,02 | 0,24 |
| GJR-GARCH: γ | 0,10 | 0,04 | 0,22 |
| GJR-GARCH: β | 0,82 | 0,60 | 0,92 |
| Persistenza α + β + γ/2 | 0,981 | 0,916 | 1,000 |
| Gradi di libertà della t | 4,2 | 3,0 | 5,7 |
| d di GPH su \|r\| | 0,31 | 0,17 | 0,45 |
| d di GPH su r | -0,01 | -0,14 | 0,10 |

- ARCH-LM che rifiuta: 97,7% dei titoli; sui residui del GARCH 9,7%.
- Ljung-Box sui quadrati a 10 ritardi che rifiuta: 97,7%.
- Emivita, quartili: 14,6, 26,5, 59,1 sedute; persistenza ≥ 0,99 per il 35,2% dei titoli, uguale a 1 (emivita infinita) per il 15,3%.
- FTSE MIB: α = 0,000, γ = 0,155, β = 0,901, gradi di libertà 7,1; correlazione con i valori assoluti dei 5 giorni dopo -0,179.

<a id="p8"></a>

## P8. Code

*Nel documento: sezione 4.6 e lacuna 6.*

**Metodo.** Curtosi in eccesso dei rendimenti giornalieri e delle somme di 5, 10, 20 giorni non sovrapposte. Indice di Hill sul 5% più grande dei valori positivi di −r (coda sinistra) e di r (coda destra), almeno 10 osservazioni. Jarque-Bera. Le stesse misure sui residui standardizzati del GJR-GARCH. Obiettivo a 5 giorni dall'apertura: tutti i campioni con un prezzo, standardizzati con una sola media e una sola deviazione come nel training; quota con |z| > 1 e quota della somma dei z² portata dall'1% e dal 10% dei z² più grandi.

| Misura | Mediana | 10° percentile | 90° percentile |
|---|---|---|---|
| Curtosi in eccesso, 1 giorno | 8,1 | 3,8 | 24,0 |
| Curtosi in eccesso, 5 giorni | 5,1 | 2,6 | 20,9 |
| Curtosi in eccesso, 10 giorni | 5,2 | 2,0 | 15,9 |
| Curtosi in eccesso, 20 giorni | 3,0 | 0,6 | 13,8 |
| Indice di Hill, coda sinistra | 3,18 | 2,53 | 3,81 |
| Indice di Hill, coda destra | 3,10 | 2,33 | 3,69 |
| Curtosi in eccesso dei residui GARCH | 5,9 | 2,2 | 24,9 |
| Indice di Hill dei residui GARCH, coda sinistra | 3,59 | 3,02 | 4,18 |

- Indice sinistro sotto 4: 94,9% dei titoli; sotto 3: 37,5%.
- Jarque-Bera che rifiuta: 100,0%. Curtosi massima: 637.
- Obiettivo a 5 giorni: curtosi in eccesso 44,4; |z| > 1 nel 19,2% dei campioni; l'1% dei z² più grandi fa il 32% della somma, il 10% il 70%.

<a id="p9"></a>

## P9. Varianza: rotture o memoria lunga?

*Nel documento: sezione 4.7 e lacuna 10.*

**Metodo.** Test κ₂ di Sansó, Aragó e Carrion sui rendimenti logaritmici giornalieri meno la loro media, con segmentazione binaria (segmenti di almeno 60 sedute, valore critico al 5% 1,405; poi con il valore asintotico 1,358, il 95° percentile del massimo in valore assoluto di un ponte browniano), e volatilità di ogni segmento. Volatilità annua mediana tra i titoli, anno per anno. Cambi attesi dal BOCPD: con un tasso di cambio costante di 1/250 a seduta, sedute / 250.

- FTSE MIB, soglia 1,405: dal 2006-12-04 al 2016-07-12, volatilità 28,1%; dal 2016-07-13 al 2024-12-18, volatilità 20,4%.
- FTSE MIB, soglia 1,358: dal 2006-12-04 al 2007-07-19, volatilità 12,1%; dal 2007-07-20 al 2008-01-14, volatilità 17,7%; dal 2008-01-15 al 2008-09-03, volatilità 22,6%; dal 2008-09-04 al 2008-12-08, volatilità 62,8%; dal 2008-12-09 al 2009-05-13, volatilità 39,6%; dal 2009-05-14 al 2016-07-12, volatilità 27,1%; dal 2016-07-13 al 2024-12-18, volatilità 20,4%.
- Pesi uguali, soglia 1,405: dal 2006-12-04 al 2024-12-18, volatilità 20,3%.
- Pesi uguali, soglia 1,358: dal 2006-12-04 al 2016-07-12, volatilità 22,3%; dal 2016-07-13 al 2024-12-18, volatilità 17,8%.
- BOCPD: 4.585 sedute / 250 = 18,3 cambi attesi.

| Anno | Volatilità mediana dei titoli |
|---|---|
| 2006 | 0,19 |
| 2007 | 0,29 |
| 2008 | 0,48 |
| 2009 | 0,43 |
| 2010 | 0,33 |
| 2011 | 0,40 |
| 2012 | 0,38 |
| 2013 | 0,31 |
| 2014 | 0,33 |
| 2015 | 0,31 |
| 2016 | 0,36 |
| 2017 | 0,27 |
| 2018 | 0,31 |
| 2019 | 0,27 |
| 2020 | 0,45 |
| 2021 | 0,30 |
| 2022 | 0,38 |
| 2023 | 0,27 |
| 2024 | 0,28 |

<a id="p10"></a>

## P10. Memoria e differenze frazionarie

*Nel documento: sezione 4.8 e lacuna 8.*

**Metodo.** Per ogni titolo, per d = 0; 0,05; ...; 1: pesi di (1 − L)^d tagliati sotto 10⁻⁴ (al massimo 3.000), serie differenziata a finestra fissa, ADF con costante e un ritardo; il d più piccolo con p < 0,05 (serie di almeno 500 valori), e la correlazione della serie così ottenuta con il log-prezzo.

| d minimo | Titoli |
|---|---|
| 0,00 | 8 |
| 0,05 | 21 |
| 0,10 | 29 |
| 0,15 | 40 |
| 0,20 | 39 |
| 0,25 | 25 |
| 0,30 | 10 |
| 0,35 | 4 |

Mediana di d 0,15; correlazione con il log-prezzo: mediana 0,974, 10°-90° percentile 0,939 / 0,996.

<a id="p11"></a>

## P11. Notte e giorno

*Nel documento: sezione 4.9 e lacuna 4.*

**Metodo.** Notte = log(apertura aggiustata / chiusura aggiustata del giorno prima), con apertura aggiustata = apertura × chiusura aggiustata / chiusura; giorno = log(chiusura / apertura). Medie su tutte le coppie titolo-giorno acquistabili. ETF e FTSE MIB: media × 252, sui giorni con entrambe le parti. Obiettivo a 5 giorni: dall'apertura log(chiusura agg. tra 5 sedute / apertura agg. di domani), come `future_price` con `from_open`; dalla chiusura log(chiusura agg. tra 5 / di oggi); prima notte = notte di domani; notte dopo l'obiettivo = notte tra 6 sedute (quella che il backtest incassa vendendo all'apertura).

| Anno | Notte | Giorno |
|---|---|---|
| 2009 | 0,263% | -0,149% |
| 2010 | 0,097% | -0,110% |
| 2011 | 0,060% | -0,222% |
| 2012 | 0,144% | -0,115% |
| 2013 | 0,105% | 0,018% |
| 2014 | 0,094% | -0,122% |
| 2015 | 0,094% | -0,029% |
| 2016 | 0,097% | -0,141% |
| 2017 | 0,102% | -0,030% |
| 2018 | 0,116% | -0,206% |
| 2019 | 0,142% | -0,046% |
| 2020 | 0,202% | -0,239% |
| 2021 | 0,150% | -0,045% |
| 2022 | 0,083% | -0,174% |
| 2023 | 0,145% | -0,102% |
| 2024 | 0,114% | -0,112% |

- 2009-2024: notte 0,125%, giorno -0,117% a seduta; notti positive in 16 anni su 16, giorni negativi in 15.
- ETF CSMIB: notte 17,0%, giorno -11,4% l'anno. FTSE MIB: notte 12,2%, giorno -13,0%.
- Obiettivo a 5 giorni, acquistabili: dall'apertura -0,081%, dalla chiusura 0,044%, prima notte 0,125%, notte dopo l'obiettivo 0,125%.
- Correlazione tra il giorno di oggi e la notte di domani, titolo mediano: -0,069.

<a id="p12"></a>

## P12. Segnali dalla chiusura e dall'apertura

*Nel documento: sezione 4.9, ultima tabella, e lacuna 4.*

**Metodo.** IC giornaliero (correlazione di rango tra i titoli acquistabili, almeno 5) dal 2009, con l'obiettivo a 5 giorni dalla chiusura e dall'apertura; t di Newey-West con 10 ritardi. Segnali come in P19.

| Segnale | IC dalla chiusura | IC dall'apertura | t dall'apertura | Anni positivi dall'apertura |
|---|---|---|---|---|
| Inversione del giorno | 0,027 | 0,010 | 3,9 | 14/16 |
| Inversione della parte di giorno | 0,025 | 0,002 | 1,0 | 8/16 |
| Inversione della notte di oggi | 0,003 | 0,016 | 7,1 | 15/16 |

<a id="p13"></a>

## P13. Struttura trasversale anno per anno

*Nel documento: sezione 4.10, tabella, e lacuna 2.*

**Metodo.** Per ogni anno, i titoli acquistabili con un rendimento in almeno il 97% dei giorni (i mancanti a zero). Matrice di correlazione: correlazione media fuori dalla diagonale ρ̄; quota del primo autovalore λ₁/N; autovalori oltre il bordo di Marchenko-Pastur (1 + √(N/T))²; scommesse indipendenti N / (1 + (N − 1) ρ̄); dimensioni effettive N² / Σλ². Poi la stessa matrice dopo aver tolto a ogni rendimento la media del giorno: lì ρ̄ è circa −1/(N − 1) per costruzione e la formula delle scommesse non vale, quindi si confrontano le dimensioni effettive con quelle di N serie indipendenti, circa N / (1 + N/T).

| Anno | N | T | ρ̄ | λ₁/N | Oltre MP | Scommesse | Dimensioni | ρ̄ senza media | λ₁/N senza media | Oltre MP senza media | Dimensioni senza media | Dimensioni del rumore |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2009 | 57 | 254 | 0,31 | 35% | 2 | 3,1 | 7,5 | -0,013 | 11% | 3 | 30,6 | 46,6 |
| 2010 | 62 | 256 | 0,41 | 44% | 1 | 2,4 | 4,9 | -0,015 | 12% | 3 | 29,7 | 49,9 |
| 2011 | 62 | 256 | 0,45 | 47% | 2 | 2,2 | 4,4 | -0,013 | 12% | 4 | 26,8 | 49,9 |
| 2012 | 56 | 253 | 0,35 | 39% | 2 | 2,7 | 6,1 | -0,012 | 15% | 3 | 23,1 | 45,9 |
| 2013 | 53 | 252 | 0,25 | 29% | 2 | 3,8 | 10,1 | -0,015 | 13% | 3 | 27,6 | 43,8 |
| 2014 | 66 | 252 | 0,30 | 33% | 2 | 3,2 | 8,2 | -0,012 | 10% | 3 | 34,6 | 52,3 |
| 2015 | 77 | 255 | 0,36 | 38% | 1 | 2,7 | 6,4 | -0,010 | 9% | 4 | 39,4 | 59,1 |
| 2016 | 69 | 256 | 0,38 | 40% | 2 | 2,6 | 5,8 | -0,008 | 16% | 3 | 23,7 | 54,4 |
| 2017 | 73 | 254 | 0,19 | 22% | 3 | 5,0 | 16,6 | -0,010 | 8% | 4 | 40,9 | 56,7 |
| 2018 | 94 | 252 | 0,26 | 29% | 3 | 3,7 | 10,9 | -0,007 | 7% | 4 | 47,3 | 68,5 |
| 2019 | 91 | 252 | 0,20 | 23% | 3 | 4,8 | 15,4 | -0,007 | 10% | 4 | 39,1 | 66,9 |
| 2020 | 95 | 255 | 0,44 | 46% | 3 | 2,3 | 4,6 | -0,010 | 10% | 7 | 36,2 | 69,2 |
| 2021 | 101 | 256 | 0,24 | 27% | 3 | 4,0 | 12,2 | -0,007 | 8% | 4 | 45,3 | 72,4 |
| 2022 | 109 | 256 | 0,37 | 40% | 3 | 2,7 | 6,0 | -0,006 | 10% | 5 | 37,7 | 76,4 |
| 2023 | 100 | 254 | 0,25 | 28% | 3 | 3,8 | 11,5 | -0,007 | 8% | 5 | 42,5 | 71,8 |
| 2024 | 110 | 248 | 0,20 | 22% | 3 | 4,9 | 17,1 | -0,004 | 7% | 5 | 49,9 | 76,2 |

<a id="p14"></a>

## P14. Dipendenza tra titoli e correlazioni che cambiano

*Nel documento: sezione 4.10, elenco.*

**Metodo.** CD di Pesaran = √(2 / (N(N − 1))) Σᵢ<ⱼ √Tᵢⱼ ρᵢⱼ sulle coppie con almeno 500 giorni in comune dal 2007 (correlazioni con media e deviazione di tutto il campione di ogni titolo); sotto l'indipendenza è una normale standard. R²: per i titoli con più di 500 giorni, quadrato della correlazione con la media di tutti i titoli, giornaliera e sulle somme settimanali. Correlazione mobile: finestre di 63 sedute ogni 21, titoli acquistabili senza buchi nella finestra, almeno 20. Correlazioni condizionate: giorni dal 2009 divisi per lo z della media dei titoli acquistabili (< −1, tra −1 e 1, > 1); correlazioni tra i titoli presenti in più del 95% di quei giorni.

- CD = 1.196; correlazione media 0,174 su 17.531 coppie.
- R² mediano: 0,18 giornaliero, 0,24 settimanale.
- Correlazione mobile: minimo 0,102 (2024-03-21), massimo 0,571 (2020-04-09), mediana 0,280; grafico [correlazione.png](correlazione.png).
- Condizionate: giorni di ribasso 0,298, normali 0,146, di rialzo 0,136.

<a id="p15"></a>

## P15. Il fattore di mercato nell'obiettivo

*Nel documento: sezione 4.10 e lacuna 2.*

**Metodo.** Sulle coppie titolo-giorno acquistabili con un valore, la somma dei quadrati attorno alla media generale si divide esattamente in una parte tra i giorni, Σₜ nₜ (ȳₜ − ȳ)², e una dentro il giorno, Σ (yᵢₜ − ȳₜ)²; la quota è la prima sul totale. La prima è uguale per tutti i titoli di un giorno e non cambia la classifica.

Rendimenti giornalieri 28%, obiettivo a 5 giorni dall'apertura 31%, a 10 giorni 34%.

| Anno | Quota del mercato, 5 giorni |
|---|---|
| 2009 | 35% |
| 2010 | 39% |
| 2011 | 40% |
| 2012 | 31% |
| 2013 | 24% |
| 2014 | 36% |
| 2015 | 35% |
| 2016 | 39% |
| 2017 | 19% |
| 2018 | 26% |
| 2019 | 18% |
| 2020 | 47% |
| 2021 | 21% |
| 2022 | 31% |
| 2023 | 21% |
| 2024 | 10% |

<a id="p16"></a>

## P16. Dispersione dell'obiettivo

*Nel documento: sezione 4.10, elenco.*

**Metodo.** Deviazione standard dell'obiettivo a 5 giorni dall'apertura tra i titoli acquistabili di ogni giorno, media dell'anno.

| Anno | Dispersione |
|---|---|
| 2009 | 5,2% |
| 2010 | 3,4% |
| 2011 | 4,6% |
| 2012 | 5,0% |
| 2013 | 4,1% |
| 2014 | 3,9% |
| 2015 | 3,7% |
| 2016 | 4,7% |
| 2017 | 3,6% |
| 2018 | 4,2% |
| 2019 | 3,8% |
| 2020 | 4,9% |
| 2021 | 3,8% |
| 2022 | 4,5% |
| 2023 | 3,6% |
| 2024 | 4,5% |

<a id="p17"></a>

## P17. Scala tra titoli

*Nel documento: sezione 4.11 e lacuna 6.*

**Metodo.** Volatilità giornaliera × √252 di ogni titolo su tutta la sua storia (tutti i titoli); 10% dei titoli più volatili; quota dei campioni dell'obiettivo a 5 giorni (tutti i titoli con un prezzo) e della somma dei quadrati attorno alla media generale.

10° percentile 26%, 90° 52%; il 10% più volatile ha il 10,5% dei campioni e il 26,7% della somma dei quadrati.

<a id="p18"></a>

## P18. Ergodicità e perdita da volatilità

*Nel documento: sezione 4.12 e lacuna 7.*

**Metodo.** Per ogni titolo: media semplice annua = media di (eʳ − 1) × 252; crescita logaritmica = media di r × 252. Quintili: ogni giorno i titoli acquistabili ordinati per deviazione degli ultimi 20 rendimenti; per quintile la volatilità media, la media del rendimento semplice a 5 giorni dall'apertura (e^y − 1), la media del logaritmico y e la mediana.

- Titolo mediano: media semplice 8,3%, crescita 2,6% l'anno.
- Media semplice positiva e crescita negativa: 18% dei titoli; crescita negativa: 40%.

| Quintile | Volatilità annua | Media semplice | Media logaritmica | Mediana |
|---|---|---|---|---|
| 1 | 19% | 0,16% | 0,09% | 0,15% |
| 2 | 25% | 0,12% | 0,02% | 0,07% |
| 3 | 30% | 0,08% | -0,04% | 0,00% |
| 4 | 36% | 0,03% | -0,12% | -0,11% |
| 5 | 53% | -0,10% | -0,34% | -0,35% |

Distanza tra il primo e l'ultimo quintile: 0,25 punti in media semplice, 0,43 in media logaritmica; la differenza è il 41% della distanza logaritmica.

<a id="p19"></a>

## P19. Segnali semplici e relazioni che cambiano

*Nel documento: sezione 4.13 e lacune 3 e 8.*

**Metodo.** Segnali calcolati con i soli prezzi fino a oggi. IC giornaliero come in P12, dal 2009: prima quasi nessun titolo è acquistabile (servono due anni di storia; nel 2008 in media 5,2 titoli al giorno). t di Newey-West con 10 ritardi; autocorrelazione dell'IC giornaliero al ritardo 1; correlazione tra gli IC di anni consecutivi (15 coppie: è significativa al 5% sopra r = t/√(t² + 13) con t = 2,16, cioè 0,51).

- `lowvol20`: Bassa volatilità: meno la deviazione degli ultimi 20 rendimenti
- `mom_12_1`: Momentum 12-1 mesi: log(chiusura di 21 sedute fa / di 252 sedute fa)
- `rev_night`: Inversione della notte di oggi: meno log(apertura / chiusura di ieri)
- `rev5`: Inversione a 5 giorni: meno il rendimento delle ultime 5 sedute
- `rev1`: Inversione del giorno: meno il rendimento di oggi
- `rev20`: Inversione a 20 giorni: meno il rendimento delle ultime 20 sedute
- `rev_day`: Inversione della parte di giorno: meno log(chiusura / apertura) di oggi

| Segnale | IC medio | Giorni | t ingenuo | t di Newey-West | Anni positivi | Autocorr. IC | Corr. tra anni |
|---|---|---|---|---|---|---|---|
| lowvol20 | 0,0469 | 4.056 | 14,2 | 7,2 | 16/16 | 0,77 | -0,16 |
| mom_12_1 | 0,0463 | 4.056 | 14,2 | 6,7 | 16/16 | 0,81 | -0,36 |
| rev_night | 0,0160 | 4.056 | 7,5 | 7,1 | 15/16 | 0,02 | -0,17 |
| rev5 | 0,0141 | 4.056 | 5,4 | 3,1 | 12/16 | 0,62 | -0,08 |
| rev1 | 0,0103 | 4.055 | 4,2 | 3,9 | 14/16 | 0,07 | 0,34 |
| rev20 | 0,0018 | 4.056 | 0,6 | 0,3 | 10/16 | 0,73 | 0,14 |
| rev_day | 0,0024 | 4.055 | 1,0 | 1,0 | 8/16 | 0,07 | 0,42 |

| Anno | lowvol20 | mom_12_1 | rev_night | rev5 | rev1 | rev20 | rev_day |
|---|---|---|---|---|---|---|---|
| 2009 | 0,022 | 0,010 | 0,012 | 0,025 | 0,002 | 0,010 | -0,005 |
| 2010 | 0,028 | 0,076 | -0,005 | 0,004 | 0,000 | -0,017 | -0,002 |
| 2011 | 0,081 | 0,029 | 0,027 | 0,022 | 0,009 | -0,019 | -0,005 |
| 2012 | 0,018 | 0,039 | 0,011 | 0,006 | 0,010 | 0,001 | 0,005 |
| 2013 | 0,019 | 0,068 | 0,006 | 0,012 | 0,012 | -0,011 | 0,012 |
| 2014 | 0,068 | 0,021 | 0,019 | 0,039 | 0,027 | 0,019 | 0,017 |
| 2015 | 0,060 | 0,071 | 0,026 | 0,035 | 0,030 | 0,003 | 0,016 |
| 2016 | 0,037 | 0,018 | 0,012 | -0,010 | 0,005 | 0,025 | -0,002 |
| 2017 | 0,038 | 0,056 | 0,022 | 0,020 | 0,024 | 0,005 | 0,009 |
| 2018 | 0,057 | 0,030 | 0,010 | 0,022 | 0,014 | 0,005 | 0,012 |
| 2019 | 0,050 | 0,056 | 0,021 | 0,018 | 0,006 | 0,042 | -0,005 |
| 2020 | 0,054 | 0,075 | 0,026 | -0,004 | 0,007 | -0,006 | -0,000 |
| 2021 | 0,041 | 0,021 | 0,025 | 0,038 | 0,012 | 0,028 | 0,004 |
| 2022 | 0,060 | 0,013 | 0,007 | 0,017 | 0,013 | 0,023 | 0,008 |
| 2023 | 0,048 | 0,062 | 0,015 | -0,011 | -0,004 | -0,049 | -0,011 |
| 2024 | 0,071 | 0,099 | 0,024 | -0,007 | -0,002 | -0,033 | -0,013 |

Grafico: [ic_annuale.png](ic_annuale.png).

<a id="p20"></a>

## P20. Cosa ha imparato l'LSTM

*Nel documento: sezioni 1, 4.14 e lacune 1 e 3.*

**Metodo.** Previsione salvata (un prezzo) → rendimento previsto previsione / chiusura agg. − 1; realizzato `future_price(panel, 5, "from_open")` / chiusura agg. − 1; titoli acquistabili con previsione; IC giornaliero come in P12. Expanding: i fold che partono dal primo giorno di training; rolling: gli altri più il primo anno, che è in comune. Correlazione di rango con un segnale: correlazione di rango tra previsione e segnale, media dei giorni. IC senza i segnali: ogni giorno (almeno 20 titoli) regressione dei ranghi della previsione sui ranghi dei 5 segnali con una costante, e IC dei residui. Persistenza: correlazione di rango tra il segnale di oggi e quello di 5 sedute prima. Primi 10 cambiati: ogni 5 sedute i 10 titoli con il segnale più alto, quota che non c'era al ribilanciamento prima. Errore standard dell'IC = IC / t di Newey-West; su 3 anni = quello × √(giorni / (3 × 252)). Training: dai file json dei fold, epoca migliore e guadagno della perdita di validazione migliore sulla prima epoca.

| LSTM, 5 giorni dall'apertura | Expanding | Rolling |
|---|---|---|
| IC medio | 0,0615 | 0,0566 |
| Giorni | 3.290 | 3.290 |
| t ingenuo | 18,2 | 17,7 |
| t di Newey-West (10 ritardi) | 9,0 | 8,9 |
| Autocorrelazione dell'IC, ritardo 1 | 0,76 | 0,75 |
| Anni positivi | 13/13 | 13/13 |
| Correlazione di rango con `lowvol20` | 0,34 | 0,31 |
| Correlazione di rango con `mom_12_1` | 0,37 | 0,32 |
| Correlazione di rango con `rev_night` | 0,07 | 0,08 |
| Correlazione di rango con `rev5` | 0,19 | 0,27 |
| Correlazione di rango con `rev1` | 0,12 | 0,20 |
| Correlazione di rango con `rev20` | -0,03 | 0,03 |
| Correlazione di rango con `rev_day` | 0,09 | 0,16 |
| IC senza i 5 segnali (rev1, rev5, rev20, lowvol20, mom_12_1) | 0,0302 (t 6,6) | 0,0278 (t 6,6) |
| IC 2012 | 0,037 | 0,037 |
| IC 2013 | 0,053 | 0,056 |
| IC 2014 | 0,039 | 0,055 |
| IC 2015 | 0,074 | 0,092 |
| IC 2016 | 0,042 | 0,041 |
| IC 2017 | 0,063 | 0,061 |
| IC 2018 | 0,076 | 0,068 |
| IC 2019 | 0,056 | 0,046 |
| IC 2020 | 0,088 | 0,067 |
| IC 2021 | 0,074 | 0,063 |
| IC 2022 | 0,028 | 0,015 |
| IC 2023 | 0,075 | 0,065 |
| IC 2024 | 0,097 | 0,073 |

- Stessi giorni dell'expanding: bassa volatilità 0,0476, momentum 12-1 0,0482.
- Persistenza a 5 sedute: LSTM 0,63, momentum 12-1 0,97, bassa volatilità 0,87, inversione a 5 giorni -0,02.
- Primi 10 cambiati a ogni ribilanciamento di 5 sedute: LSTM 53%, momentum a 12 mesi dei backtest 13%, momentum 12-1 13%, bassa volatilità 32%; con 252/5 ribilanciamenti l'anno sono 27 e 6 portafogli interi cambiati l'anno.
- Errore standard dell'IC expanding: 0,0068 su 3.290 giorni; su 3 anni 0,0143; deviazione dell'IC annuale 0,0211.
- Training: 25 fold; epoca migliore 1 o 2 in 17; guadagno mediano sulla prima epoca 0,29%.

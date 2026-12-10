# Incremento 37: le basi delle serie storiche e i nostri dati

Dopo l'incremento 36 i modelli ordinano i titoli meglio del caso, ma nessuna strategia paga i
costi e batte i riferimenti semplici. Questo documento torna alle basi: quali proprietà rendono
una serie storica trattabile con la statistica (e con una rete), quali di queste proprietà hanno
davvero i nostri dati, e come la pipeline di forest le tratta. Finisce con le lacune trovate,
ordinate per importanza, ciascuna con una proposta di incremento. Non cambia codice: le proposte
le decide l'utente.

Le scelte di metodo (documento nel repository, livello tecnico, test leggeri sui soli dati di
sviluppo, parte trasversale inclusa, solo diagnosi) sono dell'intervista del 10 dicembre 2026.

## Indice

1. [In breve](#1-in-breve)
2. [Dati e metodo delle verifiche](#2-dati-e-metodo-delle-verifiche)
3. [Teoria](#3-teoria)
4. [I nostri dati alla prova](#4-i-nostri-dati-alla-prova)
5. [Confronto con la pipeline](#5-confronto-con-la-pipeline)
6. [Lacune e proposte](#6-lacune-e-proposte)
7. [Fonti](#7-fonti)
8. [Prove delle formule e delle affermazioni sul codice](#8-prove-delle-formule-e-delle-affermazioni-sul-codice)

## 1. In breve

**Cosa va bene.** I prezzi logaritmici hanno una radice unitaria e i rendimenti logaritmici sono
stazionari in media: la scelta di lavorare sui rendimenti, aggiustati per dividendi e
frazionamenti, è quella giusta. La separazione tra training, validazione e test rispetta la
sovrapposizione degli obiettivi, non ci sono sbirciate nel futuro, l'IC è una misura per ranghi
che resiste alle code pesanti, e DeepAR con la t di Student ha la distribuzione giusta
(gradi di libertà stimati intorno a 4).

**Cosa dicono i dati.**

- I rendimenti non sono rumore indipendente: la media è quasi imprevedibile, la volatilità
  invece è molto prevedibile (si raggruppa, ricorda per mesi, sale dopo i ribassi), e le code
  sono così pesanti che il quarto momento probabilmente non esiste (indice di coda intorno a 3)
  ([P5](#p5), [P7](#p7), [P8](#p8)).
- La varianza cambia continuamente, ma per lo più come un processo stazionario a memoria lunga e
  non per rotture nette: nel FTSE MIB il test robusto trova una rottura nel luglio 2016 e, con la
  soglia asintotica, altre cinque nella crisi del 2007-2009 ([P9](#p9)).
- Le relazioni che servono a prevedere cambiano: gli IC delle inversioni di breve cambiano segno
  da un anno all'altro, e per nessun segnale l'IC di un anno prevede quello dell'anno dopo ([P19](#p19)).
- Tutto il rendimento medio dei titoli arriva di notte (+0,125% a seduta) e di giorno si perde
  (-0,117%): la notte è positiva in tutti i 16 anni dal 2009, il giorno negativo in 15; lo stesso
  sull'ETF del FTSE MIB ([P11](#p11)).
- I titoli si muovono insieme: tra il 22% e il 47% della varianza giornaliera è un solo fattore, e
  la correlazione media raddoppia nelle crisi. Tolta la media del giorno la correlazione media va a
  zero e le dimensioni effettive della matrice di correlazione passano da 4-17 a 23-50 ([P13](#p13), [P14](#p14)).
- L'IC dell'LSTM (0,062) è statisticamente solido anche con l'errore corretto per la
  sovrapposizione (t di Newey-West 9), ma metà viene da momentum, bassa volatilità e inversione
  di breve, segnali che non richiedono una rete; la previsione cambia in fretta (correlazione
  0,63 dopo 5 sedute contro 0,97 del momentum), e a ogni ribilanciamento di 5 sedute cambia metà
  dei primi 10 titoli, contro il 13% del momentum ([P20](#p20)).

**Le lacune più importanti** (sezione 6): misuriamo senza errore standard e scegliamo con un
criterio che non distingue il segnale dal caso; la perdita insegue il movimento comune del
mercato mentre la misura e la strategia guardano solo la classifica; il segnale è veloce e i
costi sono alti; obiettivo, ingressi ed esecuzione non sono allineati su notte e giorno; il 47%
dei campioni di training viene da titoli non acquistabili, con un'altra microstruttura.

## 2. Dati e metodo delle verifiche

- **Dati.** `data/processed/dev.parquet` del Mac dell'utente, letto il 10 dicembre 2026: 198
  titoli, dal 1° dicembre 2006 al 18 dicembre 2024 (ultimo giorno di sviluppo). L'holdout non è
  stato letto. Per i test titolo per titolo servono almeno 1.000 rendimenti: restano 176 titoli,
  con una mediana di 4.584 sedute ([P1](#p1)).
- **Previsioni.** Quelle già salvate dell'LSTM con l'obiettivo dall'apertura, orizzonte 5,
  finestre expanding e rolling, 2012-2024 (`artifacts/models_from_open/lstm/`). Nessuna rete è
  stata addestrata.
- **Rendimenti.** Logaritmici della chiusura aggiustata; notte = log(apertura aggiustata /
  chiusura aggiustata del giorno prima); giorno = log(chiusura / apertura); obiettivo come in
  `forest.backtest.panel.future_price` con `from_open`.
- **Soglia.** Test al 5%. "Acquistabili" sono i titoli con `tradable` vero quel giorno.
- **Strumenti.** statsmodels 0.15 e arch 9.0 (gruppo di dipendenze `analysis`).
- **Prove.** Ogni sezione del capitolo 4 finisce con le prove delle sue affermazioni: riquadri
  "Prova P1" ... "Prova P20" che si aprono con un clic e riportano il metodo e i risultati. I
  rimandi tra parentesi, come ([P7](#p7)), portano al riquadro. Non si scrivono a mano: le
  riscrive `uv run python scripts/check_time_series.py` (meno di un minuto, nessuna rete), che
  ricalcola tutto dai dati di sviluppo e dalle previsioni salvate e rifà anche i grafici,
  [per_titolo.csv](serie-storiche/per_titolo.csv) con i test di ogni titolo e
  [risultati.json](serie-storiche/risultati.json) con tutti i numeri. Le statistiche scritte a
  mano sono in `src/forest/series_checks.py`, verificate su dati simulati in
  `tests/test_series_checks.py`; gli altri test vengono da statsmodels e arch. Le formule e le
  affermazioni sul codice sono provate nella
  [sezione 8](#8-prove-delle-formule-e-delle-affermazioni-sul-codice).

## 3. Teoria

### 3.1 Perché servono ipotesi: una sola realizzazione

Una serie storica è una realizzazione di un processo stocastico $\{X_t\}$. Per stimare qualcosa
(una media, una correlazione, i pesi di una rete) usiamo medie nel tempo di una sola storia; per
usarle al posto delle medie "d'insieme" su tutte le storie possibili servono due ipotesi:

- **stazionarietà**: la quantità che stimiamo non cambia nel tempo;
- **ergodicità**: le medie nel tempo convergono a quella quantità.

Per una rete è la stessa cosa detta in un'altra lingua: la distribuzione congiunta di ingressi e
obiettivo nel training deve essere quella del test. Se non lo è (dataset shift, concept drift)
la rete impara una relazione che non vale più.

### 3.2 Stazionarietà

- **Forte**: la distribuzione congiunta di $(X_{t_1},\dots,X_{t_k})$ non cambia spostando tutti
  i tempi della stessa quantità.
- **Debole (in covarianza)**: media costante, varianza finita e costante, covarianza
  $\gamma(k)=\mathrm{Cov}(X_t,X_{t+k})$ che dipende solo dal ritardo $k$.

Le due non coincidono. Un processo può essere stazionario in senso forte senza varianza finita
(per esempio con code di indice $\alpha<2$), e quindi non in senso debole. Un GARCH con
$\alpha+\beta<1$ è stazionario in senso debole: la varianza condizionata cambia ogni giorno, ma
quella incondizionata è costante. Un IGARCH ($\alpha+\beta=1$) è stazionario in senso forte ma ha
varianza incondizionata infinita (Nelson, 1990). Per i rendimenti azionari "stazionario" va
quindi sempre detto rispetto a cosa: media, varianza, dipendenza, distribuzione.

### 3.3 Trend deterministico, trend stocastico, radice unitaria

- **Trend deterministico**: $y_t = a + bt + u_t$ con $u_t$ stazionario. Gli shock passano, la
  serie torna alla retta.
- **Trend stocastico (radice unitaria)**: $y_t = y_{t-1} + \mu + \varepsilon_t$. Gli shock sono
  permanenti e la varianza cresce con $t$. La serie è integrata di ordine 1, $I(1)$; la differenza
  $\Delta y_t$ è $I(0)$.

Trattare l'uno come l'altro crea artefatti: differenziare un trend deterministico introduce una
media mobile non invertibile; togliere una retta a una passeggiata aleatoria lascia cicli finti
(Nelson e Kang, 1981). Due passeggiate aleatorie indipendenti, regredite l'una sull'altra, danno
t e R² alti senza alcun legame (regressione spuria: Granger e Newbold, 1974; Phillips, 1986).

**Test.** ADF e Phillips-Perron hanno come ipotesi nulla la radice unitaria; KPSS ha come nulla
la stazionarietà (attorno a una costante o a un trend). Si usano insieme: ADF che non rifiuta e
KPSS che rifiuta indicano $I(1)$. Questi test hanno poca potenza vicino alla radice unitaria, e
una rottura strutturale in una serie stazionaria li fa sembrare $I(1)$ (Perron, 1989); il test
di Zivot e Andrews (1992) cerca la radice unitaria lasciando una rottura in data ignota.

Più serie $I(1)$ possono avere una combinazione lineare stazionaria (cointegrazione: Engle e
Granger, 1987), la base del pairs trading. Per una classifica tra titoli non serve.

### 3.4 Integrazione frazionaria e memoria lunga

Tra $I(0)$ e $I(1)$ c'è un continuo: $(1-L)^d X_t = \varepsilon_t$. Con $0<d<0{,}5$ il processo è
stazionario ma con memoria lunga: l'autocorrelazione decade come $k^{2d-1}$, a potenza e non
esponenzialmente, e l'esponente di Hurst è $H=d+0{,}5$. Si stima con lo stimatore log-periodogramma
di Geweke e Porter-Hudak (GPH, 1983). Nei rendimenti la memoria lunga è debole o assente (Lo,
1991); nella volatilità, cioè in $|r_t|$ e $r_t^2$, è forte (Ding, Granger e Engle, 1993).

Prendere i rendimenti vuol dire $d=1$: la serie diventa stazionaria ma perde tutta la memoria del
livello. López de Prado (2018, cap. 5) propone di cercare il $d$ più piccolo che rende la serie
stazionaria per l'ADF (differenze frazionarie a finestra fissa, FFD), così da conservare più
memoria possibile.

### 3.5 Dipendenza lineare ed efficienza

Campbell, Lo e MacKinlay (1997) distinguono tre versioni della passeggiata aleatoria: incrementi
indipendenti e identicamente distribuiti, incrementi indipendenti, incrementi solo non
correlati. Un mercato efficiente richiede al più la terza, cioè rendimenti imprevedibili in
media (differenza di martingala), non indipendenti: la volatilità può essere prevedibilissima
senza che lo sia la media.

Strumenti: autocorrelazione (ACF) e test di Ljung-Box; rapporto di varianza
$VR(q)=\mathrm{Var}(r_t+\dots+r_{t-q+1})/(q\,\mathrm{Var}(r_t)) = 1+2\sum_{k<q}(1-k/q)\rho_k$,
con la statistica robusta all'eteroschedasticità di Lo e MacKinlay (1988). $VR>1$ indica
persistenza, $VR<1$ ritorno verso la media.

La microstruttura lascia tracce che non sono informazione: il rimbalzo tra denaro e lettera dà
autocorrelazione negativa al primo ritardo (Roll, 1984); gli scambi non sincroni danno
autocorrelazione positiva ai portafogli e correlazioni incrociate in cui i titoli grandi
anticipano i piccoli (Lo e MacKinlay, 1990).

### 3.6 Dipendenza non lineare: volatilità

La varianza condizionata dei rendimenti cambia e si raggruppa: giorni agitati seguono giorni
agitati (Mandelbrot, 1963). I modelli ARCH (Engle, 1982) e GARCH (Bollerslev, 1986) la
descrivono: $\sigma_t^2=\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2$. La persistenza è
$\alpha+\beta$ e l'emivita di uno shock è $\ln 0{,}5/\ln(\alpha+\beta)$. Il GJR (Glosten,
Jagannathan e Runkle, 1993) aggiunge $\gamma\,\varepsilon_{t-1}^2\mathbf{1}[\varepsilon_{t-1}<0]$:
i ribassi alzano la volatilità più dei rialzi (effetto leva: Black, 1976). Con innovazioni t di
Student (Bollerslev, 1987) il modello cattura anche parte delle code. Il test ARCH-LM di Engle
verifica se i quadrati dei residui sono prevedibili.

Cont (2001) riassume i "fatti stilizzati" dei rendimenti: assenza di autocorrelazione lineare,
code pesanti, asimmetria tra guadagni e perdite, gaussianità per aggregazione, raggruppamento
della volatilità, code pesanti anche condizionate, decadimento lento dell'autocorrelazione dei
rendimenti assoluti, effetto leva, legame tra volumi e volatilità.

### 3.7 Code pesanti

Per i rendimenti azionari $P(|r|>x)\sim x^{-\alpha}$ con $\alpha\approx 3$, la "legge cubica
inversa" (Gopikrishnan e altri, 1999; Gabaix e altri, 2003). I momenti di ordine $\geq\alpha$ non
esistono: con $\alpha<4$ la curtosi del campione non converge a nulla e cresce con il campione;
con $\alpha$ vicino a 2 anche la varianza si stima male. L'indice si stima con lo stimatore di
Hill (1975), sensibile al numero di osservazioni di coda usate (Clauset, Shalizi e Newman, 2009).

Conseguenze pratiche: la perdita quadratica è dominata da pochi giorni estremi; le stime OLS
restano corrette ma inefficienti; perdite robuste (Huber, 1964), perdite a quantili e misure per
ranghi come l'IC resistono. Sommando più giorni la distribuzione si avvicina alla normale
(gaussianità per aggregazione), ma lentamente, perché la volatilità è dipendente.

### 3.8 Rotture strutturali e regimi

Una rottura è un cambio dei parametri del processo: della media, della varianza o della
relazione tra ingressi e obiettivo. Test classici: Chow (data nota), sup-F di Quandt e Andrews
(data ignota), Bai e Perron (1998, più rotture), CUSUM. Per la varianza, l'ICSS di Inclán e Tiao
(1994) assume rendimenti indipendenti e gaussiani e con code pesanti e GARCH trova rotture che
non ci sono; il test $\kappa_2$ di Sansó, Aragó e Carrion (2004) corregge per entrambe.
Alternative a rotture nette sono i regimi markoviani (Hamilton, 1989) e il riconoscimento online
dei cambi (BOCPD: Adams e MacKay, 2007, il nostro filtro dell'incremento 10).

Memoria lunga e rotture sono difficili da distinguere: poche rotture producono una memoria lunga
apparente e viceversa (Diebold e Inoue, 2001). Per prevedere, con rotture conviene una finestra
di stima più corta, ma solo se la rottura è grande rispetto al rumore; altrimenti vince la
finestra lunga, che riduce la varianza delle stime (Pesaran e Timmermann, 2007). Nel linguaggio
dell'apprendimento automatico è il concept drift (Gama e altri, 2014).

### 3.9 Ergodicità

Un processo stazionario è ergodico (per la media) se la media nel tempo converge alla media
d'insieme. Per un processo stazionario in covarianza basta che l'autocovarianza si spenga in media
($\frac1T\sum_{k<T}\gamma(k)\to 0$). Il controesempio classico è $X_t=Z$ per ogni $t$, con $Z$
estratto una volta: la media nel tempo converge a $Z$ e non a $E[Z]$. Condizioni più forti
(mixing: la dipendenza tra passato e futuro lontano si spegne) servono ai teoremi del limite
centrale per dati dipendenti, su cui poggiano gli errori standard di Newey e West.

Con una sola storia del mercato l'ergodicità non si può verificare: si assume. Un panel di titoli
aiuta solo in parte, perché i titoli sono dipendenti tra loro (sezione 3.11).

C'è anche un senso economico (Peters, 2019). La ricchezza cresce per moltiplicazione: la media
d'insieme del fattore di crescita $E[1+r]$ non è la crescita nel tempo di una singola storia,
$\exp E[\ln(1+r)]$. La differenza è circa $\sigma^2/2$ (la "perdita da volatilità"). Il
logaritmo rende ergodico un processo moltiplicativo che non lo è; per questo la crescita nel
tempo si massimizza sul rendimento logaritmico atteso (Kelly, 1956). Ne segue che "il titolo con il
rendimento atteso più alto" e "il titolo con la crescita attesa più alta" non sono lo stesso
titolo quando le volatilità sono diverse.

### 3.10 Prevedibilità e rapporto segnale/rumore

Nei rendimenti azionari l'R² fuori campione delle previsioni è dell'ordine dell'1% o meno, e molti
predittori che funzionano nel campione falliscono fuori (Welch e Goyal, 2008). Un R² piccolo può
comunque valere molto (Campbell e Thompson, 2008). Per chi ordina titoli la misura è l'IC: secondo
la legge fondamentale della gestione attiva (Grinold, 1989) il rapporto informativo è circa
$IC\times\sqrt{\text{ampiezza}}$, dove l'ampiezza è il numero di scommesse **indipendenti** in un
anno; titoli correlati e segnali che cambiano lentamente ne contano meno di quante sembrano. Con
costi di transazione conta anche quanto in fretta il segnale perde valore: Gârleanu e Pedersen
(2013) mostrano che conviene muoversi solo in parte verso il portafoglio ideale, dando più peso ai
segnali lenti.

### 3.11 La parte trasversale

Con molti titoli i dati sono un panel (titoli × giorni) e si aggiungono altri problemi.

- **Dipendenza trasversale.** I rendimenti hanno fattori comuni (mercato, settori, stili). Il
  test CD di Pesaran (2004, 2015) la misura; i test che assumono titoli indipendenti, compresi i
  test di radice unitaria di prima generazione per panel (Levin, Lin e Chu, 2002; Im, Pesaran e
  Shin, 2003), sbagliano in sua presenza.
- **Correlazioni che cambiano.** Le correlazioni salgono nelle crisi e nei ribassi (Longin e
  Solnik, 2001; Ang e Chen, 2002); si modellano con il DCC (Engle, 2002). Attenzione: le
  correlazioni misurate nei soli giorni agitati sono gonfiate dalla volatilità stessa (Forbes e
  Rigobon, 2002).
- **Rumore nelle matrici di correlazione.** Con $N$ titoli e $T$ giorni, gli autovalori di una
  matrice di correlazione di serie indipendenti cadono tra
  $(1\pm\sqrt{N/T})^2$ (Marchenko-Pastur). Laloux e altri (1999) mostrano che quasi tutta la matrice
  dei rendimenti sta in quella banda: solo pochi autovalori portano informazione. La quota del
  primo autovalore è l'"absorption ratio" di Kritzman e altri (2011), una misura del rischio
  sistemico.
- **Modelli globali.** Un modello unico per tutti i titoli assume che la dinamica sia la stessa
  per tutti; se non lo è, stima una media delle dinamiche (Pesaran e Smith, 1995). Il vantaggio è
  la quantità di dati. In pratica si rendono confrontabili i titoli: Gu, Kelly e Xiu (2020)
  trasformano ogni caratteristica in rango trasversale, ogni mese, prima di darla alle reti.
- **Obiettivi relativi.** Se conta la classifica, la parte del rendimento comune a tutti i titoli
  di un giorno è rumore per la classifica: togliere la media del giorno (o usare il rango)
  allinea la perdita con la misura.
- **Sopravvivenza.** Un universo fatto solo di titoli quotati oggi esclude i falliti e i
  delistati, e sposta verso l'alto i rendimenti medi del passato (Brown, Goetzmann, Ibbotson e
  Ross, 1992; per i rendimenti di delisting Shumway, 1997).

### 3.12 Inferenza con dati sovrapposti, dipendenti e molto provati

- **Obiettivi sovrapposti.** Un rendimento a 5 giorni calcolato ogni giorno condivide 4 giorni
  con quello successivo: le osservazioni non sono indipendenti e gli errori standard ingenui sono
  troppo piccoli. Si corregge con Hansen e Hodrick (1980) o Newey e West (1987).
- **Validazione nel tempo.** La validazione incrociata standard mescola passato e futuro; per le
  serie si usano finestre in avanti con un distacco (purging ed embargo: López de Prado, 2018;
  Bergmeir, Hyndman e Koo, 2018).
- **Test multipli.** Provando molte varianti sugli stessi anni la migliore sembra buona per caso.
  Correzioni: Reality Check di White (2000), SPA di Hansen (2005), soglia t > 3 di Harvey, Liu e Zhu
  (2016), Sharpe "deflazionato" di Bailey e López de Prado (2014). Per confrontare due previsioni
  sugli stessi giorni si usa il test di Diebold e Mariano (1995) sulle differenze, con errore di
  Newey-West.

## 4. I nostri dati alla prova

### 4.1 Universo

| Anno | 2006 | 2009 | 2012 | 2015 | 2018 | 2021 | 2024 |
|------|------|------|------|------|------|------|------|
| Titoli con dati | 110 | 123 | 128 | 145 | 166 | 179 | 198 |
| Acquistabili, media giornaliera | 0 | 65 | 63 | 86 | 104 | 114 | 122 |

83 titoli su 198 arrivano in borsa dopo metà 2007. Tutti sono quotati oggi: nel 2007 il panel ha
110-121 titoli che sono sopravvissuti tutti fino al 2024. Il FTSE MIB (indice di prezzo) è sceso
dell'1,1% l'anno nel 2007-2024; l'ETF CSMIB, che include i dividendi e i titoli usciti, ha reso il
6,3% l'anno da marzo 2010; i nostri titoli acquistabili a pesi uguali, sullo stesso periodo e con
i dividendi, il 7,1% ([P1](#p1), [P2](#p2)).

<!-- prova P1 -->
<a id="p1"></a>
<details>
<summary><b>Prova P1. Universo</b></summary>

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

</details>
<!-- fine prova P1 -->

<!-- prova P2 -->
<a id="p2"></a>
<details>
<summary><b>Prova P2. Sopravvivenza</b></summary>

**Metodo.** Crescita composta annua = (ultimo / primo)^(365,25 / giorni) − 1. FTSE MIB: indice di prezzo (`benchmark.parquet`). CSMIB.MI: chiusura aggiustata dell'ETF, con i dividendi reinvestiti. Pesi uguali: media dei rendimenti semplici dei titoli acquistabili di ogni giorno, composta (ribilanciata ogni giorno, senza costi), dal primo giorno dell'ETF.

- FTSE MIB, prezzo, 2007-2024: -1,1% l'anno.
- ETF CSMIB dal 2010-03-09: 6,3% l'anno.
- Titoli acquistabili a pesi uguali, stesso periodo: 7,1% l'anno.

</details>
<!-- fine prova P2 -->

### 4.2 Prezzi: radice unitaria

| Test, 176 titoli | Quota che rifiuta al 5% |
|------------------|-------------------------|
| ADF sul log-prezzo, costante e trend (nulla: radice unitaria) | 8% |
| KPSS sul log-prezzo, attorno al trend (nulla: stazionario) | 100% |
| Zivot-Andrews su FTSE MIB e indice a pesi uguali (con una rottura) | non rifiuta (p 0,58 e 0,50) |

I log-prezzi sono $I(1)$, anche ammettendo una rottura: nessun trend deterministico da togliere.
L'8% di rifiuti dell'ADF è vicino al 5% atteso per caso ([P3](#p3)).

<!-- prova P3 -->
<a id="p3"></a>
<details>
<summary><b>Prova P3. Prezzi: radice unitaria</b></summary>

**Metodo.** Per ogni titolo, sul log-prezzo: ADF con costante e trend e ritardi scelti con l'AIC (`statsmodels` `adfuller`); KPSS attorno al trend con ritardi automatici (`kpss`). Zivot-Andrews con una rottura in costante e trend (`arch.unitroot.ZivotAndrews`) sul log del FTSE MIB e sulla somma dei rendimenti medi dei titoli acquistabili (prima del 2009, quando quasi nessun titolo è acquistabile, di tutti i titoli).

| Test | Quota dei titoli che rifiuta al 5% |
|---|---|
| ADF sul log-prezzo (nulla: radice unitaria) | 8,0% |
| KPSS sul log-prezzo (nulla: stazionario attorno al trend) | 100,0% |

Zivot-Andrews: FTSE MIB statistica -3,88, p 0,58; pesi uguali -4,01, p 0,50. Con 176 titoli e tutti con radice unitaria ci si aspetta il 5% di rifiuti dell'ADF, con un errore standard di 1,6% se i titoli fossero indipendenti.

</details>
<!-- fine prova P3 -->

### 4.3 Rendimenti: stazionarietà in media e in varianza

| Test, 176 titoli | Quota che rifiuta al 5% |
|------------------|-------------------------|
| ADF sui rendimenti | 100% |
| KPSS sui rendimenti (stazionari in media) | 8,5% |
| KPSS sui quadrati dei rendimenti | 56% |
| KPSS su log\|r\| | 75% |

I rendimenti sono stazionari in media. La loro scala no, o almeno non come un processo a memoria
corta: il KPSS rifiuta sui quadrati e sui valori assoluti, ma il KPSS rifiuta anche in presenza
di memoria lunga stazionaria (Lee e Schmidt, 1996), quindi da solo non distingue (sezione 4.7).

La media, poi, è quasi invisibile: il titolo mediano ha una volatilità del 35% l'anno e un
rendimento logaritmico medio del 2,6% l'anno. Con 5 anni di dati l'errore standard della media
annua di un titolo è circa $35\%/\sqrt5 \approx 16\%$: la media del singolo titolo non si stima.
Per questo servono modelli globali e confronti tra titoli, non previsioni del livello ([P4](#p4)).

<!-- prova P4 -->
<a id="p4"></a>
<details>
<summary><b>Prova P4. Rendimenti: stazionarietà in media e in varianza</b></summary>

**Metodo.** ADF con costante (ritardi con l'AIC) sui rendimenti; KPSS attorno a una costante sui rendimenti, sui loro quadrati e su log|r| (senza i rendimenti nulli). Volatilità annua = deviazione × √252; media annua = media × 252.

| Test | Quota dei titoli che rifiuta al 5% |
|---|---|
| ADF sui rendimenti | 100,0% |
| KPSS sui rendimenti | 8,5% |
| KPSS sui quadrati | 55,7% |
| KPSS su log\|r\| | 75,0% |

Titolo mediano: volatilità 35,4%, rendimento logaritmico medio 2,6% l'anno. Errore standard della media annua stimata su 5 anni: 35,4% / √5 = 15,8%.

</details>
<!-- fine prova P4 -->

### 4.4 Dipendenza lineare

| Misura | Valore |
|--------|--------|
| Autocorrelazione al ritardo 1, titolo mediano | -0,016 |
| Titoli con autocorrelazione al ritardo 1 significativa | 36% negativa, 21% positiva |
| Ljung-Box (10 ritardi) che rifiuta (non robusto all'eteroschedasticità: sovrastima; Lobato, Nankervis e Savin, 2001) | 66% dei titoli |
| Rapporto di varianza a 5 giorni che rifiuta (robusto) | 28% dei titoli, mediana 0,99 |
| FTSE MIB: VR a 2, 5, 10, 20 giorni | 0,97 0,96 0,94 0,96, nessuno significativo |
| Indice a pesi uguali: VR a 2, 5, 10, 20 giorni | 1,08 1,23 1,31 1,41, tutti con p < 0,001 |
| Grandi (ieri) contro piccoli (oggi), correlazione | 0,10; il contrario 0,03 |

Il FTSE MIB (titoli grandi) è una passeggiata aleatoria; la media a pesi uguali dei nostri titoli
no: ha autocorrelazione positiva (0,08 e 0,07 ai primi due ritardi) perché i titoli piccoli
seguono i grandi con un giorno di ritardo. È la firma degli scambi non sincroni di Lo e MacKinlay
(1990), non un trend da sfruttare ([P5](#p5)).

L'autocorrelazione dipende dalla liquidità (terzili del controvalore mediano):

| Terzile di liquidità | Autocorr. ritardo 1 | Giorni a rendimento zero | Quota di giorni acquistabili | Varianza dovuta alla notte |
|----------------------|--------------------:|-------------------------:|-----------------------------:|---------------------------:|
| Basso | -0,045 | 12,5% | 2,5% | 50% |
| Medio | +0,006 | 4,1% | 52% | 28% |
| Alto | +0,005 | 1,9% | 89% | 25% |

I titoli poco liquidi hanno il rimbalzo di Roll, molti giorni senza prezzo nuovo e aperture spesso
uguali alla chiusura del giorno prima (17,5% dei giorni non acquistabili, 10% di quelli
acquistabili). Sono quasi mai acquistabili, ma il 47% dei rendimenti validi del 2007-2024 cade in
giorni in cui il titolo non è acquistabile, e i modelli si addestrano su tutti. L'ipotesi che i
titoli abbiano la stessa dinamica è rifiutata: la dispersione delle autocorrelazioni al ritardo 1
tra titoli è molto più grande di quella dovuta al campionamento ($Q=2.722$ con 175 gradi di
libertà, p ≈ 0) ([P6](#p6)).

<!-- prova P5 -->
<a id="p5"></a>
<details>
<summary><b>Prova P5. Dipendenza lineare</b></summary>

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

</details>
<!-- fine prova P5 -->

<!-- prova P6 -->
<a id="p6"></a>
<details>
<summary><b>Prova P6. Liquidità ed eterogeneità</b></summary>

**Metodo.** Terzili dei titoli per controvalore giornaliero mediano; in ogni terzile la mediana di: autocorrelazione al ritardo 1, quota di giorni a rendimento zero, quota di giorni acquistabili, quota della varianza dovuta alla notte Var(notte) / Var(notte + giorno), gradi di libertà della t del GJR-GARCH. Apertura ferma: apertura uguale alla chiusura del giorno prima. Omogeneità: se tutti i titoli avessero la stessa autocorrelazione, con Var(ρ̂ᵢ) ≈ 1/nᵢ la statistica Q = Σ nᵢ (ρ̂ᵢ − ρ̄)² sarebbe un χ² con N − 1 gradi di libertà.

| Terzile | Autocorr. ritardo 1 | Giorni a rendimento zero | Giorni acquistabili | Varianza dovuta alla notte | Gradi di libertà t |
|---|---|---|---|---|---|
| basso | -0,045 | 12,5% | 2,5% | 50% | 3,2 |
| medio | 0,006 | 4,1% | 52,0% | 28% | 4,1 |
| alto | 0,005 | 1,9% | 89,0% | 24% | 5,2 |

- Aperture ferme: 17,5% dei giorni non acquistabili, 10,4% di quelli acquistabili.
- Rendimenti validi 2007-2024 in giorni non acquistabili: 46,8%.
- Omogeneità: Q = 2.721,6 con 175 gradi di libertà, p < 10⁻¹⁵.

</details>
<!-- fine prova P6 -->

### 4.5 Volatilità

![Autocorrelazione dei rendimenti e dei rendimenti assoluti](serie-storiche/acf.png)

| Misura, 176 titoli | Mediana | 10°-90° percentile |
|--------------------|--------:|-------------------:|
| Autocorrelazione di \|r\| a 1, 5, 20, 60, 120, 250 sedute | 0,23 0,14 0,07 0,05 0,03 0,00 | |
| ARCH-LM (5 ritardi) che rifiuta | 98% dei titoli | |
| GJR-GARCH: α | 0,10 | 0,02-0,24 |
| GJR-GARCH: γ (effetto leva) | 0,10 | 0,04-0,22 |
| GJR-GARCH: β | 0,82 | 0,60-0,92 |
| Persistenza α + β + γ/2 | 0,98 | 0,92-1,00 |
| Emivita di uno shock (titoli con persistenza < 1; per il 15% è 1) | 26 sedute | 15-59 (quartili) |
| Titoli con persistenza ≥ 0,99 | 35% | |
| Gradi di libertà della t di Student | 4,2 | 3,0-5,7 |
| d di GPH su \|r\| (memoria lunga) | 0,31 | 0,17-0,45 |
| d di GPH su r | -0,01 | -0,14-0,11 |
| ARCH-LM sui residui standardizzati del GARCH che rifiuta | 10% dei titoli | |

La volatilità è la parte prevedibile: si raggruppa, ricorda per mesi (memoria lunga con $d\approx
0{,}3$, autocorrelazione dei valori assoluti ancora 0,03 dopo 120 sedute) e sale dopo i ribassi.
Sul FTSE MIB l'effetto leva è tutto: α = 0, γ = 0,15, β = 0,90; la correlazione tra il rendimento
di oggi e la somma dei valori assoluti dei 5 giorni dopo è -0,18. Un GARCH(1,1) con t di Student
toglie quasi tutto il raggruppamento (l'ARCH-LM sui residui rifiuta solo nel 10% dei titoli)
([P7](#p7)).

<!-- prova P7 -->
<a id="p7"></a>
<details>
<summary><b>Prova P7. Volatilità</b></summary>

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

</details>
<!-- fine prova P7 -->

### 4.6 Code

| Misura, 176 titoli | Mediana | 10°-90° percentile |
|--------------------|--------:|-------------------:|
| Curtosi in eccesso, rendimenti a 1 giorno | 8,1 | 3,8-24 |
| ... a 5, 10, 20 giorni (non sovrapposti) | 5,1 5,2 3,0 | |
| Indice di coda di Hill, coda sinistra | 3,2 | 2,5-3,8 |
| Indice di coda di Hill, coda destra | 3,1 | 2,3-3,7 |
| Titoli con indice sinistro < 4 / < 3 | 95% / 38% | |
| Curtosi in eccesso dei residui GARCH | 5,9 | 2,2-25 |
| Indice di Hill dei residui GARCH | 3,6 | 3,0-4,2 |
| Jarque-Bera che rifiuta | 100% | |

Le code seguono la legge cubica: per quasi tutti i titoli il quarto momento probabilmente non
esiste, quindi le curtosi del campione (fino a 637) vanno lette come "molto grandi", non come
stime. Il GARCH spiega una parte delle code, non tutte: restano salti. Per l'obiettivo a 5 giorni
dall'apertura, standardizzato come nel training (una media e una deviazione per tutti i
campioni), l'1% dei campioni più estremi fa il 32% della somma dei quadrati e il 10% ne fa il
70%; il 19% dei campioni cade oltre 1 deviazione, nella zona lineare della Huber con delta 1
([P8](#p8)).

<!-- prova P8 -->
<a id="p8"></a>
<details>
<summary><b>Prova P8. Code</b></summary>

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

</details>
<!-- fine prova P8 -->

### 4.7 Varianza: rotture o memoria lunga?

| | FTSE MIB | Media a pesi uguali |
|-|----------|--------------------|
| Rotture della varianza, test κ₂ robusto (segmenti di almeno 60 sedute), soglia 1,405 | una, il 12 luglio 2016: volatilità 28% prima, 20% dopo | nessuna |
| Lo stesso con la soglia asintotica 1,358 | sei: cinque tra luglio 2007 e maggio 2009 (volatilità fino al 63% tra settembre e dicembre 2008) e quella del 2016 | una, il 12 luglio 2016: 22% prima, 18% dopo |
| Volatilità mediana dei titoli per anno | da 0,27 (2017, 2019) a 0,48 (2008) e 0,45 (2020) | |

La volatilità cambia molto da un anno all'altro, ma fuori dalla crisi del 2007-2009 il test robusto
alle code e al GARCH vede quei cambi come oscillazioni di un processo stazionario a memoria lunga,
non come rotture della varianza incondizionata, a parte la discesa dopo luglio 2016. Nella crisi
le rotture dipendono dalla soglia: il loro numero non è una conclusione robusta, il fatto che siano
poche in 18 anni sì. Coerente con Diebold e
Inoue: non si può dire con certezza quale delle due descrizioni sia vera, ma per i modelli conta
che la scala dei rendimenti cambi di quasi due volte tra un regime e l'altro, e che il cambio
duri mesi.

Con un tasso di cambio di 1/250 il BOCPD dell'incremento 10 si aspetta in media un cambio di
regime all'anno, circa 18 in 18 anni, su una serie in cui il test robusto ne trova da uno a sei,
a seconda della soglia ([P9](#p9)).

<!-- prova P9 -->
<a id="p9"></a>
<details>
<summary><b>Prova P9. Varianza: rotture o memoria lunga?</b></summary>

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

</details>
<!-- fine prova P9 -->

### 4.8 Memoria e differenze frazionarie

Il $d$ minimo che rende stazionario il log-prezzo per l'ADF (FFD, soglia dei pesi $10^{-4}$) è
0,15 per il titolo mediano (da 0 a 0,35), e la serie così ottenuta ha correlazione 0,97 con il
log-prezzo. I rendimenti ($d=1$) buttano quasi tutta questa memoria. Per una classifica tra titoli
la memoria lunga del prezzo arriva comunque nelle feature di tipo momentum; ma la finestra
dell'LSTM (120 sedute) non copre i 12 mesi del momentum classico ([P10](#p10)).

<!-- prova P10 -->
<a id="p10"></a>
<details>
<summary><b>Prova P10. Memoria e differenze frazionarie</b></summary>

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

</details>
<!-- fine prova P10 -->

### 4.9 Notte e giorno

![Rendimento cumulato di notte e di giorno](serie-storiche/notte_giorno.png)

| Media per seduta, titoli acquistabili | Notte | Giorno |
|---------------------------------------|------:|-------:|
| 2009-2024 | +0,125% | -0,117% |
| Anni con il segno della media | 16 su 16 positivi | 15 su 16 negativi |
| ETF CSMIB (annuo) | +17,0% | -11,4% |
| FTSE MIB (annuo) | +12,2% | -13,0% |

Tutto il rendimento medio arriva di notte, tra la chiusura e l'apertura del giorno dopo, e di
giorno si perde. È un fatto documentato su molti mercati (Cliff, Cooper e Gulen, 2008; Lou, Polk e
Skouras, 2019; Boyarchenko, Larsen e Whelan, 2023), ma qui è grande: va verificato con i prezzi
d'asta ufficiali di Borsa Italiana per i titoli meno liquidi, dove le aperture Yahoo sono spesso
uguali alla chiusura precedente. Sull'ETF, molto liquido, c'è comunque ([P11](#p11)).

Conseguenze per l'obiettivo dell'incremento 36. A 5 giorni il rendimento medio dalla chiusura è
+0,044%, quello dall'apertura -0,081%: comprando all'apertura si perde la prima notte (+0,125% in
media). Il backtest poi vende all'apertura dopo la fine dell'obiettivo, e incassa una notte in più
(+0,125%) che l'obiettivo non contiene. I segnali cambiano con il punto di partenza:

| IC medio, 5 giorni, acquistabili 2009-2024 | Dalla chiusura | Dall'apertura |
|--------------------------------------------|---------------:|--------------:|
| Inversione del giorno (-r di oggi) | 0,027 | 0,010 |
| Inversione della parte di giorno di oggi | 0,025 | 0,002 |
| Inversione della notte di oggi (salto all'apertura) | 0,003 | 0,016 (t 7,1; 15 anni su 16 positivi) |

L'inversione del movimento di giorno si consuma nella notte successiva (correlazione tra giorno di
oggi e notte di domani -0,07 nel titolo mediano): per questo dall'apertura sparisce. Il salto
all'apertura di oggi invece continua a invertirsi nei giorni dopo, ed è uno dei segnali più
stabili che abbiamo; l'LSTM e il GRU non lo vedono, perché leggono solo le chiusure ([P11](#p11), [P12](#p12)).

<!-- prova P11 -->
<a id="p11"></a>
<details>
<summary><b>Prova P11. Notte e giorno</b></summary>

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

</details>
<!-- fine prova P11 -->

<!-- prova P12 -->
<a id="p12"></a>
<details>
<summary><b>Prova P12. Segnali dalla chiusura e dall'apertura</b></summary>

**Metodo.** IC giornaliero (correlazione di rango tra i titoli acquistabili, almeno 5) dal 2009, con l'obiettivo a 5 giorni dalla chiusura e dall'apertura; t di Newey-West con 10 ritardi. Segnali come in [P19](#p19).

| Segnale | IC dalla chiusura | IC dall'apertura | t dall'apertura | Anni positivi dall'apertura |
|---|---|---|---|---|
| Inversione del giorno | 0,027 | 0,010 | 3,9 | 14/16 |
| Inversione della parte di giorno | 0,025 | 0,002 | 1,0 | 8/16 |
| Inversione della notte di oggi | 0,003 | 0,016 | 7,1 | 15/16 |

</details>
<!-- fine prova P12 -->

### 4.10 Parte trasversale

![Correlazione media tra i titoli acquistabili](serie-storiche/correlazione.png)

| Anno | Titoli | Correlazione media | Quota del 1° autovalore | Autovalori oltre Marchenko-Pastur | Scommesse indipendenti |
|------|-------:|-------------------:|------------------------:|----------------------------------:|-----------------------:|
| 2011 | 62 | 0,45 | 47% | 2 | 2,2 |
| 2013 | 53 | 0,25 | 29% | 2 | 3,8 |
| 2017 | 73 | 0,19 | 22% | 3 | 5,0 |
| 2020 | 95 | 0,44 | 46% | 3 | 2,3 |
| 2022 | 109 | 0,37 | 40% | 3 | 2,7 |
| 2024 | 110 | 0,20 | 22% | 3 | 4,9 |

(Titoli acquistabili con dati in almeno il 97% dei giorni dell'anno; scommesse indipendenti =
$N/(1+(N-1)\bar\rho)$; tutti gli anni dal 2009 in [P13](#p13).)

- **Dipendenza fortissima.** Test CD di Pesaran: 1.196 (correlazione media 0,17 su 17.531 coppie;
  sotto l'ipotesi di indipendenza sarebbe una normale standard). L'R² mediano di un titolo sulla
  media del giorno è 0,18 su base giornaliera e 0,24 su base settimanale ([P14](#p14)).
- **Correlazioni che cambiano.** La correlazione media su 63 sedute va da 0,10 (marzo 2024) a 0,57
  (aprile 2020), mediana 0,28, con picchi nelle crisi del 2010-2011, 2015-2016, 2020 e 2022. Nei
  giorni in cui la media dei titoli scende di più di una deviazione è 0,30, nei giorni normali
  0,15, nei giorni in cui sale di più di una deviazione 0,14 (le correlazioni condizionate sono
  gonfiate dalla volatilità, ma l'asimmetria tra ribassi e rialzi resta) ([P14](#p14)).
- **Il fattore di mercato nell'obiettivo.** La varianza dell'obiettivo dei titoli acquistabili si
  divide tra la media del giorno (comune a tutti, irrilevante per la classifica) e lo scarto dalla
  media: la media del giorno pesa il 28% dei rendimenti giornalieri, il 31% dell'obiettivo a 5
  giorni dall'apertura e il 34% di quello a 10. Anno per anno, a 5 giorni, va dal 10% (2024) al
  47% (2020): nelle crisi pesa di più ([P15](#p15)).
- **Tolta la media del giorno**, la stessa matrice ha correlazione media circa zero (-1/(N-1) per
  costruzione), primo autovalore al 7-16%, 3-7 autovalori oltre la banda di rumore (i settori). La
  formula delle scommesse indipendenti lì non vale (sezione 8); il numero effettivo di dimensioni
  $N^2/\sum\lambda^2$ passa da 4-17 a 23-50, contro 44-76 di altrettante serie indipendenti con gli
  stessi giorni: decine di direzioni indipendenti invece di poche unità ([P13](#p13)).
- **Dispersione.** La deviazione trasversale dell'obiettivo a 5 giorni va da 3,4% (2010) a 5,2%
  (2009); nello stesso periodo la volatilità mediana dei titoli va da 27% a 45% l'anno ([P9](#p9), [P16](#p16)).

<!-- prova P13 -->
<a id="p13"></a>
<details>
<summary><b>Prova P13. Struttura trasversale anno per anno</b></summary>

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

</details>
<!-- fine prova P13 -->

<!-- prova P14 -->
<a id="p14"></a>
<details>
<summary><b>Prova P14. Dipendenza tra titoli e correlazioni che cambiano</b></summary>

**Metodo.** CD di Pesaran = √(2 / (N(N − 1))) Σᵢ<ⱼ √Tᵢⱼ ρᵢⱼ sulle coppie con almeno 500 giorni in comune dal 2007 (correlazioni con media e deviazione di tutto il campione di ogni titolo); sotto l'indipendenza è una normale standard. R²: per i titoli con più di 500 giorni, quadrato della correlazione con la media di tutti i titoli, giornaliera e sulle somme settimanali. Correlazione mobile: finestre di 63 sedute ogni 21, titoli acquistabili senza buchi nella finestra, almeno 20. Correlazioni condizionate: giorni dal 2009 divisi per lo z della media dei titoli acquistabili (< −1, tra −1 e 1, > 1); correlazioni tra i titoli presenti in più del 95% di quei giorni.

- CD = 1.196; correlazione media 0,174 su 17.531 coppie.
- R² mediano: 0,18 giornaliero, 0,24 settimanale.
- Correlazione mobile: minimo 0,102 (2024-03-21), massimo 0,571 (2020-04-09), mediana 0,280; grafico [correlazione.png](serie-storiche/correlazione.png).
- Condizionate: giorni di ribasso 0,298, normali 0,146, di rialzo 0,136.

</details>
<!-- fine prova P14 -->

<!-- prova P15 -->
<a id="p15"></a>
<details>
<summary><b>Prova P15. Il fattore di mercato nell'obiettivo</b></summary>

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

</details>
<!-- fine prova P15 -->

<!-- prova P16 -->
<a id="p16"></a>
<details>
<summary><b>Prova P16. Dispersione dell'obiettivo</b></summary>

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

</details>
<!-- fine prova P16 -->

### 4.11 Scala ed eterogeneità tra titoli

La volatilità annua dei titoli va da 26% (10° percentile) a 52% (90°). Con una sola media e una
sola deviazione per tutti i campioni, come nella standardizzazione globale dell'LSTM, il 10% dei
titoli più volatili fornisce il 10,5% dei campioni ma il 27% della somma dei quadrati
dell'obiettivo: la perdita è guidata dai titoli e dai periodi più agitati ([P17](#p17)).

<!-- prova P17 -->
<a id="p17"></a>
<details>
<summary><b>Prova P17. Scala tra titoli</b></summary>

**Metodo.** Volatilità giornaliera × √252 di ogni titolo su tutta la sua storia (tutti i titoli); 10% dei titoli più volatili; quota dei campioni dell'obiettivo a 5 giorni (tutti i titoli con un prezzo) e della somma dei quadrati attorno alla media generale.

10° percentile 26%, 90° 52%; il 10% più volatile ha il 10,5% dei campioni e il 26,7% della somma dei quadrati.

</details>
<!-- fine prova P17 -->

### 4.12 Ergodicità e perdita da volatilità

| Misura | Valore |
|--------|-------:|
| Rendimento semplice medio annuo, titolo mediano | 8,3% |
| Crescita logaritmica media annua, titolo mediano | 2,6% |
| Titoli con media semplice positiva ma crescita negativa | 18% |
| Titoli con crescita negativa sulla loro storia | 40% |

Per quintili di volatilità passata (20 sedute), sui titoli acquistabili, a 5 giorni dall'apertura:

| Quintile | Volatilità annua | Media semplice | Media logaritmica | Mediana |
|----------|-----------------:|---------------:|------------------:|--------:|
| 1 (bassa) | 19% | +0,16% | +0,09% | +0,15% |
| 3 | 30% | +0,08% | -0,04% | 0,00% |
| 5 (alta) | 53% | -0,10% | -0,34% | -0,35% |

La bassa volatilità rende di più anche in rendimento semplice (l'anomalia della bassa volatilità:
Ang e altri, 2006; Frazzini e Pedersen, 2014), ma in logaritmo la distanza tra il primo e l'ultimo
quintile quasi raddoppia (da 0,25 a 0,43 punti): circa il 40% è perdita da volatilità. L'IC, che
confronta ranghi, non distingue i due casi (il rango di un rendimento semplice è quello del suo
logaritmo) e premia chi indovina la mediana; un portafoglio a pesi uguali incassa invece la media
semplice dei titoli. Un modello addestrato sul rendimento logaritmico impara a preferire i titoli
calmi anche quando il loro rendimento atteso semplice non è più alto ([P18](#p18)).

<!-- prova P18 -->
<a id="p18"></a>
<details>
<summary><b>Prova P18. Ergodicità e perdita da volatilità</b></summary>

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

</details>
<!-- fine prova P18 -->

### 4.13 Relazioni predittive che cambiano

![IC annuale con l'obiettivo dall'apertura a 5 giorni](serie-storiche/ic_annuale.png)

IC con l'obiettivo a 5 giorni dall'apertura, titoli acquistabili, 2009-2024 (prima quasi nessun
titolo è acquistabile: servono due anni di storia), errori di Newey-West con 10 ritardi ([P19](#p19)):

| Segnale (nessuna rete) | IC medio | t | Anni positivi | Autocorrelazione dell'IC giornaliero | Correlazione dell'IC tra anni consecutivi |
|------------------------|---------:|--:|--------------:|-------------------------------------:|------------------------------------------:|
| Bassa volatilità (20 sedute) | 0,047 | 7,2 | 16/16 | 0,77 | -0,16 |
| Momentum 12-1 mesi | 0,046 | 6,7 | 16/16 | 0,81 | -0,36 |
| Inversione della notte di oggi | 0,016 | 7,1 | 15/16 | 0,02 | -0,17 |
| Inversione a 5 giorni | 0,014 | 3,1 | 12/16 | 0,62 | -0,08 |
| Inversione del giorno | 0,010 | 3,9 | 14/16 | 0,07 | 0,34 |
| Inversione a 20 giorni | 0,002 | 0,3 | 10/16 | 0,73 | 0,14 |

I segnali lenti (volatilità, momentum) sono i più forti e i più stabili, positivi in tutti i 16
anni; le inversioni di breve cambiano segno da un anno all'altro (5 giorni: negativa nel 2016,
2020, 2023, 2024). Per nessun segnale l'IC di un anno prevede quello dell'anno dopo: con 16 anni
(15 coppie) una correlazione tra anni consecutivi è significativa al 5% solo sopra 0,51 in valore
assoluto (sezione 8), e nessuna supera 0,42. Il momentum ha l'anno più debole nel 2009 (0,010),
l'anno del crollo del momentum descritto da Daniel e Moskowitz (2016), ma resta positivo.
Expanding batte rolling per l'LSTM (0,062 contro 0,057): con rotture piccole rispetto al rumore la
finestra lunga vince, come prevede Pesaran e Timmermann.

<!-- prova P19 -->
<a id="p19"></a>
<details>
<summary><b>Prova P19. Segnali semplici e relazioni che cambiano</b></summary>

**Metodo.** Segnali calcolati con i soli prezzi fino a oggi. IC giornaliero come in [P12](#p12), dal 2009: prima quasi nessun titolo è acquistabile (servono due anni di storia; nel 2008 in media 5,2 titoli al giorno). t di Newey-West con 10 ritardi; autocorrelazione dell'IC giornaliero al ritardo 1; correlazione tra gli IC di anni consecutivi (15 coppie: è significativa al 5% sopra r = t/√(t² + 13) con t = 2,16, cioè 0,51).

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

Grafico: [ic_annuale.png](serie-storiche/ic_annuale.png).

</details>
<!-- fine prova P19 -->

### 4.14 Cosa ha imparato l'LSTM

| LSTM, 5 giorni dall'apertura, 2012-2024 | Expanding | Rolling |
|-----------------------------------------|----------:|--------:|
| IC medio | 0,0615 | 0,0566 |
| t ingenuo (giorni indipendenti) | 18,2 | 17,7 |
| t di Newey-West (10 ritardi) | 9,0 | 8,9 |
| Autocorrelazione dell'IC giornaliero, ritardo 1 | 0,76 | 0,75 |
| Anni positivi | 13/13 | 13/13 |
| Correlazione di rango con: momentum, bassa volatilità, inversione a 5 g, inversione del giorno | 0,37 0,34 0,19 0,12 | 0,32 0,31 0,27 0,20 |
| IC che resta togliendo i 5 segnali semplici dalla previsione | 0,030 (t 6,6) | 0,028 (t 6,6) |
| Correlazione di rango della previsione con se stessa dopo 5 sedute | 0,63 | |

Per confronto, sugli stessi anni: momentum 0,048, bassa volatilità 0,048. La correlazione di rango
dopo 5 sedute è 0,97 per il momentum e 0,87 per la bassa volatilità ([P20](#p20)).

- L'IC dell'LSTM è reale: anche con l'errore corretto per la sovrapposizione il t è 9, e
  l'obiettivo sovrapposto dimezza il t ingenuo.
- Metà dell'IC è fatta di segnali noti che non richiedono una rete; l'altra metà (0,03) è un
  contributo proprio, statisticamente solido.
- La previsione cambia in fretta (0,63 dopo 5 sedute contro 0,97 del momentum): a ogni
  ribilanciamento di 5 sedute cambia il 53% dei primi 10 titoli, contro il 13% del momentum a 12
  mesi dei backtest, cioè circa 27 portafogli interi l'anno contro 6. Con 0,58% di costi per andata
  e ritorno sono circa 15,5% l'anno di costi contro 3,7% (sezione 8).
- La rete impara pochissimo: nei 25 fold la perdita di validazione migliore arriva alla prima o
  seconda epoca in 17 casi e migliora la prima epoca dello 0,29% (mediana). Il rapporto
  segnale/rumore è quello di un IC di 0,06: un R² trasversale dell'ordine di 0,4% (sezione 8).
- L'errore standard dell'IC medio di 3 anni (come nel tuning e nelle ablazioni) è circa 0,014;
  la deviazione dell'IC annuale è 0,021.

<!-- prova P20 -->
<a id="p20"></a>
<details>
<summary><b>Prova P20. Cosa ha imparato l'LSTM</b></summary>

**Metodo.** Previsione salvata (un prezzo) → rendimento previsto previsione / chiusura agg. − 1; realizzato `future_price(panel, 5, "from_open")` / chiusura agg. − 1; titoli acquistabili con previsione; IC giornaliero come in [P12](#p12). Expanding: i fold che partono dal primo giorno di training; rolling: gli altri più il primo anno, che è in comune. Correlazione di rango con un segnale: correlazione di rango tra previsione e segnale, media dei giorni. IC senza i segnali: ogni giorno (almeno 20 titoli) regressione dei ranghi della previsione sui ranghi dei 5 segnali con una costante, e IC dei residui. Persistenza: correlazione di rango tra il segnale di oggi e quello di 5 sedute prima. Primi 10 cambiati: ogni 5 sedute i 10 titoli con il segnale più alto, quota che non c'era al ribilanciamento prima. Errore standard dell'IC = IC / t di Newey-West; su 3 anni = quello × √(giorni / (3 × 252)). Training: dai file json dei fold, epoca migliore e guadagno della perdita di validazione migliore sulla prima epoca.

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

</details>
<!-- fine prova P20 -->

## 5. Confronto con la pipeline

Dove si vede nel codice ogni voce della colonna centrale: [sezione 8.3](#83-affermazioni-sul-codice).

| Proprietà dei dati | Come la tratta forest | Giudizio |
|--------------------|----------------------|----------|
| Prezzi $I(1)$, rendimenti stazionari in media | Ingressi e obiettivo in rendimenti logaritmici della chiusura aggiustata | Corretto |
| Dividendi e frazionamenti | Chiusura aggiustata, riscalata sull'ultimo giorno per non rivelare dividendi futuri; salti a picco e raggruppamenti non rettificati puliti | Corretto |
| Obiettivi sovrapposti | Distacco di 10 sedute tra training, validazione e test | Corretto per le sbirciate; mancano gli errori standard (lacuna 1) |
| Code pesanti | Huber con delta 1 (LSTM, GRU, NeuralProphet); t di Student in DeepAR; quantili nel TFT; IC per ranghi | Buono; la zona lineare della Huber riguarda il 19% dei campioni e l'1% fa ancora il 32% dei quadrati (lacuna 6) |
| Volatilità che cambia e ricorda | DeepAR scala ogni finestra per la sua deviazione; LSTM, GRU, TFT e NeuralProphet usano una scala globale (la scala per finestra non ha vinto le ablazioni degli incrementi 29 e 35) | Parziale: l'obiettivo non è riscalato per la volatilità attesa (lacuna 6) |
| Memoria lunga della volatilità | Finestre di 60-120 sedute; feature di volatilità a 20 sedute nel catalogo | Sufficiente per la volatilità |
| Effetto leva, asimmetria | Imparabile dalle reti dalla sequenza dei rendimenti | Sufficiente |
| Relazioni che cambiano | Riaddestramento annuale, expanding e rolling | Buono; expanding vince come previsto |
| Rotture e regimi | Filtro BOCPD gaussiano sul FTSE MIB, cambio atteso ogni 250 sedute | Discutibile: con code pesanti e GARCH un modello gaussiano a pezzi vede regimi dove c'è volatilità che si raggruppa (lacuna 10) |
| Dipendenza trasversale | Modello globale; strategia sulla classifica; rendimento relativo come feature | Parziale: obiettivo e perdita sul rendimento assoluto, misura sulla classifica (lacuna 2) |
| Eterogeneità tra titoli | Un modello per tutti, addestrato anche sui titoli non acquistabili | Lacuna 5 |
| Scala diversa tra titoli | Standardizzazione globale | Lacuna 6 |
| Notte e giorno | Ingressi di LSTM, GRU, TFT e DeepAR sulle chiusure (NeuralProphet legge anche salto all'apertura e parte di giorno); obiettivo dall'apertura di domani alla chiusura tra h; esecuzione all'apertura sia in acquisto sia in vendita | Disallineato (lacuna 4) |
| Perdita da volatilità | Obiettivo logaritmico, IC per ranghi, portafoglio a pesi uguali | Disallineamento sottile tra cosa si impara e cosa si incassa (lacuna 7) |
| Memoria del livello | Solo rendimenti; momentum 12 mesi nel catalogo, non adottato per l'LSTM | Lacuna 8 |
| Sopravvivenza | Solo titoli quotati oggi, accettato consapevolmente | Lacuna nota (lacuna 9) |
| Test multipli | Tuning su 3 anni di validazione; anni 2022-2024 riservati alla verifica; holdout sigillato | Buona l'architettura; il criterio di scelta è debole (lacuna 1) |

## 6. Lacune e proposte

Ordinate per quanto possono cambiare il risultato che conta, cioè una strategia che batta i
riferimenti dopo i costi. Per ognuna: cosa manca, perché conta, l'incremento proposto e se tocca
decisioni già confermate. Nessuna richiede reti addestrate nel cloud.

### Lacuna 1. Misurare con l'errore standard e scegliere con un test

**Cosa manca.** `forecast_metrics` riporta l'IC medio e la quota di giorni positivi, senza errore
standard. Gli IC giornalieri sono autocorrelati (0,76 al primo ritardo per l'LSTM) perché gli
obiettivi si sovrappongono: il t ingenuo è il doppio di quello vero ([P20](#p20)). Nel tuning e nelle ablazioni
una variante vince se supera il riferimento di più della deviazione tra i semi; ma i semi misurano
solo il caso dell'addestramento, non quello degli anni di validazione. L'errore standard di un IC
medio su 3 anni è circa 0,014. Per due varianti misurate sugli stessi giorni conta l'errore della
differenza, che dipende da quanto i loro IC giornalieri sono correlati: una differenza come 0,0764
contro 0,0710 (tuning dell'LSTM, `decisioni.md`, "Esito dell'LSTM") è significativa al 5% solo se
quella correlazione supera 0,98 circa (sezione 8), e non l'abbiamo mai misurata. Molte decisioni di
architettura, feature e iperparametri potrebbero essere state prese sul caso.

**Proposta (incremento piccolo, solo misure).** Aggiungere a `forecast_metrics` e al tuning l'errore
di Newey-West dell'IC (ritardi almeno pari all'orizzonte), il t, l'IC per anno; per confrontare due
varianti, il test di Diebold-Mariano sulla differenza degli IC giornalieri appaiati, sugli stessi
giorni. Contare le prove fatte su ogni periodo e riportare lo Sharpe deflazionato dei backtest.
Poi rileggere le decisioni passate con il nuovo metro. Tocca solo la riga "Metriche" (si aggiunge,
non si toglie).

### Lacuna 2. La perdita insegue il mercato, la misura guarda la classifica

**Cosa manca.** Le reti imparano il rendimento assoluto di ogni titolo; la strategia e l'IC usano
solo la classifica del giorno. Il 31% della varianza dell'obiettivo a 5 giorni è la media del
giorno, comune a tutti i titoli, che non cambia la classifica, ed è concentrata nelle crisi:
lì la perdita spende la capacità della rete ([P15](#p15)). Tolta la media del giorno, le dimensioni
effettive della matrice di correlazione passano da 4-17 a 23-50 ([P13](#p13)). Anche l'arresto anticipato guarda la perdita, non
l'IC.

**Proposta.** Un confronto con `compare_variant.py`: obiettivo meno la media del giorno (sui titoli
con un dato), oppure il suo rango trasformato in normale, come in Gu, Kelly e Xiu; con il nuovo
metro della lacuna 1. In alternativa, più leggera: arresto anticipato sull'IC di validazione.
**Tocca una decisione confermata** ("Obiettivo relativo al mercato: fuori", 4 dicembre 2026):
serve l'ok dell'utente per riaprirla.

### Lacuna 3. Il segnale è veloce, i costi sono alti

**Cosa manca.** La previsione dell'LSTM ha una correlazione di 0,63 con se stessa dopo 5 sedute;
il momentum 0,97. Metà dell'IC dell'LSTM è momentum, bassa volatilità e inversione; l'inversione
cambia ogni giorno e fa ruotare il portafoglio. Il confronto oggi è con la "previsione invariata",
non con i segnali semplici che una rete deve battere.

**Proposta.** (a) Un riferimento in più, senza reti: classifica per momentum, bassa volatilità e
salto all'apertura, combinati linearmente con pesi stimati sul training; IC e backtest accanto ai
modelli. (b) Misurare il decadimento dell'IC di ogni modello con l'orizzonte e la sua
persistenza, e portarli nella scelta del ribilanciamento (bande di tenuta, movimento parziale
verso il portafoglio ideale come in Gârleanu e Pedersen). La parte (b) è vicina all'incremento 31
(stop loss) e all'allocazione: da decidere dove metterla.

### Lacuna 4. Notte e giorno: obiettivo, ingressi ed esecuzione non sono allineati

**Cosa manca.** Il rendimento medio arriva tutto di notte. L'obiettivo dall'apertura salta la
prima notte; il backtest vende all'apertura dopo la fine dell'obiettivo e incassa una notte che
l'obiettivo non contiene. L'inversione del salto all'apertura (IC 0,016, t 7, positiva in 15 anni su 16) non
entra negli ingressi di LSTM e GRU, che leggono solo chiusure; il filtro rapido delle feature
dell'incremento 27 era misurato sull'obiettivo dalla chiusura, dove quel salto non conta (0,003)
([P12](#p12)).
Le aperture Yahoo dei titoli poco liquidi sono spesso uguali alla chiusura precedente.

**Proposta.** (a) Verificare su un campione le aperture e le chiusure Yahoo contro i prezzi d'asta
ufficiali di Borsa Italiana. (b) Allineare obiettivo ed esecuzione: obiettivo da apertura ad
apertura (il periodo che il backtest tiene davvero), oppure vendita alla chiusura. (c) Rifare il
filtro rapido delle feature con l'obiettivo dall'apertura, poi un'ablazione del gruppo "giorno"
(salto, escursione, rendimento di giorno) per LSTM e GRU. **(b) e (c) toccano decisioni
confermate**: "i modelli usano solo la chiusura" negli ingressi e l'esecuzione dell'incremento 4.
Si lega all'incremento 32 (modello del gap), già in roadmap.

### Lacuna 5. Il 47% dei campioni viene da titoli non acquistabili

**Cosa manca.** I modelli si addestrano su tutti i titoli. I titoli del terzile meno liquido
hanno un'altra microstruttura (autocorrelazione -0,045, 12,5% di giorni fermi, metà della varianza
di notte, t di Student con 3,2 gradi di libertà) e sono acquistabili il 2,5% dei giorni.
L'omogeneità delle dinamiche è rifiutata. La rete impara anche rimbalzi che non si possono
sfruttare.

**Proposta.** Confronto con `compare_variant.py`: training sui soli campioni acquistabili, oppure
con il controvalore come ingresso. **Tocca una decisione confermata** ("I modelli si addestrano su
tutti i titoli", incremento 3).

### Lacuna 6. Scala globale e obiettivo non riscalato

**Cosa manca.** Con la standardizzazione globale il 10% dei titoli più volatili pesa il 27% della
perdita, e i periodi agitati più di quelli calmi; l'1% dei campioni fa il 32% dei quadrati. Gli
ingressi riscalati per finestra non hanno vinto per l'LSTM, ma con il criterio debole della lacuna
1.

**Proposta.** Obiettivo diviso per la volatilità attesa del titolo (per esempio la deviazione dei
60 giorni prima, o un GARCH), con la previsione riportata in rendimento: la rete impara rendimenti
corretti per il rischio, che sono più omogenei tra titoli e periodi. Da provare insieme alla
lacuna 2 (scarto dalla media del giorno diviso per la volatilità). Tocca la riga confermata
"Normalizzazione" dell'LSTM.

### Lacuna 7. Rendimento logaritmico, ranghi e portafoglio a pesi uguali

**Cosa manca.** L'obiettivo logaritmico è la scelta giusta per la crescita nel tempo di una
singola posizione, ma un portafoglio a pesi uguali incassa la media semplice dei titoli. Tra il
quintile più calmo e il più volatile circa il 40% della distanza in logaritmo è perdita da
volatilità. L'IC non vede la differenza.

**Proposta.** Solo misura, dentro l'incremento della lacuna 1: rendimento semplice medio per decile
di previsione accanto all'IC (la taratura per decili dell'incremento 30 lo fa già per
l'allocazione). Si decide dopo se cambiare obiettivo.

### Lacuna 8. Memoria del livello e finestra corta

**Cosa manca.** Il momentum a 12 mesi è tra i segnali più forti e stabili (IC 0,046), ma la finestra
dell'LSTM è di 120 sedute e il momentum come feature non ha vinto l'ablazione, misurata
sull'obiettivo dalla chiusura e con il criterio della lacuna 1. Le differenze frazionarie
conservano la memoria del prezzo (d ≈ 0,15, correlazione 0,97) restando stazionarie per l'ADF.

**Proposta.** Ripetere l'ablazione del gruppo "prezzo" (volatilità e momentum) con il nuovo
obiettivo e il nuovo metro. Le differenze frazionarie come feature: bassa priorità, perché per la
classifica il momentum porta già quella memoria.

### Lacuna 9. Sopravvivenza

**Cosa manca.** Nel 2007 tutti i 110-121 titoli del panel sono sopravvissuti fino al 2024. Sul
rendimento medio l'effetto sembra contenuto (7,1% l'anno contro 6,3% dell'ETF dal 2010), ma i
titoli usciti erano probabilmente volatili e in perdita: mancano proprio dove momentum e bassa
volatilità fanno la differenza, e la direzione dell'errore sugli IC non si conosce.

**Proposta.** Cercare l'elenco dei titoli usciti da Euronext Milan dal 2007 (archivi di Borsa
Italiana) e i loro prezzi, anche solo per stimare l'effetto. **Tocca una decisione confermata**
("Solo quelli quotati oggi").

### Lacuna 10. Ipotesi del filtro BOCPD

**Cosa manca.** Il BOCPD assume rendimenti gaussiani indipendenti dentro ogni regime e si aspetta
un cambio all'anno; i dati hanno code con indice 3 e volatilità che si raggruppa con poche rotture
nette (da 1 a 6 in 18 anni sul FTSE MIB).

**Proposta.** Se il filtro torna in uso: verosimiglianza t di Student, oppure BOCPD sui rendimenti
standardizzati da un GARCH, e un tasso di cambio più basso. Bassa priorità finché nessuna strategia
lo usa.

### Ordine suggerito

1. Lacuna 1 (misure e test): piccola, senza reti, e serve a giudicare tutte le altre.
2. Lacuna 3a (riferimento con i segnali semplici) e lacuna 4a (verifica delle aperture): senza
   reti.
3. Lacune 2, 6 e 5 sull'LSTM, una variante alla volta con `compare_variant.py` sul Mac, dopo le
   decisioni dell'utente sulle righe confermate che toccano.
4. Lacune 4b-c e 8, poi la 3b con la strategia.
5. Lacune 9 e 10 quando servono.

## 7. Fonti

Rassegne e manuali:

- R. Cont (2001), *Empirical properties of asset returns: stylized facts and statistical issues*,
  Quantitative Finance 1(2), 223-236. [RePEc](https://ideas.repec.org/a/taf/quantf/v1y2001i2p223-236.html)
- J. Y. Campbell, A. W. Lo, A. C. MacKinlay (1997), *The Econometrics of Financial Markets*,
  Princeton University Press.
- J. D. Hamilton (1994), *Time Series Analysis*, Princeton University Press.
- R. S. Tsay (2010), *Analysis of Financial Time Series*, 3ª ed., Wiley.
- M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, capitoli 5
  (differenze frazionarie) e 7 (validazione con purging ed embargo).
  [Cap. 5](https://www.oreilly.com/library/view/advances-in-financial/9781119482086/c05.xhtml)

Stazionarietà, radici unitarie, memoria lunga:

- D. A. Dickey, W. A. Fuller (1979), JASA 74; P. C. B. Phillips, P. Perron (1988), Biometrika 75;
  D. Kwiatkowski, P. C. B. Phillips, P. Schmidt, Y. Shin (1992), Journal of Econometrics 54.
- D. Lee, P. Schmidt (1996), *On the power of the KPSS test of stationarity against
  fractionally-integrated alternatives*, Journal of Econometrics 73, 285-302.
  [RePEc](https://ideas.repec.org/a/eee/econom/v73y1996i1p285-302.html)
- C. W. J. Granger, P. Newbold (1974), *Spurious regressions in econometrics*, Journal of
  Econometrics 2; P. C. B. Phillips (1986), Journal of Econometrics 33.
- C. R. Nelson, H. Kang (1981), *Spurious periodicity in inappropriately detrended time series*,
  Econometrica 49.
- P. Perron (1989), Econometrica 57; E. Zivot, D. W. K. Andrews (1992), JBES 10.
- R. F. Engle, C. W. J. Granger (1987), *Co-integration and error correction*, Econometrica 55.
- J. Geweke, S. Porter-Hudak (1983), Journal of Time Series Analysis 4; A. W. Lo (1991),
  *Long-term memory in stock market prices*, Econometrica 59.
- Z. Ding, C. W. J. Granger, R. F. Engle (1993), *A long memory property of stock market returns
  and a new model*, Journal of Empirical Finance 1.

Dipendenza, volatilità, code:

- A. W. Lo, A. C. MacKinlay (1988), *Stock market prices do not follow random walks*, RFS 1;
  (1990), *When are contrarian profits due to stock market overreaction?*, RFS 3.
- R. Roll (1984), *A simple implicit measure of the effective bid-ask spread*, Journal of Finance 39.
- I. N. Lobato, J. C. Nankervis, N. E. Savin (2001), *Testing for autocorrelation using a modified
  Box-Pierce Q test*, International Economic Review 42, 187-205.
  [RePEc](https://ideas.repec.org/a/ier/iecrev/v42y2001i1p187-205.html)
- R. F. Engle (1982), Econometrica 50; T. Bollerslev (1986), Journal of Econometrics 31; (1987),
  RESTAT 69; L. R. Glosten, R. Jagannathan, D. E. Runkle (1993), Journal of Finance 48; F. Black
  (1976), *Studies of stock price volatility changes*; D. B. Nelson (1990), Econometric Theory 6.
- B. Mandelbrot (1963), *The variation of certain speculative prices*, Journal of Business 36.
- P. Gopikrishnan e altri (1999), Physical Review E 60; X. Gabaix e altri (2003), Nature 423.
- B. M. Hill (1975), Annals of Statistics 3; A. Clauset, C. R. Shalizi, M. E. J. Newman (2009),
  SIAM Review 51; P. J. Huber (1964), Annals of Mathematical Statistics 35.

Rotture, regimi, finestre:

- C. Inclán, G. C. Tiao (1994), JASA 89; A. Sansó, V. Aragó, J. L. Carrion (2004), *Testing for
  changes in the unconditional variance of financial time series*, Revista de Economía Financiera
  4. [Working paper](https://econpapers.repec.org/paper/ubideawps/5.htm)
- J. Bai, P. Perron (1998), Econometrica 66; J. D. Hamilton (1989), Econometrica 57; R. P. Adams,
  D. J. C. MacKay (2007), *Bayesian online changepoint detection*, arXiv:0710.3742.
- F. X. Diebold, A. Inoue (2001), *Long memory and regime switching*, Journal of Econometrics 105.
  [NBER](https://nber.org/papers/t0264)
- M. H. Pesaran, A. Timmermann (2007), *Selection of estimation window in the presence of
  breaks*, Journal of Econometrics 137. [PDF](https://rady.ucsd.edu/_files/faculty-research/timmermann/estimation-window.pdf)
- J. Gama e altri (2014), *A survey on concept drift adaptation*, ACM Computing Surveys 46.

Ergodicità:

- O. Peters (2019), *The ergodicity problem in economics*, Nature Physics 15.
  [Nature](https://www.nature.com/articles/s41567-019-0732-0)
- J. L. Kelly (1956), *A new interpretation of information rate*, Bell System Technical Journal 35.

Prevedibilità, segnali, costi:

- I. Welch, A. Goyal (2008), RFS 21; J. Y. Campbell, S. B. Thompson (2008), RFS 21; R. F. Stambaugh
  (1999), Journal of Financial Economics 54.
- R. C. Grinold (1989), *The fundamental law of active management*, Journal of Portfolio
  Management 15; R. C. Grinold, R. N. Kahn (2000), *Active Portfolio Management*, McGraw-Hill.
- N. Gârleanu, L. H. Pedersen (2013), *Dynamic trading with predictable returns and transaction
  costs*, Journal of Finance 68. [NBER](https://www.nber.org/papers/w15205)
- N. Jegadeesh, S. Titman (1993), Journal of Finance 48; K. Daniel, T. J. Moskowitz (2016),
  *Momentum crashes*, JFE 122; N. Jegadeesh (1990), Journal of Finance 45; B. N. Lehmann (1990),
  QJE 105.
- A. Ang, R. J. Hodrick, Y. Xing, X. Zhang (2006), Journal of Finance 61; A. Frazzini, L. H.
  Pedersen (2014), *Betting against beta*, JFE 111.
- M. Cliff, M. J. Cooper, H. Gulen (2008), *Return differences between trading and non-trading
  hours: like night and day*, working paper. [Repository](https://dspace.lafayette.edu/handle/10385/1012)
- D. Lou, C. Polk, S. Skouras (2019), *A tug of war: overnight versus intraday expected returns*,
  JFE 134. [PDF](https://personal.lse.ac.uk/polk/research/TugOfWar.pdf)
- N. Boyarchenko, L. C. Larsen, P. Whelan (2023), *The overnight drift*, RFS 36.
  [Staff report](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr917.pdf)

Parte trasversale:

- M. H. Pesaran (2004), *General diagnostic tests for cross section dependence in panels*, IZA DP
  1240 [IZA](https://www.iza.org/publications/dp/1240); (2015), Econometric Reviews 34; (2007),
  *A simple panel unit root test in the presence of cross-section dependence*, JAE 22.
- A. Levin, C.-F. Lin, C.-S. J. Chu (2002), Journal of Econometrics 108; K. S. Im, M. H. Pesaran,
  Y. Shin (2003), Journal of Econometrics 115; M. H. Pesaran, R. Smith (1995), Journal of
  Econometrics 68.
- F. Longin, B. Solnik (2001), Journal of Finance 56; A. Ang, J. Chen (2002), JFE 63; K. J. Forbes,
  R. Rigobon (2002), Journal of Finance 57; R. F. Engle (2002), JBES 20.
- V. A. Marchenko, L. A. Pastur (1967), *Distribution of eigenvalues for some sets of random
  matrices*, Mathematics of the USSR-Sbornik 1, 457-483.
- L. Laloux, P. Cizeau, J.-P. Bouchaud, M. Potters (1999), *Noise dressing of financial
  correlation matrices*, Physical Review Letters 83. [arXiv](https://arxiv.org/abs/cond-mat/9810255)
- M. Kritzman, Y. Li, S. Page, R. Rigobon (2011), *Principal components as a measure of systemic
  risk*, Journal of Portfolio Management 37.
- S. Gu, B. Kelly, D. Xiu (2020), *Empirical asset pricing via machine learning*, RFS 33.
  [NBER](https://nber.org/papers/w25398)
- S. J. Brown, W. Goetzmann, R. G. Ibbotson, S. A. Ross (1992), *Survivorship bias in performance
  studies*, RFS 5; T. Shumway (1997), *The delisting bias in CRSP data*, Journal of Finance 52.

Inferenza e test multipli:

- L. P. Hansen, R. J. Hodrick (1980), JPE 88; W. K. Newey, K. D. West (1987), Econometrica 55.
- F. X. Diebold, R. S. Mariano (1995), JBES 13; H. White (2000), Econometrica 68; P. R. Hansen
  (2005), JBES 23.
- C. R. Harvey, Y. Liu, H. Zhu (2016), *...and the cross-section of expected returns*, RFS 29.
  [NBER](https://nber.org/papers/w20592)
- D. H. Bailey, M. López de Prado (2014), *The deflated Sharpe ratio*, Journal of Portfolio
  Management 40. [SSRN](https://papers.ssrn.com/abstract=2460551)
- C. Bergmeir, R. J. Hyndman, B. Koo (2018), *A note on the validity of cross-validation for
  evaluating autoregressive time series prediction*, CSDA 120.

## 8. Prove delle formule e delle affermazioni sul codice

I numeri sono provati nei riquadri "Prova" in fondo a ogni sezione del capitolo 4, che lo script
rigenera dai dati. Qui restano le formule usate nel testo e le affermazioni su come funziona
forest.

### 8.1 Formule

- **Rapporto di varianza (3.5).** $\mathrm{Var}(r_t+\dots+r_{t-q+1}) = q\gamma_0 +
  2\sum_{k=1}^{q-1}(q-k)\gamma_k$; dividendo per $q\gamma_0$ si ottiene
  $VR(q)=1+2\sum_{k=1}^{q-1}(1-k/q)\rho_k$.
- **Emivita di uno shock di volatilità (3.6, 4.5).** Nel GARCH(1,1) la previsione della varianza
  torna verso il livello di lungo periodo $\bar\sigma^2$ come
  $E_t[\sigma^2_{t+h}]-\bar\sigma^2=(\alpha+\beta)^{h}(\sigma^2_{t}-\bar\sigma^2)$: la distanza si
  dimezza quando $(\alpha+\beta)^h=0{,}5$, cioè $h=\ln 0{,}5/\ln(\alpha+\beta)$. Nel GJR il termine
  $\gamma\varepsilon^2\mathbf 1[\varepsilon<0]$ vale in media $\gamma\sigma^2/2$ se le innovazioni
  sono simmetriche, da cui la persistenza $\alpha+\beta+\gamma/2$.
- **Perdita da volatilità (3.9, 4.12).** Sviluppando al secondo ordine
  $\ln(1+R)\approx R-R^2/2$, quindi $E[\ln(1+R)]\approx\mu-(\sigma^2+\mu^2)/2\approx\mu-\sigma^2/2$
  per rendimenti piccoli. Controllo sui dati: per il titolo mediano la media semplice (8,3%) meno
  la crescita logaritmica (2,6%) fa 5,7 punti, e $\sigma^2/2$ con la volatilità mediana del 35,4% fa
  6,3 punti: stesso ordine (sono mediane di grandezze diverse, non devono coincidere).
- **Errore standard della media di un titolo (4.3).** Con rendimenti annui di deviazione
  $\sigma$ e non correlati, la media di $n$ anni ha errore $\sigma/\sqrt n$: $35{,}4\%/\sqrt5\approx
  15{,}8\%$.
- **Scommesse indipendenti (3.10, 4.10).** Un portafoglio a pesi uguali di $N$ titoli con la stessa
  varianza $\sigma^2$ e la stessa correlazione $\rho$ ha varianza
  $\sigma^2(1+(N-1)\rho)/N$; $N_{\text{eff}}$ titoli indipendenti darebbero $\sigma^2/N_{\text{eff}}$,
  quindi $N_{\text{eff}}=N/(1+(N-1)\rho)$. Tolta la media del giorno la somma dei rendimenti del
  giorno è zero, quindi anche la varianza del portafoglio a pesi uguali: $1+(N-1)\bar\rho=0$, cioè
  $\bar\rho=-1/(N-1)$, e la formula divide per zero. Per questo con la media tolta si usa il numero
  effettivo di dimensioni $N^2/\sum_i\lambda_i^2$: per una matrice di correlazione $\sum\lambda_i=N$,
  e se $k$ autovalori valgono $N/k$ e gli altri zero il rapporto vale esattamente $k$. Per $N$ serie
  indipendenti su $T$ giorni il secondo momento degli autovalori di Marchenko-Pastur è $1+N/T$,
  quindi il rapporto vale circa $N/(1+N/T)$: è la colonna "dimensioni del rumore" di [P13](#p13).
- **Bordo di Marchenko-Pastur (3.11).** Per $N$ serie indipendenti su $T$ giorni, con $N/T$ fisso,
  gli autovalori della matrice di correlazione del campione cadono tra $(1\pm\sqrt{N/T})^2$
  (Marchenko e Pastur, 1967): gli autovalori sopra il bordo superiore sono struttura.
- **Errore di Newey-West (3.12).** Varianza di lungo periodo
  $\hat S=\hat\gamma_0+2\sum_{k=1}^{L}(1-k/(L+1))\hat\gamma_k$ e $t=\bar x/\sqrt{\hat S/n}$. Un
  obiettivo a 5 giorni calcolato ogni giorno condivide 4 giorni con i 4 successivi, quindi gli IC
  giornalieri sono correlati almeno fino al ritardo 4; usiamo $L=10$, il doppio dell'orizzonte.
- **Dal t ingenuo a quello corretto (4.14).** Se l'IC giornaliero avesse un'autocorrelazione
  geometrica $\rho^k$, la varianza di lungo periodo sarebbe $\gamma_0(1+\rho)/(1-\rho)$: con
  $\rho=0{,}76$ il t ingenuo andrebbe diviso per $\sqrt{7{,}3}\approx2{,}7$. Newey-West con 10
  ritardi lo divide per 2,0 (18,2 contro 9,0): l'autocorrelazione vera cala più in fretta di una
  geometrica dopo il ritardo 4.
- **Errore dell'IC su 3 anni (4.14, lacuna 1).** Con la stessa varianza di lungo periodo l'errore
  scala con $1/\sqrt{\text{giorni}}$: $0{,}0068\times\sqrt{3.290/(3\times252)}=0{,}0068\times2{,}09
  \approx0{,}014$. L'ipotesi è che gli IC giornalieri del tuning si comportino come quelli dell'LSTM
  nel test.
- **Confronto di due varianti sugli stessi giorni (lacuna 1).** Se due IC medi hanno entrambi
  errore $s$ e i loro IC giornalieri hanno correlazione $\rho$, la differenza ha errore
  $s\sqrt{2(1-\rho)}$. Con $s=0{,}014$ la differenza $0{,}0764-0{,}0710=0{,}0054$ supera $1{,}96$
  errori solo se $\sqrt{2(1-\rho)}<0{,}0054/(1{,}96\times0{,}0143)=0{,}193$, cioè $\rho>0{,}981$.
- **Correlazione significativa tra anni consecutivi (4.13).** Per $n$ coppie
  $t=r\sqrt{n-2}/\sqrt{1-r^2}$, quindi la soglia è $r=t/\sqrt{t^2+n-2}$; con 15 coppie e
  $t_{0{,}975;13}=2{,}16$ vale 0,51.
- **IC e R² (4.14).** Se previsione e rendimento sono, dopo la trasformazione in ranghi, normali
  congiunte con correlazione IC, la previsione lineare migliore spiega $IC^2$ della varianza
  trasversale: $0{,}0615^2\approx0{,}0038$, lo 0,4%.
- **Costi di un'andata e ritorno (4.14).** Commissione 0,19% in acquisto e 0,19% in vendita, più la
  Tobin tax dello 0,2% sugli acquisti (`backtest.costs` in `configs/default.yaml`): 0,58%. Vale per
  ordini tra 789 € (sotto pesa il minimo di 1,5 €) e 9.474 € (sopra il massimo di 18 €).
  Sostituire una quota $s$ del portafoglio vuol dire vendere e comprare $s$ del capitale, quindi i
  costi annui sono circa $s\times(252/5)\times0{,}58\%$: $0{,}531\times50{,}4\times0{,}58\%\approx
  15{,}5\%$ per l'LSTM, $0{,}128\times50{,}4\times0{,}58\%\approx3{,}7\%$ per il momentum.
- **Cambi attesi dal BOCPD (4.7).** Con tasso di cambio costante $H=1/250$ la durata di un regime è
  geometrica con media 250 sedute, e su $T$ sedute i cambi attesi sono $TH$: $4.585/250\approx18$.
- **Test κ₂ (3.8, 4.7).** Con $C_k=\sum_{t\le k}\varepsilon_t^2$,
  $G_k=(C_k-\tfrac kT C_T)/\sqrt T$ e $\hat\omega$ la varianza di lungo periodo dei quadrati
  (Bartlett, $4(T/100)^{1/4}$ ritardi), $\kappa_2=\max_k|G_k|/\sqrt{\hat\omega}$; senza rotture tende
  al massimo in valore assoluto di un ponte browniano, che al 5% vale 1,358. Le prove usano 1,405,
  più prudente, e riportano anche il risultato con 1,358 ([P9](#p9)).
- **Omogeneità delle autocorrelazioni (4.4).** Se tutti i titoli avessero la stessa $\rho_1$,
  $\hat\rho_{1,i}\approx N(\rho_1,1/n_i)$, e con titoli indipendenti
  $Q=\sum_i n_i(\hat\rho_{1,i}-\bar\rho)^2\sim\chi^2_{N-1}$. I titoli non sono indipendenti, ma
  $Q=2.722$ contro una media attesa di 175 lascia un margine enorme.
- **Quota del mercato (4.10).** Su un insieme di coppie titolo-giorno,
  $\sum_{i,t}(y_{it}-\bar y)^2=\sum_t n_t(\bar y_t-\bar y)^2+\sum_{i,t}(y_{it}-\bar y_t)^2$: la prima
  parte è uguale per tutti i titoli di un giorno, quindi non cambia la classifica.
- **Stimatori di coda e di memoria (4.6, 4.5).** Hill: $\hat\alpha=\big[\frac1k\sum_{i=1}^{k}
  \ln(X_{(i)}/X_{(k+1)})\big]^{-1}$ sulle $k$ osservazioni più grandi. GPH: regressione di
  $\ln I(\lambda_j)$ su $\ln(4\sin^2(\lambda_j/2))$ per le prime $\sqrt n$ frequenze di Fourier,
  $\hat d$ = meno la pendenza. Entrambi provati su dati simulati in `tests/test_series_checks.py`.

### 8.2 Ipotesi delle prove

- Le stime per titolo (GARCH, Hill, GPH, FFD) usano tutta la storia di ogni titolo, anche i giorni
  non acquistabili: descrivono le serie, non la strategia.
- I segnali, la notte e il giorno, la parte trasversale e l'IC usano solo titoli acquistabili, e
  dal 2009 i segnali, la dispersione e le correlazioni condizionate: prima quasi nessun titolo è
  acquistabile (nel 2008 in media 5 al giorno).
- I test con molti titoli (quote che rifiutano) non sono indipendenti tra loro: le quote
  descrivono, non sono test congiunti.

### 8.3 Affermazioni sul codice

| Affermazione (sezione 5 e lacune) | Dove si vede |
|-----------------------------------|--------------|
| Ingressi in rendimenti logaritmici della chiusura aggiustata | `log_returns` in [sequences.py](../src/forest/models/sequences.py), letto da `RecurrentForecaster._channels` in [recurrent.py](../src/forest/models/recurrent.py) |
| Obiettivo dall'apertura di domani alla chiusura tra h | `future_price` in [panel.py](../src/forest/backtest/panel.py), via `log_targets`; `target.kind: from_open` in [default.yaml](../configs/default.yaml) |
| Chiusura aggiustata riscalata sull'ultimo giorno; picchi e raggruppamenti non rettificati puliti | `rescale_adj_close`, `remove_spikes`, `truncate_unadjusted_splits` in [cleaning.py](../src/forest/data/cleaning.py) |
| Distacco di 10 sedute tra training, validazione e test | `make_folds` in [folds.py](../src/forest/backtest/folds.py); `walk_forward.gap_days: 10` |
| Riaddestramento annuale, finestre expanding (dal 2007) e rolling (5 anni) | `make_folds`; `backtest.windows` e `retrain_every: yearly` |
| Huber con delta 1 su LSTM, GRU e NeuralProphet | `LOSSES` in recurrent.py e in [neural_prophet.py](../src/forest/models/neural_prophet.py): `HuberLoss` di PyTorch, delta predefinito 1, sui valori standardizzati; `loss: huber` |
| DeepAR con t di Student e scala per finestra | `StudentTDistributionLoss` e `EncoderNormalizer(method="standard", center=False)` in [deepar.py](../src/forest/models/deepar.py); `distribution: student_t` |
| TFT a quantili | `QuantileLoss` in [tft.py](../src/forest/models/tft.py); `quantiles: [0.1, 0.5, 0.9]` |
| Scala globale per LSTM, GRU e TFT | `Scaler.fit` in sequences.py (una media e una deviazione per canale e per l'obiettivo, su tutti i campioni di training); `input_scale: global` |
| Finestre di 60-120 sedute | `lookback_days` dei modelli in default.yaml: 120 LSTM e DeepAR, 60 GRU, TFT e NeuralProphet |
| Volatilità a 20 sedute e momentum a 12 mesi nel catalogo; LSTM e GRU usano solo il rendimento relativo | `GROUPS` e `feature` in [features.py](../src/forest/features.py); `features.volatility_days`, `momentum_days`; `features: [relative_return]` di LSTM e GRU |
| NeuralProphet legge anche salto, escursione e parte di giorno; DeepAR il rendimento dell'indice | `features` di `neuralprophet` e `deepar` in default.yaml |
| Training su tutti i titoli, anche non acquistabili | `RecurrentForecaster._samples` e `sample_positions` in sequences.py: ogni titolo con finestra e obiettivo completi, nessun filtro `tradable` |
| Acquistabile = prezzo valido, controvalore mediano passato sopra la soglia, 504 sedute di storia | `add_eligibility` in cleaning.py; `eligibility` in default.yaml |
| Arresto anticipato sulla perdita di validazione | `RecurrentForecaster.fit`: tiene l'epoca con la `val_loss` più bassa e si ferma dopo `patience` epoche senza miglioramenti |
| Esecuzione all'apertura in acquisto e in vendita | docstring e `simulate` in [portfolio.py](../src/forest/backtest/portfolio.py); `execution: next_open` |
| `forecast_metrics` senza errore standard dell'IC | `forecast_metrics` in [metrics.py](../src/forest/backtest/metrics.py): IC medio, giorni e quota di giorni positivi |
| Una variante vince se supera il riferimento di più della deviazione tra i semi | [variants.py](../src/forest/variants.py), confronto con `ic_dev_std`; il tuning in [tuning.py](../src/forest/tuning.py) ordina per IC medio sui semi |
| Filtro BOCPD gaussiano sul FTSE MIB, un cambio atteso ogni 250 sedute | [bocpd.py](../src/forest/regime/bocpd.py): rendimenti normali con media e varianza ignote (prior normale-gamma inversa) e tasso di cambio costante; `regime_filter.series: ftse_mib`, `expected_run_days: 250` |
| Solo titoli quotati oggi | `fetch_universe` in [universe.py](../src/forest/data/universe.py) (elenco attuale di Euronext Milan); riga "Solo quelli quotati oggi" in [decisioni.md](decisioni.md) |

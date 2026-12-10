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
  sono così pesanti che il quarto momento probabilmente non esiste (indice di coda intorno a 3).
- La varianza cambia continuamente, ma per lo più come un processo stazionario a memoria lunga e
  non per rotture nette: il test robusto trova una sola rottura nel FTSE MIB, nel luglio 2016.
- Le relazioni che servono a prevedere cambiano: gli IC dei segnali semplici cambiano segno da un
  anno all'altro e la loro media di un anno non prevede quella dell'anno dopo.
- Tutto il rendimento medio dei titoli arriva di notte (+0,125% a seduta) e di giorno si perde
  (-0,117%), ogni anno dal 2009, anche sull'ETF del FTSE MIB.
- I titoli si muovono insieme: tra il 22% e il 47% della varianza giornaliera è un solo fattore, e
  la correlazione media raddoppia nelle crisi. Tolta la media del giorno, restano centinaia di
  scommesse indipendenti invece di 2-5.
- L'IC dell'LSTM (0,062) è statisticamente solido anche con l'errore corretto per la
  sovrapposizione (t di Newey-West 9), ma metà viene da momentum, bassa volatilità e inversione
  di breve, segnali che non richiedono una rete; la previsione cambia in fretta (correlazione
  0,63 dopo 5 sedute contro 0,97 del momentum), e per questo ruota troppo per i costi.

**Le lacune più importanti** (sezione 6): misuriamo senza errore standard e scegliamo con un
criterio che non distingue il segnale dal caso; la perdita insegue il movimento comune del
mercato mentre la misura e la strategia guardano solo la classifica; il segnale è veloce e i
costi sono alti; obiettivo, ingressi ed esecuzione non sono allineati su notte e giorno; il 47%
dei campioni di training viene da titoli non acquistabili, con un'altra microstruttura.

## 2. Dati e metodo delle verifiche

- **Dati.** `data/processed/dev.parquet` del Mac dell'utente, letto il 10 dicembre 2026: 198
  titoli, dal 1° dicembre 2006 al 18 dicembre 2024 (ultimo giorno di sviluppo). L'holdout non è
  stato letto. Per i test titolo per titolo servono almeno 1.000 rendimenti: restano 176 titoli,
  con una mediana di 4.584 sedute.
- **Previsioni.** Quelle già salvate dell'LSTM con l'obiettivo dall'apertura, orizzonte 5,
  finestre expanding e rolling, 2012-2024 (`artifacts/models_from_open/lstm/`). Nessuna rete è
  stata addestrata.
- **Rendimenti.** Logaritmici della chiusura aggiustata; notte = log(apertura aggiustata /
  chiusura aggiustata del giorno prima); giorno = log(chiusura / apertura); obiettivo come in
  `forest.backtest.panel.future_price` con `from_open`.
- **Soglia.** Test al 5%. "Acquistabili" sono i titoli con `tradable` vero quel giorno.
- **Strumenti.** statsmodels 0.15 e arch 9.0. Gli script e i risultati grezzi sono nei file del
  progetto, cartella `forest/serie-storiche/`; non entrano nel repository perché questo incremento
  non cambia il codice.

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
110-120 titoli che sono sopravvissuti tutti fino al 2024. Il FTSE MIB (indice di prezzo) è sceso
dell'1,1% l'anno nel 2007-2024; l'ETF CSMIB, che include i dividendi e i titoli usciti, ha reso il
6,3% l'anno da marzo 2010; i nostri titoli acquistabili a pesi uguali, sullo stesso periodo e con
i dividendi, il 7,1%.

### 4.2 Prezzi: radice unitaria

| Test, 176 titoli | Quota che rifiuta al 5% |
|------------------|-------------------------|
| ADF sul log-prezzo, costante e trend (nulla: radice unitaria) | 8% |
| KPSS sul log-prezzo, attorno al trend (nulla: stazionario) | 100% |
| Zivot-Andrews su FTSE MIB e indice a pesi uguali (con una rottura) | non rifiuta (p 0,58 e 0,50) |

I log-prezzi sono $I(1)$, anche ammettendo una rottura: nessun trend deterministico da togliere.
L'8% di rifiuti dell'ADF è vicino al 5% atteso per caso.

### 4.3 Rendimenti: stazionarietà in media e in varianza

| Test, 176 titoli | Quota che rifiuta al 5% |
|------------------|-------------------------|
| ADF sui rendimenti | 100% |
| KPSS sui rendimenti (stazionari in media) | 8,5% |
| KPSS sui quadrati dei rendimenti | 56% |
| KPSS su log\|r\| | 75% |

I rendimenti sono stazionari in media. La loro scala no, o almeno non come un processo a memoria
corta: il KPSS rifiuta sui quadrati e sui valori assoluti, ma il KPSS rifiuta anche in presenza
di memoria lunga stazionaria, quindi da solo non distingue (sezione 4.7).

La media, poi, è quasi invisibile: il titolo mediano ha una volatilità del 35% l'anno e un
rendimento logaritmico medio del 2,6% l'anno. Con 5 anni di dati l'errore standard della media
annua di un titolo è circa $35\%/\sqrt5 \approx 16\%$: la media del singolo titolo non si stima.
Per questo servono modelli globali e confronti tra titoli, non previsioni del livello.

### 4.4 Dipendenza lineare

| Misura | Valore |
|--------|--------|
| Autocorrelazione al ritardo 1, titolo mediano | -0,016 |
| Titoli con autocorrelazione al ritardo 1 significativa | 36% negativa, 21% positiva |
| Ljung-Box (10 ritardi) che rifiuta (non robusto all'eteroschedasticità: sovrastima) | 66% dei titoli |
| Rapporto di varianza a 5 giorni che rifiuta (robusto) | 28% dei titoli, mediana 0,99 |
| FTSE MIB: VR a 2, 5, 10, 20 giorni | 0,97 0,96 0,94 0,96, nessuno significativo |
| Indice a pesi uguali: VR a 2, 5, 10, 20 giorni | 1,08 1,23 1,31 1,41, tutti con p < 0,001 |
| Grandi (ieri) contro piccoli (oggi), correlazione | 0,10; il contrario 0,03 |

Il FTSE MIB (titoli grandi) è una passeggiata aleatoria; la media a pesi uguali dei nostri titoli
no: ha autocorrelazione positiva (0,08 e 0,07 ai primi due ritardi) perché i titoli piccoli
seguono i grandi con un giorno di ritardo. È la firma degli scambi non sincroni di Lo e MacKinlay
(1990), non un trend da sfruttare.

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
libertà, p ≈ 0).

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
| Emivita di uno shock (titoli con persistenza < 1) | 26 sedute | 14-49 (quartili) |
| Titoli con persistenza ≥ 0,99 | 35% | |
| Gradi di libertà della t di Student | 4,2 | 3,0-5,7 |
| d di GPH su \|r\| (memoria lunga) | 0,31 | 0,17-0,45 |
| d di GPH su r | -0,01 | -0,14-0,11 |
| ARCH-LM sui residui standardizzati del GARCH che rifiuta | 10% dei titoli | |

La volatilità è la parte prevedibile: si raggruppa, ricorda per mesi (memoria lunga con $d\approx
0{,}3$, autocorrelazione dei valori assoluti ancora 0,03 dopo 120 sedute) e sale dopo i ribassi.
Sul FTSE MIB l'effetto leva è tutto: α = 0, γ = 0,15, β = 0,90; la correlazione tra il rendimento
di oggi e la somma dei valori assoluti dei 5 giorni dopo è -0,18. Un GARCH(1,1) con t di Student
toglie quasi tutto il raggruppamento (l'ARCH-LM sui residui rifiuta solo nel 10% dei titoli).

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
70%; il 19% dei campioni cade oltre 1 deviazione, nella zona lineare della Huber con delta 1.

### 4.7 Varianza: rotture o memoria lunga?

| | FTSE MIB | Media a pesi uguali |
|-|----------|--------------------|
| Rotture della varianza, test κ₂ robusto (segmenti di almeno 60 sedute) | una, il 12 luglio 2016: volatilità 28% prima, 20% dopo | nessuna |
| Volatilità mediana dei titoli per anno | da 0,27 (2017, 2019) a 0,48 (2008) e 0,45 (2020) | |

La volatilità cambia molto da un anno all'altro, ma il test robusto alle code e al GARCH vede
quei cambi come oscillazioni di un processo stazionario a memoria lunga, non come rotture della
varianza incondizionata (a parte la discesa del FTSE MIB dopo il 2016). Coerente con Diebold e
Inoue: non si può dire con certezza quale delle due descrizioni sia vera, ma per i modelli conta
che la scala dei rendimenti cambi di quasi due volte tra un regime e l'altro, e che il cambio
duri mesi.

Con un tasso di cambio di 1/250 il BOCPD dell'incremento 10 si aspetta in media un cambio di
regime all'anno, circa 18 in 18 anni, su una serie in cui il test robusto ne trova uno solo.

### 4.8 Memoria e differenze frazionarie

Il $d$ minimo che rende stazionario il log-prezzo per l'ADF (FFD, soglia dei pesi $10^{-4}$) è
0,15 per il titolo mediano (da 0 a 0,35), e la serie così ottenuta ha correlazione 0,97 con il
log-prezzo. I rendimenti ($d=1$) buttano quasi tutta questa memoria. Per una classifica tra titoli
la memoria lunga del prezzo arriva comunque nelle feature di tipo momentum; ma la finestra
dell'LSTM (120 sedute) non copre i 12 mesi del momentum classico.

### 4.9 Notte e giorno

![Rendimento cumulato di notte e di giorno](serie-storiche/notte_giorno.png)

| Media per seduta, titoli acquistabili | Notte | Giorno |
|---------------------------------------|------:|-------:|
| 2009-2024 | +0,125% | -0,117% |
| Anni con il segno della media | 16 su 16 positivi | 15 su 16 negativi |
| ETF CSMIB (annuo) | +17,6% | -11,4% |
| FTSE MIB (annuo) | +12,2% | -13,0% |

Tutto il rendimento medio arriva di notte, tra la chiusura e l'apertura del giorno dopo, e di
giorno si perde. È un fatto documentato su molti mercati (Cliff, Cooper e Gulen, 2008; Lou, Polk e
Skouras, 2019; Boyarchenko, Larsen e Whelan, 2023), ma qui è grande: va verificato con i prezzi
d'asta ufficiali di Borsa Italiana per i titoli meno liquidi, dove le aperture Yahoo sono spesso
uguali alla chiusura precedente. Sull'ETF, molto liquido, c'è comunque.

Conseguenze per l'obiettivo dell'incremento 36. A 5 giorni il rendimento medio dalla chiusura è
+0,044%, quello dall'apertura -0,081%: comprando all'apertura si perde la prima notte (+0,125% in
media). Il backtest poi vende all'apertura dopo la fine dell'obiettivo, e incassa una notte in più
(+0,125%) che l'obiettivo non contiene. I segnali cambiano con il punto di partenza:

| IC medio, 5 giorni, acquistabili 2008-2024 | Dalla chiusura | Dall'apertura |
|--------------------------------------------|---------------:|--------------:|
| Inversione del giorno (-r di oggi) | 0,027 | 0,010 |
| Inversione della parte di giorno di oggi | 0,025 | 0,002 |
| Inversione della notte di oggi (salto all'apertura) | 0,003 | 0,016 (t 7,2; 16 anni su 17 positivi) |

L'inversione del movimento di giorno si consuma nella notte successiva (correlazione tra giorno di
oggi e notte di domani -0,07 nel titolo mediano): per questo dall'apertura sparisce. Il salto
all'apertura di oggi invece continua a invertirsi nei giorni dopo, ed è uno dei segnali più
stabili che abbiamo; l'LSTM e il GRU non lo vedono, perché leggono solo le chiusure.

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
$N/(1+(N-1)\bar\rho)$.)

- **Dipendenza fortissima.** Test CD di Pesaran: 1.196 (correlazione media 0,17 su 17.531 coppie;
  sotto l'ipotesi di indipendenza sarebbe una normale standard). L'R² mediano di un titolo sulla
  media del giorno è 0,18 su base giornaliera e 0,24 su base settimanale.
- **Correlazioni che cambiano.** La correlazione media su 63 sedute va da 0,10 (marzo 2024) a 0,57
  (aprile 2020), mediana 0,28, con picchi nelle crisi del 2010-2011, 2015-2016, 2020 e 2022. Nei
  giorni in cui la media dei titoli scende di più di una deviazione è 0,30, nei giorni normali
  0,15, nei giorni in cui sale di più di una deviazione 0,14 (le correlazioni condizionate sono
  gonfiate dalla volatilità, ma l'asimmetria tra ribassi e rialzi resta).
- **Il fattore di mercato nell'obiettivo.** La varianza dell'obiettivo dei titoli acquistabili si
  divide tra la media del giorno (comune a tutti, irrilevante per la classifica) e lo scarto dalla
  media: la media del giorno pesa il 28% dei rendimenti giornalieri, il 31% dell'obiettivo a 5
  giorni dall'apertura e il 34% di quello a 10. Anno per anno, a 5 giorni, va dal 10% (2024) al
  47% (2020): nelle crisi pesa di più.
- **Tolta la media del giorno**, la stessa matrice ha correlazione media circa zero, primo
  autovalore al 7-12%, 4-7 autovalori oltre la banda di rumore (i settori) e da 210 a 1.080
  scommesse indipendenti invece di 2-5.
- **Dispersione.** La deviazione trasversale dell'obiettivo a 5 giorni va da 3,4% (2010) a 6,6%
  (2008); la volatilità mediana dei titoli da 27% a 48% l'anno.

### 4.11 Scala ed eterogeneità tra titoli

La volatilità annua dei titoli va da 26% (10° percentile) a 52% (90°). Con una sola media e una
sola deviazione per tutti i campioni, come nella standardizzazione globale dell'LSTM, il 10% dei
titoli più volatili fornisce il 10,5% dei campioni ma il 27% della somma dei quadrati
dell'obiettivo: la perdita è guidata dai titoli e dai periodi più agitati.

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
calmi anche quando il loro rendimento atteso semplice non è più alto.

### 4.13 Relazioni predittive che cambiano

![IC annuale con l'obiettivo dall'apertura a 5 giorni](serie-storiche/ic_annuale.png)

IC con l'obiettivo a 5 giorni dall'apertura, titoli acquistabili, 2008-2024, errori di Newey-West
con 10 ritardi:

| Segnale (nessuna rete) | IC medio | t | Anni positivi | Autocorrelazione dell'IC giornaliero | Correlazione dell'IC tra anni consecutivi |
|------------------------|---------:|--:|--------------:|-------------------------------------:|------------------------------------------:|
| Bassa volatilità (20 sedute) | 0,046 | 7,2 | 16/17 | 0,77 | 0,16 |
| Momentum 12-1 mesi | 0,045 | 6,5 | 16/17 (2008: -0,19) | 0,81 | 0,21 |
| Inversione della notte di oggi | 0,016 | 7,2 | 16/17 | 0,02 | -0,21 |
| Inversione a 5 giorni | 0,014 | 3,1 | 13/17 | 0,62 | -0,01 |
| Inversione del giorno | 0,010 | 3,9 | 14/17 | 0,07 | 0,39 |
| Inversione a 20 giorni | 0,002 | 0,4 | 11/17 | 0,73 | 0,16 |

I segnali lenti (volatilità, momentum) sono i più forti e i più stabili; le inversioni di breve
cambiano segno da un anno all'altro (5 giorni: negativa nel 2016, 2020, 2023, 2024). Per nessun
segnale l'IC di un anno prevede quello dell'anno dopo: con 17 anni una correlazione tra anni
consecutivi è significativa solo sopra 0,5 circa, e la più alta è 0,39. Il momentum crolla nel 2008, come nei crolli
del momentum descritti da Daniel e Moskowitz (2016). Expanding batte rolling per l'LSTM (0,062
contro 0,057): con rotture piccole rispetto al rumore la finestra lunga vince, come prevede
Pesaran e Timmermann.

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
dopo 5 sedute è 0,97 per il momentum e 0,87 per la bassa volatilità.

- L'IC dell'LSTM è reale: anche con l'errore corretto per la sovrapposizione il t è 9, e
  l'obiettivo sovrapposto dimezza il t ingenuo.
- Metà dell'IC è fatta di segnali noti che non richiedono una rete; l'altra metà (0,03) è un
  contributo proprio, statisticamente solido.
- La previsione cambia in fretta (0,63 dopo 5 sedute contro 0,97 del momentum): è la ragione della
  rotazione di circa 35 volte l'anno contro le 5 del momentum (backtest del 7 dicembre 2026,
  obiettivo dalla chiusura), che con 0,58% di costi per andata e ritorno mangia tutto.
- La rete impara pochissimo: nei 25 fold la perdita di validazione migliore arriva alla prima o
  seconda epoca in 17 casi e migliora la prima epoca dello 0,29% (mediana). Il rapporto
  segnale/rumore è quello di un IC di 0,06: un R² trasversale dell'ordine di 0,4%.
- L'errore standard dell'IC medio di 3 anni (come nel tuning e nelle ablazioni) è circa 0,014;
  la deviazione dell'IC annuale è 0,021.

## 5. Confronto con la pipeline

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
| Notte e giorno | Ingressi sulle chiusure; obiettivo dall'apertura di domani alla chiusura tra h; esecuzione all'apertura sia in acquisto sia in vendita | Disallineato (lacuna 4) |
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
obiettivi si sovrappongono: il t ingenuo è il doppio di quello vero. Nel tuning e nelle ablazioni
una variante vince se supera il riferimento di più della deviazione tra i semi; ma i semi misurano
solo il caso dell'addestramento, non quello degli anni di validazione. L'errore standard di un IC
medio su 3 anni è circa 0,014: differenze come 0,076 contro 0,071 (tuning dell'LSTM) sono ben
dentro il rumore. Molte decisioni di architettura, feature e iperparametri potrebbero essere
state prese sul caso.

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
lì la perdita spende la capacità della rete. Tolta la media del giorno, i dati contengono da 200 a
1.000 scommesse indipendenti invece di 2-5. Anche l'arresto anticipato guarda la perdita, non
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
l'obiettivo non contiene. L'inversione del salto all'apertura (IC 0,016, t 7, 16 anni su 17) non
entra negli ingressi di LSTM e GRU, che leggono solo chiusure; il filtro rapido delle feature
dell'incremento 27 era misurato sull'obiettivo dalla chiusura, dove quel salto non conta (0,003).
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

**Cosa manca.** Il momentum a 12 mesi è il segnale più forte e stabile (IC 0,045), ma la finestra
dell'LSTM è di 120 sedute e il momentum come feature non ha vinto l'ablazione, misurata
sull'obiettivo dalla chiusura e con il criterio della lacuna 1. Le differenze frazionarie
conservano la memoria del prezzo (d ≈ 0,15, correlazione 0,97) restando stazionarie per l'ADF.

**Proposta.** Ripetere l'ablazione del gruppo "prezzo" (volatilità e momentum) con il nuovo
obiettivo e il nuovo metro. Le differenze frazionarie come feature: bassa priorità, perché per la
classifica il momentum porta già quella memoria.

### Lacuna 9. Sopravvivenza

**Cosa manca.** Nel 2007 tutti i 110-120 titoli del panel sono sopravvissuti fino al 2024. Sul
rendimento medio l'effetto sembra contenuto (7,1% l'anno contro 6,3% dell'ETF dal 2010), ma i
titoli usciti erano probabilmente volatili e in perdita: mancano proprio dove momentum e bassa
volatilità fanno la differenza, e la direzione dell'errore sugli IC non si conosce.

**Proposta.** Cercare l'elenco dei titoli usciti da Euronext Milan dal 2007 (archivi di Borsa
Italiana) e i loro prezzi, anche solo per stimare l'effetto. **Tocca una decisione confermata**
("Solo quelli quotati oggi").

### Lacuna 10. Ipotesi del filtro BOCPD

**Cosa manca.** Il BOCPD assume rendimenti gaussiani indipendenti dentro ogni regime e si aspetta
un cambio all'anno; i dati hanno code con indice 3 e volatilità che si raggruppa senza rotture
nette.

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

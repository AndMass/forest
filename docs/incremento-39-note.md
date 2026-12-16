# Incremento 39: apertura e chiusura negli ingressi dell'LSTM

Le decisioni sono in [decisioni.md](decisioni.md). Fino a qui l'LSTM legge, per ogni giorno della
finestra, il rendimento da chiusura a chiusura e il rendimento relativo. Con l'obiettivo
dall'apertura di domani (incremento 36) conta sapere quanto del movimento di un titolo è avvenuto
di notte e quanto di giorno, e il solo rendimento lo nasconde. Questo incremento prova a sostituire
il rendimento con le sue due parti. Tutto è spento di default: la rete di oggi non cambia. Il codice
è testato su dati finti; il confronto si lancia sul Mac.

## Cosa c'è

- `split_return` in `models.lstm` e `models.gru`, `false` di default. Con `true` il canale del
  rendimento lascia il posto a due canali: il gap della notte, log(apertura aggiustata di oggi /
  chiusura aggiustata di ieri), e l'intraday, log(chiusura / apertura). Sono le formule di `gap` e
  `intraday` del catalogo dell'incremento 27, e la loro somma è esattamente il rendimento del
  giorno: la rete riceve la stessa informazione di prima più la divisione tra notte e giorno. Le
  feature in ingresso, oggi il rendimento relativo, restano dopo i due canali.
- `split_return` va solo con `input_scale: global`: la scala per finestra divide il canale del
  rendimento per la sua deviazione, e con due canali non c'è un rendimento da dividere.
- `scripts/check_open_quality.py`: i controlli delle aperture e il filtro rapido qui sotto, sui dati
  di sviluppo, senza reti, in pochi secondi. Stampa le tabelle e non scrive nulla.
- `forest.data.quality.open_flags`: i controlli di ogni riga, usati dallo script.

I test controllano tra l'altro che i due canali sommati diano il rendimento, che una rete con
`split_return` impari un segnale che sta solo nell'intraday e che nessuna previsione usi dati
successivi.

## Quanto sono affidabili le aperture di Yahoo

Nessuna regola di pulizia dell'incremento 3 guarda l'apertura: lavorano tutte sulla chiusura
aggiustata. Yahoo non dice se la sua apertura è il prezzo dell'asta di apertura o il primo scambio.
Conteggi sui giorni in cui il titolo è acquistabile, 2008-2024 (`check_open_quality.py`):

| Controllo | Giorni acquistabili | |
|-----------|--------------------:|---:|
| Apertura mancante o non positiva | 0 | 0,00% |
| Apertura fuori dall'intervallo tra minimo e massimo | 217 | 0,06% |
| Giorno senza scambi (Yahoo ripete la chiusura di ieri) | 232 | 0,06% |
| Apertura uguale alla chiusura di ieri, con scambi | 37.674 | 10,38% |
| Chiusura uguale alla chiusura di ieri, con scambi | 10.857 | 2,99% |
| Apertura uguale alla chiusura dello stesso giorno, con scambi | 12.194 | 3,36% |
| Apertura a picco: oltre il 10% dalla chiusura di ieri, chiusura entro il 3% | 10 | 0,00% |

- **Errori evidenti: rari.** Le aperture fuori dall'intervallo del giorno sono quasi tutte nel 2013
  (0,54%) e nel 2014 (0,59%). Delle dieci aperture a picco cinque sono a marzo 2020, con il mercato
  in caduta e le aste di volatilità: probabilmente sono vere.
- **Aperture copiate dalla chiusura di ieri: circa 3-4 giorni su 100.** Con movimenti regolari
  un'apertura identica alla chiusura di ieri dovrebbe essere frequente quanto un gap di uno o due
  tick. Per le chiusure è così (3,05% a zero tick, 3,52% a uno, 4,40% a due), per le aperture no:
  10,52% a zero contro 6,75% a uno e 7,67% a due. L'eccesso di zeri, circa 3-4 punti, sono con ogni
  probabilità aperture che Yahoo non ha e riempie con la chiusura di ieri. Il tick è stimato per
  titolo e anno come il primo percentile dei movimenti di prezzo positivi: è una stima grezza.
- **Più frequenti sui titoli poco liquidi.** Apertura uguale alla chiusura di ieri nel 14,69% dei
  giorni nel quinto meno liquido, nel 5,26% in quello più liquido.
- **Il 2013-2014 è diverso.** Apertura uguale alla chiusura dello stesso giorno nel 7,67% e 7,03%
  dei giorni, contro l'1,9-3,6% degli altri anni: in quei due anni le aperture sembrano venire da
  un'altra fonte.

In un giorno con l'apertura copiata il rendimento del giorno resta giusto, ma la divisione tra
notte e giorno no: il gap è zero e tutto il movimento finisce nell'intraday. Per scelta
dell'utente i dati non si toccano: non c'è modo di sapere quali delle aperture uguali alla chiusura
di ieri sono false. L'apertura la usavano già l'obiettivo dell'incremento 36 e l'esecuzione del
backtest; con `split_return` entra anche negli ingressi.

## Cosa dicono gap e intraday dell'obiettivo

Gap e intraday erano già nel gruppo "giorno" del catalogo, con l'escursione tra massimo e minimo.
Nell'incremento 29 il gruppo pareggiava sull'LSTM (0,0602 contro 0,0619) e sul GRU, con l'obiettivo
dalla chiusura. Il filtro rapido, rifatto sui due obiettivi (IC con il rendimento a 5 giorni,
titoli acquistabili, t di Newey-West con 10 ritardi):

| Anni | Obiettivo | Rendimento del giorno | Gap | Intraday |
|------|-----------|----------------------:|----:|---------:|
| 2007-2013 | dalla chiusura | −0,0250 (t −4,7; 6/6 anni) | +0,0029 (t 0,7; 4/6) | −0,0254 (t −5,0; 6/6) |
| 2007-2013 | dall'apertura di domani | −0,0063 (t −1,2; 5/6) | −0,0103 (t −2,4; 5/6) | −0,0004 (t −0,1; 2/6) |
| 2007-2021 | dalla chiusura | −0,0282 (t −9,1; 14/14) | −0,0030 (t −1,2; 8/14) | −0,0259 (t −8,7; 14/14) |
| 2007-2021 | dall'apertura di domani | −0,0119 (t −4,0; 13/14) | −0,0163 (t −6,3; 13/14) | −0,0038 (t −1,3; 7/14) |

Tra parentesi il t e gli anni con lo stesso segno della media. Con l'obiettivo dalla chiusura il
segnale stava nell'intraday: chi saliva di giorno scendeva nei giorni dopo, in buona parte nella
notte successiva. Con l'obiettivo dall'apertura quella notte resta fuori, e il segnale passa al gap:
un titolo salito di notte tende a fare peggio degli altri dall'apertura di domani. Il rendimento del
giorno, che somma le due parti, dice meno del gap da solo. Il segnale è piccolo, e il 2007-2021
comprende gli anni di validazione del confronto (2014, 2018, 2021): il giudice resta il confronto
delle reti.

## Sul Mac

```bash
cd ~/projects/forest
git fetch origin && git checkout claude/project-thread-9nm7y9 && git pull --ff-only
uv sync
uv run python scripts/check_open_quality.py   # pochi secondi: le tabelle qui sopra
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set split_return=true
```

Il confronto addestra prima la configurazione attuale dell'LSTM con l'obiettivo dall'apertura,
che in `artifacts/variants/lstm/` non c'è ancora (le varianti di prima avevano l'obiettivo dalla
chiusura), poi la variante: 3 semi per 3 anni di validazione ciascuna, orizzonte 5 giorni. Un
comando interrotto riprende da dove era arrivato. La tabella finale è in
`artifacts/variants/lstm/lstm_summary_split_return-true.csv`.

## Come si legge

- La variante vince se l'IC medio supera quello attuale di più della deviazione tra i semi, come
  nell'incremento 29.
- Se vince, prima di accenderla in `default.yaml` si fa un `run_model.py --model lstm` completo con
  la variante, per vedere se il decile più alto, misurato dall'apertura di domani, si avvicina al
  costo di andata e ritorno (0,58%). Il GRU si prova solo dopo.
- Se perde o pareggia, l'incremento si chiude con l'esito e l'LSTM resta com'è.

## Esito

Confronto sul Mac del 16 dicembre 2026 (IC medio a 5 giorni dall'apertura di domani, anni di
validazione 2014, 2018 e 2021, rolling, semi 42, 43 e 44; tra parentesi la deviazione tra i semi):

| Variante | IC | 2014 | 2018 | 2021 | Guadagno | Esito |
|----------|----|-----:|-----:|-----:|---------:|-------|
| attuale: rendimento e relativo | 0,0730 (0,0026) | 0,0820 | 0,0728 | 0,0643 | | |
| `split_return`: gap, intraday e relativo | 0,0725 (0,0010) | 0,0756 | 0,0709 | 0,0710 | −0,0005 | pari |

Dividere il rendimento tra notte e giorno non migliora l'LSTM: la differenza è un decimo della
deviazione tra i semi. La variante perde nel 2014 e un po' nel 2018 e vince nel 2021; varia meno
tra i semi, ma non basta. Come per il gruppo "giorno" dell'incremento 29, l'apertura non aggiunge
nulla che l'LSTM non ricavi già dal rendimento e dal rendimento relativo: il piccolo segnale del gap
visto nel filtro rapido non passa nella rete. Per il criterio confermato non serve il backtest
completo e il GRU non si prova. L'LSTM resta com'è (`split_return: false`), la regola "i modelli
usano solo la chiusura" non cambia, e l'interruttore resta nel codice, spento.

L'IC dell'LSTM attuale qui (0,0730) non si confronta con quello delle varianti di prima (0,0757
nell'incremento 19): l'obiettivo è un altro, dall'apertura invece che dalla chiusura.

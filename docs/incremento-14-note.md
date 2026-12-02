# Incremento 14: pipeline giornaliera in simulazione

Primo passo del trading con Directa. Le scelte sono nel [registro delle decisioni](decisioni.md)
(sezione "Trading giornaliero con Directa"), i parametri nella sezione `live` di
[default.yaml](../configs/default.yaml).

Questo incremento non parla con Directa e non usa dati dal 2025: tutto gira con un **broker
simulato** sui dati di sviluppo. Serve a provare il flusso di ogni giorno, i limiti di sicurezza,
il kill switch e il registro degli ordini prima di collegare soldi veri.

## Il flusso di ogni giorno

1. **La sera, `plan`.** Il broker simulato esegue gli ordini della mattina all'apertura (prima le
   vendite, poi gli acquisti) e accredita i dividendi. Nei giorni di ribilanciamento la strategia
   fa la classifica e il pianificatore propone gli ordini con le regole del backtest: i 10 titoli
   acquistabili con il punteggio migliore, si vendono quelli usciti, si comprano quelli entrati con
   1/10 del portafoglio, gli altri non si toccano. I controlli di sicurezza possono bloccare la
   proposta. La proposta va in `~/forest-live/paper/proposals/<giorno>.json` e `.csv`.
2. **`confirm`.** Mostra la proposta (titolo, lato, quantità, limite, controvalore, motivo) e
   chiede sì o no per tutto il blocco. "no" la rifiuta; qualunque altra risposta la lascia da
   confermare.
3. **La mattina, `send`.** Ripete i controlli sul conto del momento e manda gli ordini confermati
   al broker, scrivendo ognuno nel registro prima e dopo l'invio.

`run` fa i tre passi insieme; con `--auto` non chiede conferma. Per ora `--auto` funziona solo con
il broker simulato: con i soldi veri servirà anche `live.mode: auto` in configurazione (due
chiavi).

## Ordini e differenze dal backtest

Gli ordini veri si fissano la sera, quindi rispetto al motore di backtest cambiano tre cose:

- **Limiti.** Acquisto al massimo a chiusura +1%, vendita al minimo a chiusura -1%, validi un
  giorno. Se l'apertura è oltre il limite l'ordine scade e il ribilanciamento si ripete alla seduta
  dopo, con la classifica di quel giorno.
- **Liquidità nel caso peggiore.** Le quantità devono starci anche se tutti gli acquisti costano il
  loro limite e tutte le vendite incassano il loro limite, meno commissioni, Tobin tax e tassa sulla
  plusvalenza (senza zainetto). Le ultime entrate in classifica si riducono se serve.
- **Capitale massimo.** Il portafoglio si divide su min(valore del conto, `capital_eur`), così la
  pipeline non usa mai più di 10.000 € anche se il conto ne ha di più.

Il broker simulato applica gli stessi costi e tasse del backtest: commissione con minimo e
massimo, Tobin tax sugli acquisti, 26% sulle plusvalenze con lo zainetto, 26% sui dividendi.
Un acquisto che non ci sta nella liquidità viene rifiutato tutto, non ridotto.

Il comando `replay` fa girare la pipeline giorno per giorno su un periodo, con la conferma
automatica, e mette accanto il backtest della stessa strategia sullo stesso periodo. Su dati
finti le due curve finiscono a meno dello 0,1% l'una dall'altra; un test controlla che, con limiti
larghi, la pipeline tenga gli stessi titoli del backtest.

## Sicurezza

**Controlli.** Prima della conferma e di nuovo prima dell'invio. Una sola violazione blocca tutti
gli ordini del giorno:

- più di 20 ordini, più di 1.500 € in un ordine o più di 10.000 € in un giorno;
- limite oltre ±1% dalla chiusura, quantità o prezzo non validi;
- dati che non finiscono con il giorno della decisione, o titolo senza chiusura quel giorno;
- titolo che si è mosso più del 25% nell'ultima seduta;
- quantità oltre l'1% del volume medio delle ultime 20 sedute, o volume sconosciuto;
- vendita di più azioni di quelle possedute, acquisto di un titolo già in portafoglio o non
  acquistabile, stesso titolo comprato e venduto nello stesso giorno;
- acquisti che superano la liquidità nel caso peggiore.

**Kill switch.** `stop` annulla gli ordini aperti e crea `~/forest-live/STOP`. Finché il file
esiste la pipeline rifiuta `plan`, `confirm` e `send` in ogni modalità, e controlla il file anche
tra un ordine e l'altro. Il file si cancella a mano.

**Niente doppioni.** L'identificativo di un ordine è fisso: `F` + giorno della decisione + `B` o
`S` + titolo, per esempio `F240603BENI`. Ogni ordine va nel registro `journal.jsonl` ("sending")
prima di arrivare al broker e di nuovo con l'esito. Un ordine con qualunque evento di invio nel
registro, o già noto al broker, non si rimanda mai, nemmeno se il programma si è fermato a metà:
in quel caso si controlla a mano. Una proposta confermata non si può ricalcolare, una proposta
modificata dopo la conferma non parte, e una proposta vecchia scade quando ne esiste una più
recente.

## Come si usa sul Mac

Servono i dati di sviluppo preparati (`scripts/download_data.py` e `scripts/prepare_data.py`).
Le date sono sedute passate, fino al 18 dicembre 2024.

```bash
uv run python scripts/live.py plan --date 2024-06-03      # proposta della sera
uv run python scripts/live.py confirm                     # mostra e chiede si/no
uv run python scripts/live.py send                        # invia al broker simulato
uv run python scripts/live.py plan --date 2024-06-04      # esegue gli ordini all'apertura del 4
uv run python scripts/live.py status                      # conto, posizioni, ordini aperti
uv run python scripts/live.py stop --reason "prova"       # kill switch
rm ~/forest-live/STOP                                     # per riprendere
uv run python scripts/live.py replay --start 2024-01-02 --end 2024-12-18   # un anno in pochi secondi
```

Per ricominciare la simulazione da zero si cancella `~/forest-live/paper`. Registro, proposte,
log giornalieri e conto simulato restano in `~/forest-live/paper/`; il conto vero avrà
`~/forest-live/directa/`, separato.

## Cosa resta per i prossimi incrementi

Da quanto risulta dalla documentazione dell'API di Directa (del 2019-2020):

- **15, sola lettura.** Client delle porte di Darwin: `DARWINSTATUS`, `INFOACCOUNT`,
  `INFOAVAILABILITY`, `INFOSTOCKS`, `ORDERLIST`; riconciliazione del portafoglio vero con quello
  atteso, considerando che il conto può avere titoli non gestiti dalla pipeline. I test useranno un
  Darwin finto (un server locale che parla lo stesso protocollo), perché Directa non offre un conto
  di prova per l'API. Prima prova sul Mac senza ordini, per verificare formato dei ticker e campi.
- **16, ordini veri con conferma.** `ACQAZ` e `VENAZ` (ordini limite) con il nostro identificativo,
  risposte `TRADOK`, `TRADERR`, `TRADCONFIRM` (a cui si risponde con `CONFORD`), annullamento con
  `REVORD`. Da verificare: griglia dei prezzi (tick), ordini in preasta, ordine di vendite e
  acquisti quando gli acquisti si pagano con le vendite. Primo test con una sola azione, solo con
  l'ok dell'utente.
- **17, automatica.** Avvio pianificato sul Mac (launchd), notifica di macOS se Darwin non è
  collegato. Darwin si disconnette ogni notte verso mezzanotte e va riaperto la mattina.
- **18, dopo l'incremento 13.** Dati di oggi da Yahoo in `data/live/`, reti riaddestrate fino a
  oggi (ora si salvano solo le previsioni, non le reti), classifica del modello scelto al posto del
  momentum.

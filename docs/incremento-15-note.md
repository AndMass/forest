# Incremento 15: Directa in sola lettura

Secondo passo del trading con Directa. Le scelte sono nel [registro delle decisioni](decisioni.md)
(sezione "Directa in sola lettura"), i parametri in `live.directa` di
[default.yaml](../configs/default.yaml).

Il programma ora sa leggere il conto Directa attraverso Darwin: stato della connessione,
liquidità, portafoglio, ordini del giorno, tabelle dei titoli. **Non può mandare ordini**: il
client rifiuta ogni comando che non sia di lettura prima che arrivi a Darwin.

## Come funziona Darwin

Darwin, aperto e collegato sul Mac, apre delle porte locali. Il programma usa solo la porta
ordini, 127.0.0.1:10002: si manda una riga di testo (per esempio `INFOSTOCKS`) e Darwin risponde
con righe di campi separati da `;`, come `STOCK;ENI;16:41:49;20;0;20;13.50;4`. Non c'è login:
vale l'accesso che fai tu su Darwin. Il codice rifiuta indirizzi diversi da questo computer.

Comandi usati, tutti di lettura:

| Comando | Risposta | Uso |
|---------|----------|-----|
| `DARWINSTATUS` | `DARWIN_STATUS;CONN_OK;...` | Darwin è collegato? |
| `INFOAVAILABILITY` | `AVAILABILITY;ora;azioni;azioni con leva;...;totale` | liquidità per comprare azioni, senza leva |
| `INFOACCOUNT` | `INFOACCOUNT;ora;conto;liquidità;...` | solo mostrato, con il codice conto mascherato |
| `INFOSTOCKS` | `STOCK;titolo;ora;in portafoglio;Directa;trading;prezzo medio;...` | azioni possedute: il primo numero |
| `ORDERLIST` | `ORDER;titolo;ora;id;operazione;limite;stop;quantità;stato` | ordini del giorno, stati 2000-2006 |
| `TABLELIST`, `TABLE` | tabelle dei titoli, per esempio `A0;AZIONI - ETF EURO` | controllo dei ticker |

Di suo Darwin non segna la fine di una lista. Per questo, appena collegato, il programma manda
`FLOWPOINT TRUE`, l'unica impostazione che può cambiare (`live.directa.flowpoint`): da lì Darwin
racchiude portafoglio e ordini tra due righe, `BEGIN STOCKLIST` ... `END STOCKLIST`, e una lista
senza la riga `END` è un errore. Se Darwin non conferma FLOWPOINT, il programma chiude le liste
dopo mezzo secondo di silenzio (`idle_seconds`) e `check-directa` lo segnala come problema.
Portafoglio vuoto e nessun ordine arrivano come errori 1018 e 1019. Le righe che Darwin
manda senza che le chiediamo (stato, battito "H", disconnessioni) sono messe da parte.

La documentazione è del 2019-2020 e in alcuni punti si contraddice: per questo la prova sul Mac
salva tutta la conversazione.

## Posizioni gestite e riconciliazione

Il conto può avere titoli e liquidità che la pipeline non deve toccare. La pipeline gestisce solo
quello che ha comprato lei, scritto in `~/forest-live/directa/managed.json` (per ora vuoto: lo
riempiranno gli ordini dell'incremento 16). Il resto è elencato come "non gestito" e non viene
mai venduto. Della liquidità usa al massimo `capital_eur` (10.000 €).

Se un titolo gestito ha nel conto un numero di azioni diverso dal registro, la pipeline si ferma
e lo segnala. Un titolo tenuto sia dalla pipeline sia a mano conta come differenza, perché non si
possono distinguere. Il collegamento della riconciliazione a `plan` e `send` arriva con gli ordini
veri, nell'incremento 16.

## Prova sul Mac

Prima serve attivare l'API su Directa: dal Tabellone di Darwin, info > 5a > 3h, e accettare le
norme del servizio (Directa verifica la richiesta). Poi, con Darwin aperto e collegato:

```bash
uv run python scripts/live.py check-directa
uv run python scripts/live.py check-directa --table "A0;AZIONI - ETF EURO"   # azioni ed ETF in euro
```

Il comando non manda ordini e stampa: stato di Darwin e di FLOWPOINT, liquidità, portafoglio (codice Directa,
ticker Yahoo, se è nell'universo), ordini aperti, posizioni non gestite, tabelle dei titoli, e i
titoli dell'universo con un codice Euronext diverso dal ticker Yahoo (candidati a
`ticker_overrides`). Con `--table` controlla quali titoli dell'universo, e quali ETF di `live.hold`, mancano in quella tabella.
Rapporto e conversazione, con il codice conto mascherato, finiscono in
`~/forest-live/directa/check-<data>.txt`: mandamelo (o incollalo) per verificare i formati.

Se Darwin non risponde il comando lo dice ed esce con errore: controlla che Darwin sia aperto, che
tu abbia fatto il login e che l'API sia attiva.

## Prossimo incremento

16, ordini veri con conferma: `ACQAZ` e `VENAZ` con il nostro identificativo, risposte
`TRADOK`/`TRADERR`/`TRADCONFIRM` (con `CONFORD` per la conferma di Darwin), `REVORD` per il kill
switch, registro delle posizioni gestite aggiornato con gli eseguiti, riconciliazione in `plan` e
`send`. Primo test con una sola azione, solo con il tuo ok.

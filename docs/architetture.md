# Architetture dei modelli

Schemi delle reti che fanno le previsioni, come sono in `configs/default.yaml`. Ogni blocco
riporta la forma dei dati per un campione (un titolo in un giorno; in addestramento davanti c'è
il batch) e il numero di parametri. Le impostazioni dell'addestramento, come learning rate,
batch, epoche, perdita e dropout, non compaiono perché non cambiano la forma della rete.

## Vista d'insieme

Dove stanno i modelli nella strategia, con i parametri di ciascuno. Ogni modello prevede il
prezzo di chiusura fra 1 e fra 5 giorni di borsa.

```mermaid
flowchart TB
    src["Yahoo Finance<br/>prezzi giornalieri dei titoli di Euronext Milan e del FTSE MIB"]
    dev["Dati di sviluppo fino al 2024, puliti<br/>dal 2025 holdout sigillato"]
    ret["Rendimenti logaritmici giornalieri<br/>della chiusura aggiustata"]
    subgraph mod["Modelli di previsione, riaddestrati ogni anno (walk-forward)"]
        lstm["LSTM<br/>50.882 parametri"]
        gru["GRU<br/>38.210 parametri"]
        tft["TFT<br/>56.225 parametri"]
        dar["DeepAR<br/>51.330 parametri"]
        np["NeuralProphet<br/>301 o 1.501 parametri"]
    end
    comb["Combinazioni delle previsioni<br/>media e stacking"]
    rank["Classifica dei titoli acquistabili<br/>per rendimento previsto"]
    bocpd["Filtro di regime BOCPD<br/>sui rendimenti del FTSE MIB, provato con e senza"]
    port["Portafoglio<br/>i primi 10 titoli, ribilanciati ogni 1 o 5 giorni,<br/>ordini all'apertura del giorno dopo"]

    src --> dev --> ret --> mod
    mod --> comb --> rank
    mod -- "un modello da solo" --> rank
    dev -- "FTSE MIB" --> bocpd
    rank --> port
    bocpd -- "in stress: tutto in liquidità" --> port
```

## LSTM e GRU

LSTM e GRU hanno la stessa struttura (incrementi 5 e 6, attenzione dall'incremento 20) e
cambiano solo nella cella dei due strati ricorrenti. Dall'incremento 29 entrambi leggono anche il
rendimento relativo. Sono modelli globali, addestrati su tutti i
titoli insieme, con una rete per fold e per orizzonte (1 e 5 giorni), tutte uguali.

### LSTM

Ogni giorno la cella aggiorna due stati, quello nascosto e quello di cella, con quattro porte (ingresso, dimenticanza, candidato e uscita); l'attenzione e l'uscita leggono lo stato nascosto. Totale: 50.882 parametri.

```mermaid
flowchart TB
    x["Ingresso, ultimi 60 giorni<br/>rendimento logaritmico del titolo e rendimento relativo<br/>(meno la media dei titoli dello stesso giorno),<br/>ciascuno standardizzato con media e deviazione del training<br/>60 × 2"]
    r1["Strato LSTM 1, 64 unità<br/>60 × 64<br/>17.408 parametri"]
    r2["Strato LSTM 2, 64 unità<br/>60 × 64<br/>33.280 parametri"]
    last["Stato dell'ultimo giorno<br/>64"]
    subgraph att["Lettura ad attenzione"]
        score["Punteggio di ogni giorno<br/>lineare 64 → 1, 65 parametri<br/>60 × 1"]
        w["Pesi: softmax sui 60 giorni,<br/>sommano a 1<br/>60 × 1"]
        mean["Media pesata degli stati<br/>64"]
    end
    cat["Ultimo stato e media pesata affiancati<br/>128"]
    head["Uscita lineare 128 → 1<br/>129 parametri"]
    y["Rendimento previsto, standardizzato<br/>1"]
    p["Prezzo previsto fra h giorni<br/>chiusura di oggi × e^r"]

    x --> r1 --> r2
    r2 --> last
    r2 -- "stati dei 60 giorni" --> score --> w --> mean
    r2 -- "stati dei 60 giorni" --> mean
    last --> cat
    mean --> cat
    cat --> head --> y
    y -- "riportato in scala: rendimento logaritmico r" --> p
```

### GRU

Ogni giorno la cella aggiorna un solo stato con tre gruppi di pesi (porta di reset, porta di aggiornamento e candidato): per questo ha tre quarti dei parametri ricorrenti dell'LSTM. Totale: 38.210 parametri.

```mermaid
flowchart TB
    x["Ingresso, ultimi 60 giorni<br/>rendimento logaritmico del titolo e rendimento relativo<br/>(meno la media dei titoli dello stesso giorno),<br/>ciascuno standardizzato con media e deviazione del training<br/>60 × 2"]
    r1["Strato GRU 1, 64 unità<br/>60 × 64<br/>13.056 parametri"]
    r2["Strato GRU 2, 64 unità<br/>60 × 64<br/>24.960 parametri"]
    last["Stato dell'ultimo giorno<br/>64"]
    subgraph att["Lettura ad attenzione"]
        score["Punteggio di ogni giorno<br/>lineare 64 → 1, 65 parametri<br/>60 × 1"]
        w["Pesi: softmax sui 60 giorni,<br/>sommano a 1<br/>60 × 1"]
        mean["Media pesata degli stati<br/>64"]
    end
    cat["Ultimo stato e media pesata affiancati<br/>128"]
    head["Uscita lineare 128 → 1<br/>129 parametri"]
    y["Rendimento previsto, standardizzato<br/>1"]
    p["Prezzo previsto fra h giorni<br/>chiusura di oggi × e^r"]

    x --> r1 --> r2
    r2 --> last
    r2 -- "stati dei 60 giorni" --> score --> w --> mean
    r2 -- "stati dei 60 giorni" --> mean
    last --> cat
    mean --> cat
    cat --> head --> y
    y -- "riportato in scala: rendimento logaritmico r" --> p
```

## TFT

Temporal Fusion Transformer di pytorch-forecasting (incremento 7), con i blocchi principali.
Una rete per fold serve entrambi gli orizzonti: prevede i rendimenti di ciascuno dei 5 giorni
successivi, e l'orizzonte h somma le prime h mediane. Senza identificativo del titolo e senza
calendario non ci sono variabili statiche: i quattro blocchi del contesto statico ricevono zeri
e diventano vettori costanti appresi. Totale: 56.225 parametri.

```mermaid
flowchart TB
    xe["Ingresso passato<br/>60 giorni × 2 variabili: rendimento logaritmico e posizione nella finestra,<br/>standardizzati con le statistiche del training<br/>60 × 2"]
    xd["Ingresso futuro<br/>5 giorni × 1 variabile: posizione nella finestra<br/>5 × 1"]
    st["Contesto statico: 4 reti a porte (GRN)<br/>senza variabili statiche danno 4 vettori costanti<br/>4 × 32, 17.152 parametri"]
    vse["Selezione delle variabili, passato<br/>ogni variabile 1 → 8 → 32, poi pesi sulle 2 variabili<br/>60 × 32, 1.918 parametri"]
    vsd["Selezione delle variabili, futuro<br/>5 × 32, 880 parametri"]
    le["LSTM del passato, 32 unità<br/>60 × 32, 8.448 parametri"]
    ld["LSTM del futuro, 32 unità<br/>5 × 32, 8.448 parametri"]
    g1["Porta e normalizzazione,<br/>con salto dalla selezione delle variabili<br/>65 × 32, 2.176 parametri"]
    en["Arricchimento statico (GRN)<br/>65 × 32, 5.312 parametri"]
    at["Attenzione interpretabile, 2 teste<br/>ogni giorno futuro guarda i 60 passati<br/>e i giorni futuri prima di lui<br/>5 × 32, 3.152 parametri"]
    g2["Porta e normalizzazione,<br/>con salto dall'arricchimento<br/>5 × 32, 2.176 parametri"]
    ff["Rete a porte (GRN) giorno per giorno<br/>5 × 32, 4.288 parametri"]
    g3["Porta e normalizzazione,<br/>con salto dall'uscita delle LSTM<br/>5 × 32, 2.176 parametri"]
    out["Uscita lineare 32 → 3 quantili (10%, 50%, 90%)<br/>5 × 3, 99 parametri"]
    y["Mediane dei 5 rendimenti giornalieri,<br/>riportate in scala"]
    p["Prezzo previsto fra h giorni<br/>chiusura di oggi × e^(somma delle prime h mediane)"]

    xe --> vse --> le
    xd --> vsd --> ld
    le -- "stato finale" --> ld
    st -. "contesto" .-> vse
    st -. "contesto" .-> vsd
    st -. "stato iniziale" .-> le
    st -. "contesto" .-> en
    le --> g1
    ld --> g1
    g1 --> en --> at --> g2 --> ff --> g3 --> out --> y --> p
```

## DeepAR

DeepAR di pytorch-forecasting (incremento 8). Una rete per fold serve entrambi gli orizzonti: la
stessa LSTM legge la finestra un giorno alla volta, ricevendo a ogni passo il rendimento del
giorno prima, poi prevede un giorno alla volta e la media prevista rientra come rendimento del
giorno dopo, fino a 5 giorni. L'orizzonte h somma le prime h medie. Ogni finestra è divisa per
la deviazione standard dei suoi rendimenti, senza statistiche da fuori. Dall'incremento 34 legge
anche il rendimento giornaliero del FTSE MIB in ogni giorno della finestra; nei giorni previsti lo
riceve a zero, perché la sera di oggi quello di domani non si conosce. Totale: 51.330 parametri.

```mermaid
flowchart TB
    x["Ingresso<br/>60 rendimenti logaritmici giornalieri del titolo, divisi per la loro deviazione standard,<br/>più il logaritmo di quella volatilità, il centro della finestra, sempre 0,<br/>e il rendimento del FTSE MIB, standardizzato con media e deviazione del training<br/>60 × 4"]
    r1["Strato LSTM 1, 64 unità<br/>17.920 parametri"]
    r2["Strato LSTM 2, 64 unità<br/>33.280 parametri"]
    pr["Proiezione lineare 64 → 2<br/>media e scala di una normale<br/>130 parametri"]
    m["Media del rendimento del giorno dopo<br/>1"]
    y["5 medie giornaliere,<br/>moltiplicate per la volatilità della finestra"]
    p["Prezzo previsto fra h giorni<br/>chiusura di oggi × e^(somma delle prime h medie)"]

    x -- "un giorno alla volta" --> r1 --> r2 --> pr --> m
    m -. "rientra come ingresso, fino a 5 giorni" .-> r1
    m --> y --> p
```

## NeuralProphet

Solo la parte autoregressiva di NeuralProphet, AR-Net, senza trend né stagionalità
(incremento 9). Un modello per fold e per orizzonte: prevede i rendimenti di ciascuno dei
prossimi h giorni, e la loro somma è il rendimento a h giorni. Dall'incremento 33 legge anche i
prezzi del giorno e il rendimento relativo, come regressori ritardati, in una rete lineare a parte
la cui uscita si somma a quella dell'AR-Net. Totale: 301 parametri a 1 giorno, 1.501 a 5 giorni.

```mermaid
flowchart TB
    x["Ingresso<br/>ultimi 60 rendimenti logaritmici giornalieri del titolo,<br/>standardizzati con media e deviazione del training<br/>60"]
    f["Feature, ultimi 60 giorni<br/>escursione tra massimo e minimo, salto all'apertura,<br/>rendimento tra apertura e chiusura e rendimento relativo<br/>(meno la media dei titoli dello stesso giorno),<br/>ciascuna standardizzata con media e deviazione del training<br/>4 × 60"]
    ar["AR-Net lineare, senza strati nascosti né bias<br/>60 → h<br/>60 parametri a 1 giorno, 300 a 5 giorni"]
    cv["Rete delle feature, lineare, senza strati nascosti né bias<br/>240 → h<br/>240 parametri a 1 giorno, 1.200 a 5 giorni"]
    b["Costante appresa<br/>1 parametro"]
    s["Somma<br/>h rendimenti giornalieri standardizzati"]
    y["Riportati in scala e sommati:<br/>rendimento logaritmico r a h giorni"]
    p["Prezzo previsto fra h giorni<br/>chiusura di oggi × e^r"]

    x --> ar --> s
    f --> cv --> s
    b --> s
    s --> y --> p
```

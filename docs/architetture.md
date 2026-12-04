# Architetture dei modelli

Schemi delle reti che fanno le previsioni, come sono in `configs/default.yaml`. Ogni blocco
riporta la forma dei dati per un campione (un titolo in un giorno; in addestramento davanti c'è
il batch) e il numero di parametri. Le impostazioni dell'addestramento, come learning rate,
batch, epoche, perdita e dropout, non compaiono perché non cambiano la forma della rete.

LSTM e GRU hanno la stessa struttura (incrementi 5 e 6, attenzione dall'incremento 20) e
cambiano solo nella cella dei due strati ricorrenti. Sono modelli globali, addestrati su tutti i
titoli insieme, con una rete per fold e per orizzonte (1 e 5 giorni), tutte uguali.

## LSTM

Ogni giorno la cella aggiorna due stati, quello nascosto e quello di cella, con quattro porte (ingresso, dimenticanza, candidato e uscita); l'attenzione e l'uscita leggono lo stato nascosto. Totale: 50.626 parametri.

```mermaid
flowchart TB
    x["Ingresso<br/>ultimi 60 rendimenti logaritmici giornalieri del titolo,<br/>standardizzati con media e deviazione del training<br/>60 × 1"]
    r1["Strato LSTM 1, 64 unità<br/>60 × 64<br/>17.152 parametri"]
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

## GRU

Ogni giorno la cella aggiorna un solo stato con tre gruppi di pesi (porta di reset, porta di aggiornamento e candidato): per questo ha tre quarti dei parametri ricorrenti dell'LSTM. Totale: 38.018 parametri.

```mermaid
flowchart TB
    x["Ingresso<br/>ultimi 60 rendimenti logaritmici giornalieri del titolo,<br/>standardizzati con media e deviazione del training<br/>60 × 1"]
    r1["Strato GRU 1, 64 unità<br/>60 × 64<br/>12.864 parametri"]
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

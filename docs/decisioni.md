# Registro delle decisioni

Ogni decisione chiave viene confermata esplicitamente dall'utente prima di essere usata.
Stato: **confermata** oppure **da confermare** (proposta in attesa di risposta).

## Dati

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Fonte | Yahoo Finance (yfinance) | confermata |
| Titoli | Solo quelli quotati oggi. Il survivorship bias è accettato consapevolmente | confermata |
| Mercato | Euronext Milan, segmento STAR incluso, Euronext Growth Milan escluso | confermata |
| Liquidità minima | Controvalore mediano giornaliero di almeno 100.000 € | confermata |
| Storia | 20 anni, granularità giornaliera | confermata |
| Dati salvati | OHLCV completo, per usi futuri | confermata |
| Dati usati dai modelli | Solo la chiusura aggiustata per split e dividendi. Dall'incremento 36 l'obiettivo parte dall'apertura di domani; gli ingressi restano le chiusure (sezione dell'incremento 36) | confermata |

## Holdout

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Periodo | Dal 1° gennaio 2025 in poi | confermata |
| Separazione | Gap pari all'orizzonte più lungo (5 giorni) tra sviluppo e holdout | confermata |
| Accesso | Nessun modello legge l'holdout fino all'approvazione esplicita della validazione finale | confermata |

## Modelli

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Obiettivo | Prezzo di chiusura futuro (internamente su prezzi normalizzati, output in prezzo). Dall'incremento 36 il rendimento dall'apertura di domani (sezione dell'incremento 36) | confermata |
| Orizzonti | Chiusura di domani (1 giorno) e tra 5 giorni, testati separatamente. Dall'incremento 36: 5 e 10 giorni | confermata |
| Tipo | Modelli globali, addestrati su tutti i titoli insieme | confermata |
| Modelli | LSTM, GRU, TFT e DeepAR (da pytorch-forecasting), NeuralProphet | confermata |
| BOCPD | Solo come filtro di regime sugli altri modelli | confermata |
| Combinazioni | Media delle previsioni, stacking, filtro BOCPD | confermata |

## Backtest

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Strategia | Solo long, i 10 titoli con la previsione migliore | confermata |
| Ribilanciamento | A ogni orizzonte: giornaliero per 1 giorno, settimanale per 5 giorni | confermata |
| Finestre | Expanding e rolling a 5 anni, riaddestramento annuale | confermata |
| Metriche | Sharpe, CAGR, max drawdown, accuratezza direzionale, information coefficient | confermata |
| Commissioni | 1,9‰ per ordine, minimo 1,5 €, massimo 18 € | confermata |
| Tasse | 26% sulle plusvalenze realizzate | confermata |
| Minusvalenze | Compensabili entro 4 anni (zainetto fiscale) | confermata |
| Capitale iniziale | 10.000 € | confermata |
| Tobin tax | 0,2% su tutti gli acquisti (scelta prudenziale) | confermata |
| Benchmark | FTSE MIB e portafoglio equipesato | confermata |

## Pulizia dei dati e holdout (incremento 3)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Ordine | Prima si sigilla l'holdout, poi si pulisce solo lo sviluppo. L'holdout si pulisce con le stesse regole solo nell'incremento 13 | confermata |
| Dove sta l'holdout | La copia completa del download è sigillata in `data/holdout/`; `data/raw/` tiene solo lo sviluppo, quindi nessun file fuori dall'holdout ha date dal 2025 | confermata |
| Fine dello sviluppo | 5 giorni di borsa prima del 1° gennaio 2025 (con i dati attuali: 18 dicembre 2024). I 5 giorni del gap non stanno nello sviluppo | confermata |
| Sblocco | L'holdout si legge solo con la variabile `FOREST_UNSEAL_HOLDOUT=1`, nell'incremento 13 | confermata |
| Salti a picco | Un salto oltre il 40% che torna entro il 20% del prezzo precedente entro 5 giorni è un errore: quei giorni diventano mancanti | confermata |
| Raggruppamenti non rettificati | Un salto persistente di almeno 4 volte: si tiene solo la storia dopo l'ultimo | confermata |
| Altri salti oltre il 40% | Restano nei dati, con un elenco e un grafico per il controllo a occhio | confermata |
| AUTME.MI ed EPH.MI | Restano nei dati, nonostante i salti sospetti del 2024 | confermata |
| Sospensioni | Almeno 20 giorni di fila a volume zero: quei giorni diventano mancanti | confermata |
| Dividendi futuri | La chiusura aggiustata dello sviluppo è riscalata per coincidere con la chiusura reale nell'ultimo giorno valido di ogni titolo | confermata |
| Titoli acquistabili | Data per data: controvalore mediano dei 252 giorni precedenti di almeno 100.000 € e almeno 504 giorni (2 anni) di storia valida. I modelli si addestrano su tutti i titoli | confermata |

## Backtest (incremento 4)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Esecuzione | Gli ordini si decidono con la chiusura e si eseguono all'apertura del giorno dopo. L'apertura serve solo all'esecuzione, i modelli usano solo la chiusura. Dall'incremento 36 l'apertura entra anche nell'obiettivo dei modelli, non negli ingressi | confermata |
| Pesi | Ogni titolo entra con 1/10 del portafoglio. A ogni ribilanciamento si vendono i titoli usciti e si comprano quelli entrati, gli altri non si toccano | confermata |
| Azioni intere | Solo azioni intere; la liquidità avanzata resta in conto senza interessi | confermata |
| Prezzi e dividendi | Il backtest usa la chiusura reale e accredita i dividendi in contanti al netto del 26% | confermata |
| Tasse sulle plusvalenze | 26% a ogni vendita in guadagno (regime amministrato). Le minusvalenze compensano solo plusvalenze, non dividendi, fino al quarto anno successivo | confermata |
| Anni di test | Dal 2012 al 2024, un anno alla volta, con un backtest continuo su tutto il periodo | confermata |
| Training | Fino a fine dell'anno precedente meno 5 giorni di gap. Rolling: i 5 anni precedenti. Expanding: tutto dal 2007 | confermata |
| Validazione | L'ultimo anno prima del test, separato dal training e dal test da 5 giorni di gap | confermata |
| Strategie di riferimento | FTSE MIB comprato e tenuto; tutti i titoli acquistabili in parti uguali, ribilanciati ogni mese; momentum (i 10 titoli saliti di più negli ultimi 12 mesi) con gli stessi ribilanciamenti dei modelli | confermata |
| Previsione di riferimento | "Prezzo invariato": la chiusura futura è uguale a quella di oggi | confermata |
| Metriche aggiuntive | Commissioni e tasse pagate, rotazione del portafoglio. Sharpe con tasso privo di rischio a zero | confermata |
| Indici di riferimento lordi | FTSE MIB ed equipesato sono indici, senza commissioni né tasse. Il momentum invece paga gli stessi costi e tasse dei modelli | confermata |
| Titoli troppo cari | Se una sola azione costa più di 1/10 del portafoglio, si passa al titolo successivo in classifica | confermata |
| Vendite che non coprono la commissione | Se il ricavo di una vendita non supera la commissione, la vendita non si fa: il titolo resta in portafoglio e la vendita si riprova all'apertura successiva. Così il conto non va mai sotto zero, anche a capitale quasi azzerato | confermata |
| Fine del backtest | Le posizioni aperte non si vendono: il valore finale è a prezzi di mercato e la tassa che si pagherebbe vendendo è riportata a parte | confermata |

## LSTM (incremento 5)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Ingresso | Rendimenti logaritmici della chiusura aggiustata negli ultimi 60 giorni, senza identificativo del titolo. Dall'incremento 29 anche il rendimento relativo di ogni giorno (sezione delle feature in ingresso) | confermata |
| Normalizzazione | Ingressi e obiettivo standardizzati con media e deviazione del solo training | confermata |
| Obiettivo | Rendimento logaritmico da oggi alla chiusura tra h giorni; prezzo previsto = chiusura di oggi × exp(rendimento previsto) | confermata |
| Reti | Una rete per orizzonte (1 e 5 giorni), una per fold | confermata |
| Dati di addestramento | Tutti i titoli, anche non acquistabili, in ogni giorno del training con 60 giorni di storia valida | confermata |
| Validazione | Ferma l'addestramento quando la perdita in validazione smette di scendere | confermata |
| Architettura | 2 strati LSTM da 64 unità, dropout 0,2, Adam, perdita Huber, massimo 50 epoche, stop dopo 5 senza miglioramenti | confermata |
| Iperparametri | Fissi in configurazione, nessuna ricerca automatica in questo incremento | confermata |
| Ripetibilità | Seme 42, una sola rete per fold | confermata |
| Risultati | Errore contro il "prezzo invariato", accuratezza direzionale, information coefficient e backtest con costi e tasse accanto alle strategie di riferimento | confermata |

## GRU (incremento 6)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Dati, obiettivo e validazione | Come l'LSTM: stessi ingressi, normalizzazione, obiettivo, una rete per orizzonte e per fold, stop in validazione, seme 42, stessi risultati | confermata |
| Architettura | 2 strati GRU da 64 unità, dropout 0,2, Adam 0,001, batch 1024, perdita Huber, massimo 50 epoche, stop dopo 5 senza miglioramenti: gli stessi valori dell'LSTM, così il confronto misura solo la cella | confermata |
| Configurazione | Sezione `models.gru` propria, con gli stessi valori dell'LSTM, per poterli cambiare senza toccare l'LSTM | confermata |
| Codice | Stessa rete e stesso addestramento dell'LSTM (`forest.models.recurrent`), cambia solo la cella | confermata |
| Acceleratore | PyTorch ha un kernel MPS dedicato per l'LSTM ma non per il GRU. CPU o MPS si scelgono sul Mac con `scripts/benchmark_device.py`, che controlla anche che MPS dia gli stessi risultati della CPU; il valore va in `models.gru.device` | confermata |

## TFT (incremento 7)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Libreria | Temporal Fusion Transformer di pytorch-forecasting | confermata |
| Ingresso | Come l'LSTM: rendimenti logaritmici della chiusura aggiustata negli ultimi 60 giorni, senza identificativo del titolo e senza variabili di calendario. Tutti i titoli, anche non acquistabili | confermata |
| Normalizzazione | Rendimenti standardizzati con media e deviazione del solo training | confermata |
| Orizzonti | Una rete per fold per entrambi gli orizzonti: prevede i rendimenti giornalieri dei 5 giorni successivi; orizzonte 1 = il primo, orizzonte 5 = la somma dei cinque. Prezzo previsto = chiusura di oggi × exp(rendimento previsto) | confermata |
| Perdita | A quantili (10%, 50%, 90%); la previsione è la mediana | confermata |
| Architettura | Dimensione 32, 2 teste di attenzione, dropout 0,1, Adam con passo 0,001, gradient clipping 0,1, batch da 512 | confermata |
| Epoche | 200 batch scelti a caso per epoca, massimo 30 epoche, stop dopo 5 senza miglioramenti in validazione; si tengono i pesi della miglior epoca | confermata |
| Ripetibilità | Seme 42, una sola rete per fold, iperparametri fissi in configurazione | confermata |
| Mac | MPS con ripiego sulla CPU per le operazioni non supportate, float32, 4 processi per preparare i batch; `scripts/benchmark_tft.py` misura CPU e MPS prima del run completo | confermata |

## DeepAR (incremento 8)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Libreria | DeepAR di pytorch-forecasting, con i dati e l'addestramento comuni al TFT (`pf_data.py`, `pf_train.py`) | confermata |
| Ingresso e obiettivo | Come l'LSTM: rendimenti logaritmici della chiusura aggiustata negli ultimi 60 giorni, senza identificativo del titolo né calendario. Tutti i titoli, anche non acquistabili. Prezzo previsto = chiusura di oggi × exp(rendimento previsto) | confermata |
| Orizzonti | Una rete per fold per entrambi gli orizzonti: DeepAR prevede un giorno alla volta e riusa la propria previsione per il giorno dopo; orizzonte 1 = il primo giorno, orizzonte 5 = la somma dei cinque | confermata |
| Distribuzione | Normale: la rete prevede media e volatilità del rendimento di ogni giorno, e la perdita è la verosimiglianza | confermata |
| Previsione | "Percorso medio": a ogni passo la media prevista diventa l'ingresso del passo dopo, senza campioni casuali. A 1 giorno è la media esatta | confermata |
| Scala | Ogni finestra è divisa per la deviazione standard dei propri 60 rendimenti (senza togliere la media); la rete riceve anche il logaritmo di quella volatilità. Nessuna statistica viene da fuori della finestra | confermata |
| Architettura | 2 strati LSTM da 64 unità, dropout 0,2, Adam con passo 0,001, gradient clipping 0,1, batch da 1024: come l'LSTM, più il clipping degli esempi di pytorch-forecasting | confermata |
| Epoche | Tutto il training a ogni epoca, massimo 50 epoche, stop dopo 5 senza miglioramenti in validazione; si tengono i pesi della miglior epoca. `batches_per_epoch` permette di limitare le epoche come nel TFT | confermata |
| Ripetibilità | Seme 42, una sola rete per fold, iperparametri fissi in configurazione | confermata |
| Mac | MPS con ripiego sulla CPU, float32, 4 processi per preparare i batch; niente compattazione delle sequenze (tutte lunghe uguali) e niente campionamenti per il log durante il training. `scripts/benchmark_deepar.py` misura CPU e MPS prima del run completo | confermata |

## NeuralProphet (incremento 9)

Il codice è pronto; l'addestramento si fa sul Mac dell'utente. Scelte confermate dall'utente il 2 dicembre 2026.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Ingresso e obiettivo | Rendimenti logaritmici giornalieri della chiusura aggiustata, come l'LSTM. Il modello prevede i rendimenti dei prossimi h giorni; prezzo previsto = chiusura di oggi × exp(somma dei rendimenti previsti) | confermata |
| Calendario | Sedute numerate in fila (una seduta = un giorno), senza trend né stagionalità: resta la parte autoregressiva globale (AR-Net) | confermata |
| Rete | AR-Net lineare sugli ultimi 60 rendimenti, un modello globale su tutti i titoli; rendimenti standardizzati con media e deviazione del solo training, uguali per tutti i titoli | confermata |
| Modelli | Uno per orizzonte (1 e 5 giorni) e per fold, come l'LSTM | confermata |
| Addestramento | Perdita Huber, AdamW con il ciclo OneCycle di NeuralProphet, learning rate fisso 0,001 (niente ricerca automatica), batch 1024, massimo 50 epoche, stop dopo 5 senza miglioramenti, si tiene l'epoca migliore; campioni vecchi e recenti con lo stesso peso; seme 42 | confermata |
| Calcolo | CPU anche sul Mac: il modello è piccolo e il tempo va nella preparazione dei dati in Python. MPS si può provare con `--device mps` | confermata |
| Buchi nei dati | Stessa regola dell'LSTM: servono 60 rendimenti validi. Un titolo con una sospensione diventa due serie separate | confermata |

## Filtro di regime BOCPD (incremento 10)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Serie osservata | Rendimento logaritmico giornaliero del FTSE MIB: un solo regime per tutto il mercato | confermata |
| Modello di osservazione | Gaussiano con media e varianza ignote, prior Normale-Gamma inversa debole (media 0, volatilità a priori 1% al giorno) | confermata |
| Hazard | Costante, durata media attesa del regime 250 giorni di borsa | confermata |
| Cosa attiva il filtro | Volatilità del regime corrente oltre 1,5 volte la volatilità storica dell'indice fino a quel giorno. Le regole sul rendimento negativo e sul cambio recente restano per confronto | confermata |
| Cosa fa il filtro | Tutto in liquidità all'apertura successiva, nessun acquisto finché dura lo stress, rientro con la classifica del giorno. Controllo giornaliero anche per l'orizzonte a 5 giorni | confermata |
| Isteresi | Dopo un'uscita si resta fuori almeno 5 giorni di borsa | confermata |
| Dove si applica | Alla classifica di qualunque modello o combinazione, senza riaddestrare; prima prova sul momentum. Online dal 2007, senza parametri stimati sui dati | confermata |
## Combinazioni (incremento 11)

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Punto di partenza | Le previsioni fuori campione già salvate da ogni modello in `artifacts/models/`, senza riaddestrare nulla. Si combinano solo previsioni della stessa finestra e dello stesso orizzonte | confermata |
| Modelli combinati | Tutti e cinque, sia nella media sia nello stacking. Nessuna ricerca del sottoinsieme migliore sul 2012-2024; un sottoinsieme si sceglie a mano con `--models` | confermata |
| Media | Pesi uguali sui rendimenti logaritmici previsti, riconvertiti in prezzo (media geometrica dei prezzi previsti). Un titolo ha la previsione combinata solo se tutti i modelli ne hanno una | confermata |
| Meta-modello dello stacking | Regressione lineare con un peso non negativo per modello, senza intercetta, stimata sui rendimenti meno la media del giorno dei titoli acquistabili (conta la classifica) | confermata |
| Dati dello stacking | Per l'anno di test Y, le previsioni fuori campione dal primo anno di test a Y-1, fino alla fine della validazione (5 giorni di borsa prima del test), solo titoli acquistabili. Riaddestramento annuale. Nel primo anno (2012) pesi uguali | confermata |
| Filtro BOCPD | Il filtro dell'incremento 10, con le sue regole, applicato a ogni modello singolo, alla media e allo stacking, per entrambe le finestre e i due orizzonti, accanto alle stesse strategie senza filtro | confermata |

## Ricerca degli iperparametri (incremento 19)

Intervista del 3 dicembre 2026; obiettivo, anni, dettagli e scelta finale confermati dall'utente il 4 dicembre 2026. Spazi di NeuralProphet, DeepAR e TFT dall'intervista del 4 dicembre 2026. I valori sono nella sezione `tuning` di `configs/default.yaml`.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Ordine | Prima l'LSTM, poi il GRU (stesso codice: basta il lancio sul Mac), NeuralProphet, poi DeepAR, infine TFT. NeuralProphet, DeepAR e TFT entrano con una PR ciascuno | confermata |
| Metodo | Optuna con il campionatore TPE | confermata |
| Spazio di LSTM e GRU | Storia di 20, 60 o 120 giorni; 32, 64 o 128 unità; 1, 2 o 3 strati; dropout 0, 0,2 o 0,4; learning rate 0,0003, 0,001 o 0,003. Batch, perdita, epoche e pazienza restano quelli attuali | confermata |
| Spazio di NeuralProphet | Storia di 20, 60 o 120 giorni; AR-Net lineare o con strati nascosti [32], [32, 32] o [64, 64]; learning rate 0,0003, 0,001 o 0,003; peso dei campioni recenti 1 o 2 (2 è il predefinito di NeuralProphet). Trend e stagionalità restano spenti: in un modello globale sommano lo stesso valore a ogni titolo nello stesso giorno e non cambiano la classifica. Batch, perdita, epoche e pazienza restano quelli attuali | confermata |
| Spazio di DeepAR | Gli stessi valori di LSTM e GRU (storia, unità, strati, dropout, learning rate), più la cella (LSTM o GRU) e la distribuzione (normale o t di Student). pytorch-forecasting non ha la t di Student: la scriviamo noi | confermata |
| Spazio del TFT | Storia di 20, 60 o 120 giorni; dimensione 16, 32 o 64; 1, 2 o 4 teste di attenzione; 1 o 2 strati LSTM (oggi 1, il valore della libreria); dropout 0,1, 0,2 o 0,3; learning rate 0,0003, 0,001 o 0,003. La dimensione delle variabili continue resta 8: l'unico ingresso sono i rendimenti | confermata |
| t di Student in DeepAR | Scritta da noi come le distribuzioni di pytorch-forecasting: la rete prevede centro, scala e gradi di libertà del rendimento di ogni giorno, con i gradi di libertà sempre sopra 2 perché media e varianza restino finite. La previsione resta il "percorso medio": il centro della t è la sua media. Le impostazioni nuove `models.deepar.cell` e `models.deepar.distribution` partono da lstm e normal, e con questi valori le reti e i risultati già salvati sul Mac restano validi | confermata |
| Budget di NeuralProphet, DeepAR e TFT | Le stesse regole di LSTM e GRU: 20 prove, le 3 migliori e l'attuale ripetute con i semi 43 e 44, anni 2014, 2018 e 2021, finestra rolling e orizzonte a 5 giorni. Con 6 parametri 20 prove esplorano poco, ma DeepAR e TFT richiedono già una o due notti ciascuno sul Mac | confermata |
| Budget | 20 prove completate per modello; le 3 migliori si ripetono con i semi 43 e 44. Solo finestra rolling e orizzonte a 5 giorni: i valori scelti valgono anche per l'expanding e per l'orizzonte a 1 giorno | confermata |
| Varianti di struttura | Nuove variabili in ingresso e altre modifiche della rete in un incremento a parte, in parallelo | confermata |
| Obiettivo | Information coefficient medio giornaliero sui titoli acquistabili negli anni di validazione: misura la classifica, che è ciò che usa la strategia. La perdita continua a guidare l'addestramento e lo stop anticipato | confermata |
| Anni | Anni di validazione 2014 (laterale), 2018 (ribasso) e 2021 (rialzo), dei fold rolling con test nel 2015, 2019 e 2022, lontano dai periodi estremi (2011-2012, 2016, 2020, 2022). Si addestra come nel walk-forward e non si legge nulla dopo il giorno prima del test: gli anni di test non entrano mai nella scelta | confermata |
| Dettagli della ricerca | Seme 42. La prova 0 è la configurazione attuale, ripetuta anch'essa con i semi 43 e 44 per un confronto alla pari. Le prove restano in un database sul Mac e un'esecuzione interrotta riparte. Nessuna prova viene fermata in anticipo | confermata |
| Scelta finale | Lo script non cambia la configurazione: mostra la classifica con l'IC medio sui tre semi e la scelta spetta all'utente. I valori scelti vanno in `models.<modello>` e si rifà il walk-forward completo, accanto ai risultati attuali | confermata |
| Esito dell'LSTM | Si adotta la prova 10: storia di 120 giorni, 1 strato da 64 unità, dropout 0, learning rate 0,003. IC medio 0,0764 nel tuning e 0,0757 rifatto con `compare_variant.py`, contro 0,0710 dell'attuale: vince entrambe le volte di più della deviazione tra i semi. 150 giorni (0,0698) e 180 (0,0721, molto variabile tra i semi) non migliorano | confermata |
| Esito del GRU | Resta la configurazione attuale. La migliore (120 giorni, 1 strato da 64, learning rate 0,003) fa 0,0758 contro 0,0744: lo scarto è sotto la deviazione tra i semi (0,0019) e nel 2018 perde. Visto che sull'LSTM 150 e 180 giorni non migliorano, non si provano storie più lunghe per il GRU | confermata |
| Esito di NeuralProphet | Resta la configurazione attuale (60 giorni, rete lineare, learning rate 0,001, peso 1, feature dell'incremento 33): sui tre semi è la migliore, 0,0699 con deviazione 0,0001. Le prove con learning rate 0,0003 fanno 0,0696-0,0697; gli strati nascosti peggiorano sempre (0,025-0,037) | confermata |
| Esito di DeepAR | Si adotta la prova 4: storia di 120 giorni, 3 strati GRU da 64 unità, dropout 0,4, learning rate 0,0003, distribuzione t di Student. IC medio 0,0833 (deviazione tra i semi 0,0047) contro 0,0577 dell'attuale: vince nel 2018 e nel 2021, pari nel 2014. Tutte le 9 prove migliori usano la t di Student. Addestramento circa 3 volte più lento. Finestre più lunghe rifatte con `compare_variant.py`: 150 giorni 0,0792 e 180 giorni 0,0876 contro 0,0833 a 120, scarti sotto la deviazione tra i semi: si resta a 120 (utente, 6 dicembre 2026) | confermata |
| Esito del TFT | Resta la configurazione attuale (60 giorni, hidden 32, 2 teste, 1 strato LSTM, dropout 0,1, learning rate 0,001). La migliore (120 giorni, 2 strati LSTM) fa 0,0630 contro 0,0608: lo scarto è molto sotto la deviazione tra i semi (0,010-0,012), nel 2018 perde e l'addestramento è circa 2 volte più lento | confermata |

## Architettura di LSTM e GRU (incrementi da 20 a 24)

Intervista del 3 e 4 dicembre 2026, confermata dall'utente il 4 dicembre 2026; A3, A2, A4 e A5 confermate lo stesso giorno. Le varianti sono
impostazioni in `models.lstm` e `models.gru` di `configs/default.yaml`.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Perimetro | Solo la rete di LSTM e GRU, che è codice nostro. Niente famiglie nuove di reti; l'architettura di TFT, DeepAR e NeuralProphet la fissano le librerie e le loro dimensioni stanno nel tuning | confermata |
| Ordine | A1 attenzione sulla finestra, A3 due orizzonti in una rete, A2 testa più profonda, A4 collegamenti residui e normalizzazione tra gli strati, A5 lettura bidirezionale. Un incremento per variante, ciascuno con una breve intervista prima del codice | confermata |
| Giudizio | Come una prova del tuning: information coefficient sugli anni di validazione 2014, 2018 e 2021, finestra rolling, orizzonte 5 giorni, iperparametri attuali, semi 42, 43 e 44. Il riferimento è la configurazione attuale con gli stessi anni e semi. Una variante vince se supera l'attuale di più della deviazione tra i semi | confermata |
| Deviazione tra i semi | La maggiore tra quella della variante e quella della configurazione attuale (deviazione standard dell'IC medio di ogni seme) | confermata |
| Interruttori | Ogni variante è un'impostazione spenta di default. Da spenta non cambia né la cache dei risultati di `run_model.py` né la ricerca del tuning già avviata | confermata |
| Decisioni già confermate | Cambiano solo per le varianti che vincono, ciascuna con una conferma esplicita dell'utente | confermata |
| A1, attenzione sulla finestra | `readout: attention`. La rete legge i 60 giorni come oggi; uno strato lineare dà un punteggio allo stato di ogni giorno, i punteggi diventano pesi che sommano a 1 e l'uscita legge l'ultimo stato affiancato alla media pesata degli stati (129 parametri in più con 64 unità). Vale per LSTM e GRU. Affiancata e non al posto dell'ultimo stato (utente, 4 dicembre 2026): nei test la sola media pesata impara il giorno più recente in circa 80 epoche invece di 20 | confermata |
| A1, esito | Confronto sul Mac dell'utente (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44): LSTM IC 0,062 contro 0,040 (deviazione tra i semi 0,002 contro 0,016), GRU 0,063 contro 0,046 (0,003 contro 0,007). Vince su entrambe le celle: `readout: attention` diventa la configurazione attuale di LSTM e GRU (utente, 4 dicembre 2026). Il tuning e il walk-forward completo si fanno con l'attenzione | confermata |
| A3, due orizzonti in una rete | `joint_horizons: true`. Una rete per fold con due uscite, il rendimento a 1 giorno e quello a 5, ciascuno standardizzato per conto suo. Vale per LSTM e GRU | confermata |
| A3, perdita e stop | Somma delle due perdite Huber con lo stesso peso. Lo stop anticipato guarda la somma in validazione e si tiene una sola epoca migliore per entrambe le uscite | confermata |
| A3, campioni | Quelli con entrambi gli obiettivi noti: grazie allo stacco di 5 giorni sono praticamente gli stessi di una rete per orizzonte | confermata |
| A3, quando si adotta | Il vantaggio principale è dimezzare il tempo del Mac: A3 si adotta se su nessuno dei due orizzonti perde più della deviazione tra i semi (la maggiore delle due), invece di dover vincere. Si misura anche l'orizzonte a 1 giorno | confermata |
| A3, rete condivisa | Accesa, `run_model.py` addestra una rete per fold, la salva e la usa per entrambi gli orizzonti, come per TFT e DeepAR | confermata |
| A3, esito | Confronto sul Mac dell'utente con l'attenzione accesa (anni di validazione 2014, 2018, 2021, rolling, semi 42-44). A 5 giorni: LSTM IC 0,055 contro 0,062 (perde oltre il rumore di 0,002), GRU 0,062 contro 0,063 (entro il rumore). A 1 giorno: pari su entrambe le celle. Su entrambe la rete unica perde a 5 giorni: `joint_horizons` resta spenta per LSTM e GRU (utente, 4 dicembre 2026) | confermata |
| A2, testa più profonda | `head_hidden: 64`. Tra lo stato letto dalla rete (con l'attenzione: ultimo stato e media pesata) e l'uscita, uno strato nascosto da 64 unità con ReLU, poi il dropout della rete (oggi 0,2) e l'uscita. `head_hidden: 0` = uscita lineare come prima. Un numero e non una lista: la variante è un solo strato | confermata |
| A2, riferimento e celle | La configurazione attuale (attenzione accesa, una rete per orizzonte), con la regola solita sull'IC a 5 giorni. Confronto sia sull'LSTM sia sul GRU | confermata |
| A2, esito | Confronto sul Mac dell'utente con l'attenzione accesa (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44): LSTM IC 0,045 contro 0,062 (deviazione tra i semi 0,011 contro 0,002), GRU 0,057 contro 0,063 (0,002 contro 0,003). Perde su entrambe le celle: `head_hidden` resta 0 | confermata |
| A4, collegamenti residui e normalizzazione | `residual: true`. Dal secondo strato in poi gli strati sono separati: ognuno somma il suo ingresso (l'uscita dello strato prima) alla sua uscita e normalizza la somma con una LayerNorm, così attenzione e uscita leggono stati normalizzati. Il primo strato resta com'è, perché riceve un solo numero al giorno. Residui e normalizzazione insieme, con un solo interruttore | confermata |
| A4, dropout e un solo strato | Il dropout della rete (oggi 0,2) resta sull'ingresso del secondo strato. Con un solo strato l'interruttore non ha effetto e non dà errore, così il tuning può provare 1 strato | confermata |
| A4, riferimento e celle | La configurazione attuale (attenzione accesa, una rete per orizzonte, uscita lineare), con la regola solita sull'IC a 5 giorni. Confronto sia sull'LSTM sia sul GRU | confermata |
| A4, esito | Confronto sul Mac dell'utente con l'attenzione accesa (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44): LSTM IC 0,052 contro 0,062 (deviazione tra i semi 0,008 contro 0,002), GRU 0,058 contro 0,063 (0,006 contro 0,003). Non vince su nessuna cella: `residual` resta spento | confermata |
| A5, lettura bidirezionale | `bidirectional: true`. Ogni strato legge la finestra in avanti e all'indietro, 64 unità per direzione: lo stato di ogni giorno affianca le due direzioni. La lettura all'indietro parte dall'ultimo giorno della finestra, quindi non guarda nel futuro. Parametri degli strati ricorrenti e tempo circa raddoppiano | confermata |
| A5, ultimo stato e attenzione | L'ultimo stato è lo stato in avanti dell'ultimo giorno affiancato allo stato all'indietro del primo giorno, le due letture complete della finestra. L'attenzione resta com'è, sugli stati delle due direzioni | confermata |
| A5, interruttore | Vero o falso. Non si combina con `residual`: accenderli entrambi è un errore di configurazione | confermata |
| A5, riferimento e celle | La configurazione attuale (attenzione accesa, una rete per orizzonte, uscita lineare, senza residui), con la regola solita sull'IC a 5 giorni. Confronto sia sull'LSTM sia sul GRU | confermata |
| A5, esito | Confronto sul Mac dell'utente con l'attenzione accesa (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44): GRU IC 0,066 contro 0,063 (deviazione tra i semi 0,001 contro 0,003, vince di poco), LSTM 0,062 contro 0,062 (pari). `bidirectional` resta spento per LSTM e GRU: margine sottile e tempo doppio (utente, 4 dicembre 2026). Serie chiusa: l'architettura finale è la rete con l'attenzione, le altre varianti restano spente | confermata |

## Schemi delle architetture (incrementi 25 e 26)

Intervista del 4 dicembre 2026, risposte dell'utente lo stesso giorno, tutte confermate il 4
dicembre 2026. Gli schemi sono in [architetture.md](architetture.md).

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Modelli | Uno schema per ognuno dei cinque modelli di previsione (LSTM, GRU, TFT, DeepAR, NeuralProphet) e una vista d'insieme: dati, modelli, combinazioni, filtro BOCPD, classifica e portafoglio. Il BOCPD non è una rete e compare solo nella vista d'insieme | confermata |
| Dettaglio | Schemi a blocchi con la forma dei dati e i parametri di ogni blocco, etichette in italiano. LSTM e GRU completi, perché sono reti nostre; TFT e DeepAR con i blocchi principali di pytorch-forecasting. I parametri si contano creando le reti, senza addestrarle | confermata |
| Formato | Diagrammi Mermaid in `docs/architetture.md`, collegato dal README: GitHub li disegna da solo e non servono librerie nuove | confermata |
| Iperparametri | Compaiono solo quelli che cambiano la forma della rete: giorni della finestra, unità, strati, ingressi e uscite. Learning rate, batch, epoche, perdita e dropout restano fuori | confermata |
| Tempi | Si disegna subito la configurazione attuale. Gli schemi non si aggiornano a ogni modifica delle reti (tuning, variabili in ingresso): si aggiornano tutti alla fine (utente, 6 dicembre 2026) | confermata |
| LSTM e GRU | Due schemi separati, uno per cella (utente, 4 dicembre 2026) | confermata |
| Incrementi | 25: LSTM e GRU, per fissare stile e dettaglio. 26: TFT, DeepAR, NeuralProphet e vista d'insieme | confermata |

## Feature in ingresso e selezione (incrementi dal 27)

Intervista del 4 dicembre 2026, risposte dell'utente lo stesso giorno. Le impostazioni sono
nella sezione `features` di `configs/default.yaml`, il codice in `src/forest/features.py`.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Modelli | Tutti e cinque. Prima LSTM e GRU, che sono codice nostro (il GRU eredita il lavoro dell'LSTM); poi TFT, DeepAR e NeuralProphet, ciascuno con una propria selezione sul catalogo e non solo con le feature vincenti di LSTM e GRU (utente, 4 dicembre 2026) | confermata |
| Catalogo | Prezzo: volatilità degli ultimi 20 giorni, rendimento degli ultimi 12 mesi (il segnale del momentum di riferimento), distanza dal massimo delle ultime 52 settimane. Relativo: rendimento del giorno meno la media dei titoli dello stesso giorno. Indice: rendimento giornaliero del FTSE MIB. Volumi: volume del giorno rispetto alla mediana dei 20 giorni prima, controvalore mediano degli ultimi 20 giorni. Prezzi del giorno: escursione tra massimo e minimo, salto tra la chiusura di ieri e l'apertura di oggi, rendimento tra apertura e chiusura di oggi. Scala per titolo: i rendimenti della finestra divisi per la volatilità recente del titolo, come in DeepAR | confermata |
| Fuori dal catalogo | Calendario (effetti deboli), identificativo del titolo (impara a memoria i titoli del training), dati di bilancio (Yahoo non ha la storia alla data) | confermata |
| Selezione | Due passi. Filtro rapido, senza reti: IC di ogni feature con il rendimento a 5 giorni sui titoli acquistabili e correlazioni tra feature, solo sul 2007-2013, prima del primo anno di validazione; serve a capire e a togliere i doppioni, non scarta da solo. Poi ablazione per gruppi: ogni gruppo si aggiunge da solo ai rendimenti e si misura col metro del tuning (IC su 2014, 2018 e 2021, rolling, orizzonte 5, semi 42, 43 e 44) contro il riferimento senza feature misurato allo stesso modo; vince se lo supera di più della deviazione tra i semi. Alla fine si provano insieme i vincenti. Niente interruttori dentro Optuna, niente importanza per permutazione | confermata |
| Niente sbirciate nel futuro | Ogni feature del giorno t usa solo dati fino alla chiusura di t. Standardizzazione canale per canale con le statistiche del solo training; medie tra titoli solo sui titoli con un dato quel giorno. Un test controlla che le feature fino a t non cambino se i giorni dopo t non esistono. Dati letti solo con `load_development`: l'holdout resta sigillato | confermata |
| Ingresso di LSTM e GRU | Ogni feature è un canale in più per ognuno dei giorni della finestra. Un campione serve solo se tutti i canali sono noti | confermata |
| Interruttori | Un elenco `features` in `models.lstm` e `models.gru`, vuoto di default: la rete di oggi. Le decisioni "solo la chiusura aggiustata" e "ingresso: i rendimenti" cambiano solo per le feature vincenti, ciascuna con un ok dell'utente | confermata |
| Obiettivo relativo al mercato | Fuori: si resta sulle feature (utente, 4 dicembre 2026) | confermata |
| Incrementi | 27: libreria delle feature e filtro rapido. Il successivo: ingresso a più canali in LSTM e GRU, con l'ablazione fatta da `compare_variant.py`. Poi le ablazioni sul Mac e la scelta con l'ok dell'utente. Infine la selezione propria di TFT, DeepAR e NeuralProphet | confermata |

### Scelte dell'incremento 27

Confermate dall'utente il 4 dicembre 2026.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Formule | Con t il giorno e log il logaritmo naturale. `volatility`: log della deviazione standard degli ultimi 20 rendimenti giornalieri, tutti noti. `momentum`: log(chiusura aggiustata di t / quella di 252 sedute prima). `distance_high`: log(chiusura aggiustata / suo massimo nelle ultime 252 sedute, tutte note), zero o negativa. `relative_return`: rendimento logaritmico del giorno meno la media dei titoli con un rendimento quel giorno. `index_return`: rendimento logaritmico del FTSE MIB, uguale per tutti i titoli. `volume_ratio`: log(1 + volume di t) − log(1 + mediana dei volumi dei 20 giorni prima), finito anche in un giorno senza scambi. `turnover`: log(1 + mediana di chiusura × volume degli ultimi 20 giorni). `range`: log(massimo / minimo). `gap`: log(apertura riportata alla scala aggiustata / chiusura aggiustata di ieri), così lo stacco di un dividendo non sembra un calo. `intraday`: log(chiusura / apertura). I logaritmi accorciano le code di volumi e volatilità prima della standardizzazione delle reti | confermata |
| Campione del filtro rapido | Gli stessi titoli e giorni per tutte le feature: titoli acquistabili, nei giorni del 2007-2013 in cui il rendimento futuro e tutte le feature sono noti. In pratica comincia a fine 2008, perché un titolo diventa acquistabile dopo due anni di storia. Il rendimento a 5 giorni non va mai oltre il 31 dicembre 2013. Giorni con meno di 5 titoli esclusi, come nell'IC del tuning | confermata |
| Indice e relativo nel filtro | Esclusi dal filtro, li giudica solo l'ablazione. Il rendimento dell'indice è uguale per tutti i titoli del giorno e non li ordina; il rendimento relativo ordina i titoli del giorno esattamente come il rendimento del giorno, che le reti leggono già | confermata |

### Incremento 29: ingresso a più canali di LSTM e GRU

Intervista del 4 dicembre 2026 dopo il filtro rapido, risposta dell'utente lo stesso giorno
("ok"). Le impostazioni sono `features` e `input_scale` in `models.lstm` e `models.gru`.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Esito del filtro rapido | `distance_high` esce dal catalogo: dice quasi la stessa cosa del momentum (correlazione di rango 0,74) con un IC un po' più basso (0,029 contro 0,031). Restano nove feature | confermata |
| Ablazione | Sei varianti dell'LSTM, ciascuna confrontata con la configurazione attuale (lettura con l'attenzione) da `compare_variant.py`, nell'ordine: prezzo, giorno, volumi, scala per titolo, indice, relativo. La configurazione attuale è già in cache sul Mac. Il GRU prova solo i gruppi vincenti e la combinazione finale | confermata |
| Scala per titolo | `input_scale: window`, come DeepAR: i rendimenti di ogni finestra e il suo obiettivo si dividono per la deviazione di quei rendimenti, la previsione si riporta alla scala del titolo e il log della deviazione entra come canale in più. `global`, il valore di default, è la rete di oggi | confermata |
| Interruttori | L'elenco `features` (vuoto di default) e `input_scale` (`global` di default). Spenti restano fuori dalle chiavi dei risultati, così cache e studi del tuning restano validi. Non entrano nello spazio di ricerca del tuning | confermata |

| Esito sull'LSTM | Ablazione sul Mac dell'utente il 5 dicembre 2026 (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44; IC medio e, tra parentesi, deviazione tra i semi). Attuale 0,0619 (0,0017); prezzo 0,0521 (0,0026), giorno 0,0602 (0,0009), volumi 0,0488 (0,0012), scala per finestra 0,0572 (0,0027), indice 0,0614 (0,0029), relativo 0,0710 (0,0013). Vince solo il rendimento relativo (+0,0091); giorno e indice pareggiano, gli altri perdono, e restano tutti spenti. La combinazione finale è il solo relativo: `features: [relative_return]` diventa la configurazione attuale dell'LSTM. La ricerca degli iperparametri dell'LSTM, ferma a 2 prove su 20, si rifà con la feature (utente, 5 dicembre 2026) | confermata |
| Esito sul GRU | Ablazione sul Mac dell'utente il 5 dicembre 2026, tutte e sei le varianti come sull'LSTM (stessi anni, finestra, orizzonte e semi). Attuale 0,0631 (0,0025); prezzo 0,0490 (0,0055), giorno 0,0662 (0,0039), volumi 0,0558 (0,0035), scala per finestra 0,0609 (0,0043), indice 0,0728 (0,0027), relativo 0,0744 (0,0014). Vincono il relativo (+0,0113) e l'indice (+0,0097), che sull'LSTM pareggiava; giorno e scala pareggiano, prezzo e volumi perdono. Insieme, relativo e indice fanno 0,0773 (0,0029): +0,0142 sull'attuale e +0,0029 sul solo relativo, appena sopra la deviazione tra i semi. Il margine della coppia sul solo relativo è al limite del rumore e sull'LSTM l'indice pareggiava: per scelta dell'utente il GRU legge, come l'LSTM, il solo rendimento relativo, `features: [relative_return]`. La ricerca degli iperparametri del GRU si fa con questa feature (utente, 5 dicembre 2026) | confermata |

#### Scelte di dettaglio dell'incremento 29

Confermate dall'utente il 5 dicembre 2026.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Deviazione della finestra | Deviazione standard dei rendimenti della finestra stessa (tutti i 60 giorni, divisore n). Una finestra con deviazione zero, un prezzo fermo per tutta la finestra, non ha scala ed è esclusa, in training e in previsione. Il log della deviazione è uguale per tutti i giorni della finestra e si standardizza con le statistiche del training come gli altri canali (DeepAR usa log(deviazione / 2%): dopo la standardizzazione è la stessa cosa) | confermata |
| Cosa si scala per finestra | Solo i rendimenti e l'obiettivo. Le feature hanno la loro standardizzazione canale per canale col training; la rete le mette in relazione con la scala grazie al canale della deviazione | confermata |
| Giorni senza FTSE MIB | Un giorno di borsa senza l'indice (su Yahoo due nel 2006-2024: 31 dicembre 2015 e 27 settembre 2019) tiene il livello del giorno prima: rendimento zero quel giorno. Altrimenti `index_return` avrebbe un buco e ogni buco toglierebbe a tutti i titoli i campioni dei 60 giorni dopo | confermata |
| Chiavi dei risultati | Con le feature accese entrano nella chiave dei risultati anche le finestre delle feature (`volatility_days`, `momentum_days`, `volume_days`): se cambiano, la rete si riaddestra invece di riusare risultati calcolati con finestre diverse | confermata |

### Incremento 33: selezione delle feature di NeuralProphet

Intervista del 5 dicembre 2026, confermata dall'utente lo stesso giorno ("ok"). L'impostazione è
`features` in `models.neuralprophet`.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Ingresso | Ogni feature è un regressore ritardato di NeuralProphet (`add_lagged_regressor`) con la stessa storia dei rendimenti (`lookback_days`, 60 oggi): il modello legge i suoi ultimi 60 valori fino al giorno della previsione, come un canale in più in LSTM e GRU, e se il tuning cambia la storia le feature la seguono. Ogni feature si standardizza con media e deviazione del solo training, uguali per tutti i titoli (NeuralProphet di suo userebbe un'altra scala, tra minimo e 95° percentile). Un giorno conta solo se il rendimento e tutte le feature sono noti: un tratto di un titolo si spezza anche dove manca una feature | confermata |
| Rete delle feature | NeuralProphet passa le feature a una rete separata e somma la sua uscita a quella dell'AR-Net. La rete delle feature ha gli stessi strati dell'AR-Net (`ar_layers`): oggi lineare, e nel tuning un solo parametro invece di due | confermata |
| Ablazione | I cinque gruppi, ciascuno da solo contro la configurazione attuale di NeuralProphet, con `compare_variant.py`: prezzo, giorno, volumi, indice, relativo. Stesso metro di LSTM e GRU (IC su 2014, 2018 e 2021, rolling, orizzonte 5, semi 42, 43 e 44); una variante vince se supera l'attuale di più della deviazione tra i semi. Alla fine si provano insieme i vincenti | confermata |
| Scala per titolo | Non si prova: NeuralProphet standardizza la serie intera, non la singola finestra. L'unico equivalente sarebbe una scala per titolo calcolata sul training, che lascia senza previsioni i titoli quotati dopo il training | confermata |
| Ordine col tuning | Prima la selezione delle feature, poi la ricerca degli iperparametri di NeuralProphet con le feature scelte: accendere una feature cambia i parametri fissi della ricerca, che non è ancora partita | confermata |
| Interruttore | L'elenco `features` in `models.neuralprophet`, vuoto di default: il modello di oggi, con cache e risultati già salvati validi. Si accende solo con le feature vincenti e l'ok dell'utente. Non entra nello spazio del tuning | confermata |
| Strumento del confronto | `compare_variant.py` accetta tutti e cinque i modelli. Li costruisce con la funzione di `tune_model.py`, spostata in `src/forest/models/factory.py`, così le selezioni di DeepAR (incremento 34) e TFT (incremento 35) usano lo stesso script | confermata |
| Esito su NeuralProphet | Ablazione sul Mac dell'utente il 5 dicembre 2026 (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44; IC medio e, tra parentesi, deviazione tra i semi). Attuale 0,0180 (0,0107); prezzo 0,0322 (0,0064), giorno 0,0564 (0,0028), volumi 0,0242 (0,0149), indice 0,0251 (0,0135), relativo 0,0528 (0,0026). Vincono giorno (+0,0384), relativo (+0,0348) e prezzo (+0,0142); volumi e indice pareggiano. I tre vincenti insieme fanno 0,0560 (0,0010), pari al giorno da solo; giorno e relativo, provati insieme su richiesta dell'utente, fanno 0,0699 (0,0001): +0,0135 sul giorno da solo, ben oltre la deviazione tra i semi. NeuralProphet legge i prezzi del giorno e il rendimento relativo, `features: [range, gap, intraday, relative_return]`. La ricerca degli iperparametri di NeuralProphet si fa con queste feature (utente, 5 dicembre 2026) | confermata |

### Incremento 34: selezione delle feature di DeepAR

Intervista del 5 dicembre 2026, confermata dall'utente lo stesso giorno (proposta A per
l'ingresso). L'impostazione è `features` in `models.deepar`.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Come DeepAR legge le feature | Solo nei giorni della finestra, come LSTM e GRU, compreso il giorno t. DeepAR prevede un giorno alla volta e pytorch-forecasting vuole ogni ingresso della finestra anche nei giorni previsti, ma la sera di t le feature dei giorni dopo non si conoscono: le feature sono dichiarate note e la rete le riceve a zero (la media del training, "nessuna informazione") in tutti i giorni previsti, in training come in previsione. Scartate: DeepAR che prevede anche le feature come obiettivi in più (la perdita cambierebbe) e le feature spostate di un giorno che nei giorni previsti ripetono l'ultimo valore (valori che sembrano veri ma non lo sono) | confermata |
| Gruppi e ordine | I cinque gruppi del catalogo, ciascuno da solo contro la configurazione attuale con `compare_variant.py`, nell'ordine: relativo, indice, giorno, prezzo, volumi. Niente scala per titolo: DeepAR divide già ogni finestra per la sua deviazione | confermata |
| Riferimento | La configurazione attuale di DeepAR (60 giorni, 2 strati LSTM da 64, distribuzione normale), da addestrare una volta: per DeepAR non è in cache. La ricerca degli iperparametri di DeepAR, non ancora partita, si fa dopo con le feature scelte. Ogni variante sono 9 reti da circa 4-5 minuti sul Mac: circa 4-5 ore con il riferimento, più i vincenti insieme | confermata |
| Interruttore | L'elenco `features` in `models.deepar`, vuoto di default. Spento resta fuori dalle chiavi dei risultati e dai parametri salvati con le reti: reti, risultati e ricerche già salvati restano validi | confermata |
| Esito | Ablazione sul Mac dell'utente il 5 dicembre 2026 (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44; IC medio e, tra parentesi, deviazione tra i semi). Attuale 0,0491 (0,0059); relativo 0,0518 (0,0083), indice 0,0577 (0,0067), giorno 0,0510 (0,0091), prezzo 0,0511 (0,0101), volumi 0,0368 (0,0077). Vince solo il rendimento del FTSE MIB (+0,0086, 1,3 volte la deviazione tra i semi); relativo, giorno e prezzo pareggiano, i volumi perdono. Con un solo vincente non serve la prova dei vincenti insieme: `features: [index_return]` diventa la configurazione attuale di DeepAR, e la sua ricerca degli iperparametri si fa con questa feature (utente, 5 dicembre 2026) | confermata |

#### Scelte di dettaglio dell'incremento 34

Confermate dall'utente il 5 dicembre 2026.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Giorni senza una feature | In training un giorno entra nella serie di un titolo solo se rendimento e feature sono tutti noti: una feature mancante spezza la serie come un prezzo mancante, anche nei 5 giorni dell'obiettivo (pytorch-forecasting non accetta valori mancanti). In previsione servono rendimento e feature noti in tutti i giorni della finestra | confermata |
| Standardizzazione | Ogni feature è standardizzata con media e deviazione delle righe di training, con lo scaler di pytorch-forecasting. I rendimenti restano divisi per la deviazione della propria finestra, come oggi | confermata |

### Incremento 35: selezione delle feature del TFT

Intervista del 5 dicembre 2026, confermata dall'utente lo stesso giorno ("proposte ok"). Le
impostazioni sono `features` e `input_scale` in `models.tft`.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Ordine col tuning | Prima la selezione delle feature, poi la ricerca degli iperparametri del TFT con le feature scelte: accendere una feature cambia i parametri fissi della ricerca, che non è ancora partita | confermata |
| Ingresso | Ogni feature è una variabile in più dell'encoder accanto ai rendimenti, nota solo fino al giorno della previsione (`time_varying_unknown_reals`): la parte del TFT che guarda i 5 giorni previsti non la vede. La rete di selezione delle variabili del TFT la pesa come gli altri ingressi, quindi l'architettura non cambia. Ogni feature si standardizza con media e deviazione del solo training (lo scaler predefinito di pytorch-forecasting). Un campione serve solo se rendimento e feature sono noti per tutta la finestra: una feature mancante spezza la serie come una sospensione (tabelle comuni con DeepAR in `pf_data.py`, incremento 34) | confermata |
| Scala per titolo | `input_scale: window`, come DeepAR: i rendimenti e l'obiettivo di ogni finestra si dividono per la deviazione standard dei rendimenti della finestra (senza togliere la media), log(deviazione / 2%) entra come ingresso e la previsione torna alla scala del titolo. Le feature restano standardizzate col training. `global`, il valore di default, è la rete di oggi | confermata |
| Ablazione | Tutte e sei le varianti di LSTM e GRU, ciascuna da sola contro il TFT attuale con `compare_variant.py`, nell'ordine: relativo, indice, giorno, scala per titolo, prezzo, volumi. Prima quelle che hanno vinto o pareggiato su LSTM e GRU, così un'interruzione lascia già fatte le più promettenti. Stesso metro (IC su 2014, 2018 e 2021, rolling, orizzonte 5, semi 42, 43 e 44); una variante vince se supera l'attuale di più della deviazione tra i semi; alla fine si provano insieme i vincenti. Il TFT attuale e le sei varianti sono 63 reti, circa 10-11 ore sul Mac; saltare prezzo e volumi, che hanno perso su LSTM e GRU, avrebbe risparmiato 3-4 ore ma tolto al TFT la selezione propria su tutto il catalogo | confermata |
| Pesi interni del TFT | La rete di selezione delle variabili non decide: i suoi pesi dicono quanto la rete usa una variabile, non se migliora la classifica. Decide l'ablazione | confermata |
| Interruttori | L'elenco `features` (vuoto di default) e `input_scale` (`global` di default) in `models.tft`. Spenti restano fuori dalle chiavi dei risultati e dai parametri salvati con le reti, così cache e reti già addestrate restano valide. Si accendono solo con le feature vincenti e l'ok dell'utente. Non entrano nello spazio del tuning | confermata |
| Coda sul Mac | Le ablazioni del TFT, le più lente, si lanciano per ultime: dopo le ricerche di LSTM e GRU e le ablazioni di NeuralProphet e DeepAR | confermata |
| Esito sul TFT | Ablazione sul Mac dell'utente, risultati del 6 dicembre 2026 (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5, semi 42-44; IC medio e, tra parentesi, deviazione tra i semi). Attuale 0,0608 (0,0124); relativo 0,0626 (0,0052), indice 0,0607 (0,0068), giorno 0,0656 (0,0037), scala per finestra 0,0622 (0,0033), prezzo 0,0540 (0,0016), volumi 0,0632 (0,0025). Nessuna variante vince: il TFT attuale varia molto tra i semi, e nessun guadagno supera quella deviazione; il migliore, giorno (+0,0047), pareggiava già su LSTM e GRU. Il TFT resta sui soli rendimenti: `features: []` e `input_scale: global`. La ricerca degli iperparametri del TFT si fa con questi ingressi (utente, 6 dicembre 2026) | confermata |

## Calcolo e codice

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Macchina | Mac M2 Pro, 16 GB di memoria unificata, accelerazione MPS | confermata |
| Device dei modelli | MPS per LSTM, GRU, TFT e DeepAR, scelto dall'utente il 3 dicembre 2026 dopo i benchmark sul Mac (`models.<modello>.device: mps`); NeuralProphet resta sulla CPU | confermata |
| Test e configurazione | I test non impediscono di cambiare un'impostazione: se lo fanno, sono sbagliati i test (utente, 3 dicembre 2026). I test fanno i conti con una copia fissa, `tests/config.yaml`, verso cui `tests/conftest.py` indirizza tutti i caricatori; di `configs/default.yaml` controllano solo che sia valido | confermata |
| Modalità paper nei test | Unica eccezione alla regola precedente: un test controlla che `live.mode` in `configs/default.yaml` sia `paper`, a guardia della regola fissa sui soldi veri | confermata |
| Addestramento dei modelli | In locale sul Mac dell'utente, non nel cloud. Il cloud scrive il codice e fa solo prove brevi | confermata |
| Linguaggio | Python 3.12 (dal 3 dicembre 2026: è la più recente supportata da NeuralProphet), dati in Parquet, test con pytest | confermata |
| Ambiente Python | uv: Python 3.12 in `.python-version`, librerie bloccate in `uv.lock` versionato (macOS arm64 e Linux x86_64), torch da PyPI. Gruppi di dipendenze `dev` e `models`, installati entrambi da `uv sync`; CI e cloud saltano `models`. Comandi con `uv run`, pip non più documentato | confermata |
| Processo | Una PR per incremento, approvata dall'utente | confermata |
| Vecchio codice | Eliminato, resta nella storia git | confermata |
| Nomi dei file di risultato | Gli script di un solo modello (`run_model.py`, `tune_model.py`, `compare_variant.py`) scrivono file che cominciano con il nome del modello e un trattino basso, per il resto come prima: `lstm_summary_residual-true.csv`, `gru_trading_metrics.csv`. Le operazioni non ripetono il modello: `lstm_trades_rolling_h5.csv`. `results.csv`, `study.db` e `seeds.csv` salvati prima si rinominano da soli alla prima esecuzione, senza riaddestrare nulla; gli altri file già scritti restano col nome vecchio. Riferimenti, combinazioni, filtro di regime, report dei dati e pipeline live non cambiano (utente, 4 dicembre 2026) | confermata |

## Trading giornaliero con Directa (incrementi 14-18)

Scelte confermate dall'utente il 2 dicembre 2026 ("ok" alle proposte dell'intervista, più la
regola sul passaggio ai soldi veri).

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Soldi veri | Si va live solo dopo la conferma esplicita dell'utente, e non prima della validazione sull'holdout (incremento 13) e di un riaddestramento finale dei modelli. Fino ad allora tutto si prova su dati finti o di sviluppo, con il broker simulato | confermata |
| Collegamento a Directa | Tramite Darwin aperto e collegato sul Mac, con le porte locali dell'API (10002 ordini, 10001 prezzi, 10003 storico). Nessuna credenziale nel codice o nel repository: l'accesso è il login su Darwin, fatto a mano dall'utente, senza login automatico. Nessun ordine reale dal cloud | confermata |
| Modalità | `paper` (broker simulato, predefinita), `confirm` (ordini veri dopo il sì dell'utente), `auto` (ordini veri senza conferma). L'automatica richiede due chiavi: `live.mode: auto` in configurazione e `--auto` nel comando | confermata |
| Orari | La pipeline gira la sera dopo le 18:30 sui dati del giorno; la conferma arriva la sera o la mattina; gli ordini partono tra le 8:30 e le 8:55 per l'asta di apertura, come il backtest (decisione sulla chiusura, esecuzione all'apertura) | confermata |
| Ordini | Solo ordini limite validi un giorno: acquisto al massimo +1% sulla chiusura, vendita al minimo -1%. Quelli non eseguiti scadono a fine giornata | confermata |
| Dati | Yahoo, la stessa fonte dei modelli, in una cartella `data/live/` separata dallo sviluppo (incremento 18). Darwin serve solo per ordini, portafoglio e liquidità, senza abbonamento ai dati | confermata |
| Limiti | Tarati su 1.000 € dal 4 dicembre 2026 (prima su 10.000 €, con 1.500 € e 10.000 €): al massimo 1.200 € per ordine, 20 ordini e 2.400 € di controvalore al giorno; acquisti solo con la liquidità disponibile, vendite solo di azioni possedute; blocco se i dati non sono dell'ultima seduta, se un titolo ordinato si è mosso più del 25% in un giorno o se la quantità supera l'1% del volume medio | confermata |
| Kill switch | Un comando annulla gli ordini aperti e crea un file di blocco: finché esiste non parte nulla, in nessuna modalità. Si toglie solo a mano | confermata |
| Niente doppioni | Ogni ordine ha un identificativo fisso (giorno, lato, titolo) e va nel registro sul Mac prima dell'invio. Un ordine già noto al registro o al broker non si rimanda mai | confermata |
| Riconciliazione | Ogni giorno si parte dal portafoglio vero letto da Directa; se non coincide con quello atteso la pipeline si ferma e lo segnala (incremento 15) | confermata |
| Conferma | Un comando nel terminale del Mac mostra gli ordini proposti (titolo, lato, quantità, limite, controvalore, motivo) e chiede sì o no per il blocco intero. Tutto finisce in un log giornaliero | confermata |
| Strategia | La pipeline accetta qualunque classifica; quale modello o combinazione va live si sceglie sui risultati degli incrementi 12 e 13. Per le prove si usa un ETF sul FTSE MIB comprato e tenuto, che non richiede training (scelto il 4 dicembre 2026 al posto del momentum, incremento 28) | confermata |
| Avvisi | Se Darwin non è collegato la pipeline non fa nulla e manda una notifica di macOS (incremento 17) | confermata |
| Incrementi | 14 pipeline in simulazione; 15 Darwin in sola lettura e riconciliazione; 16 ordini veri in modalità conferma, primo test con una sola azione e solo con l'ok dell'utente; 17 modalità automatica e avvio pianificato sul Mac; 18, dopo l'incremento 13, dati veri e reti riaddestrate fino a oggi | confermata |

### Scelte dell'incremento 14

Capitale confermato dall'utente il 3 dicembre 2026, le altre scelte il 4 dicembre 2026.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Capitale gestito | 1.000 €, configurabile in `live.capital_eur` (confermato il 3 dicembre 2026; prima 10.000 €): il portafoglio si divide su min(valore del conto, capitale) per il numero di titoli, quindi la pipeline non gestisce mai più di questa cifra anche se il conto ne ha di più | confermata |
| Strategia e orizzonte di prova | Momentum a 12 mesi, ribilanciato ogni 5 sedute. Sostituita il 4 dicembre 2026 dall'ETF comprato e tenuto (incremento 28) | sostituita |
| Quantità decise la sera | Ogni acquisto deve starci nella liquidità nel caso peggiore: tutti gli acquisti al loro limite, tutte le vendite al loro limite, meno commissioni e tassa sulla plusvalenza senza zainetto. Le ultime entrate in classifica che non ci stanno si riducono, come nel backtest all'apertura | confermata |
| Violazione di un limite | Blocca tutti gli ordini del giorno, non solo quello sbagliato | confermata |
| Ordini non eseguiti | Se un ordine non viene eseguito (apertura oltre il limite, liquidità, kill switch) o la proposta viene rifiutata, il ribilanciamento si ripete alla seduta successiva con la classifica di quel giorno | confermata |
| Prove | `live.data: replay`: la pipeline gira su un giorno passato dei dati di sviluppo (al massimo il 18 dicembre 2024), con `load_development`. L'holdout resta sigillato | confermata |
| Stato sul Mac | Registro, proposte, log, conto simulato e file STOP in `~/forest-live`, fuori dal repository; `paper/` e `directa/` separati | confermata |

### Directa in sola lettura (incremento 15)

Scelte confermate dall'utente il 2 dicembre 2026; liquidità usata, fine delle liste e ripiego senza FLOWPOINT il 3 dicembre 2026.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Conto condiviso | La pipeline gestisce solo le posizioni che ha comprato lei (registro `~/forest-live/directa/managed.json`), non vende mai il resto e usa al massimo `capital_eur` della liquidità per azioni | confermata |
| Client | Scritto nel progetto, senza librerie esterne, solo sulla porta ordini 10002. In questo incremento accetta solo comandi di lettura (DARWINSTATUS, INFOAVAILABILITY, INFOACCOUNT, INFOSTOCKS, ORDERLIST, ORDERLISTPENDING, TABLELIST, TABLE): l'unica impostazione permessa è `FLOWPOINT TRUE`; ogni altro comando, compresi CLOSEDARWIN e le altre impostazioni, viene rifiutato prima di arrivare a Darwin. Solo indirizzi di questo computer | confermata |
| Test | Un Darwin finto (server locale che parla lo stesso protocollo): la CI non tocca la rete né Directa | confermata |
| Ticker | Codice Directa = ticker Yahoo senza ".MI", con eccezioni in `live.directa.ticker_overrides`. `check-directa` elenca i titoli dell'universo con codice Euronext diverso, candidati alle eccezioni | confermata |
| Riconciliazione | Se un titolo gestito ha nel conto un numero di azioni diverso da quello del registro (venduto o comprato a mano, raggruppamento, ordine non visto), la pipeline si ferma e lo segnala. Un titolo tenuto sia dalla pipeline sia a mano conta come differenza | confermata |
| Prova sul Mac | `scripts/live.py check-directa` legge stato di Darwin, liquidità, portafoglio, ordini e tabelle dei titoli senza mandare ordini, e salva la conversazione (codice conto mascherato) in `~/forest-live/directa/` | confermata |
| Liquidità usata | Il primo valore di AVAILABILITY (liquidità per azioni senza leva). INFOACCOUNT si mostra soltanto: nella documentazione la sua liquidità non coincide con AVAILABILITY | confermata |
| Fine delle liste | Alla connessione il client manda `FLOWPOINT TRUE` (`live.directa.flowpoint`): Darwin racchiude le liste tra una riga BEGIN e una riga END, e una lista senza END è un errore. Il portafoglio vuoto e la lista ordini vuota arrivano come errori 1018 e 1019 | confermata |
| FLOWPOINT non confermato | Se Darwin non risponde `FLOWPOINT;TRUE`, il client chiude le liste dopo mezzo secondo di silenzio (`idle_seconds`) e `check-directa` lo segnala come problema | confermata |

### Strategia di prova: ETF sul FTSE MIB (incremento 28)

L'utente ha scelto il 4 dicembre 2026 un buy and hold dell'ETF Amundi FTSE MIB Acc, solo per
provare la pipeline (prima in simulazione). La strategia vera si sceglie a parte. Tutte le scelte
confermate il 4 dicembre 2026.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Strategia di prova | `live.strategy: buy_and_hold` con `live.hold: [MIBA.MI]`: la pipeline compra l'ETF con tutto il capitale (nel caso peggiore, come le azioni) e non lo vende mai. A ogni controllo compra solo ciò che manca, per esempio dopo un ordine non eseguito | confermata |
| ETF | Amundi FTSE MIB UCITS ETF Acc (FR0014002H76), codice MIBA: accumula i dividendi, quota da circa 16 € a fine 2024, fondo da 87 milioni, TER 0,35%. Scelto contro iShares FTSE MIB Acc (CSMIB, quota da circa 160 €) e Amundi FTSE MIB Dist (ETFMIB, distribuisce i dividendi) | confermata |
| Dati dell'ETF | `data.etfs: [MIBA.MI]`: scaricato da Yahoo accanto alle azioni (anche da solo, con `download_data.py --etfs-only`) e sigillato allo stesso modo: la copia completa in `data/holdout/`, lo sviluppo fino al 18 dicembre 2024. Nessuna pulizia. Storico dal 19 aprile 2021, quindi il replay ha senso dal 2022 | confermata |
| Tobin tax | Gli ETF non la pagano: si applica alle azioni di società italiane, non alle quote di fondi. Commissioni e tassa sulle plusvalenze come per le azioni | confermata |
| Limite sul volume | La regola dell'1% del volume medio non vale per gli ETF: la loro liquidità viene dai market maker, non dagli scambi in borsa (MIBA scambia in media circa 2.700 quote al giorno, e 60 quote sarebbero già oltre l'1%) | confermata |
| Acquistabile | Un ETF è acquistabile in ogni seduta in cui ha un prezzo: i filtri di liquidità e storia delle azioni non valgono | confermata |

## Allocazione tra i titoli previsti in rialzo (incremento 30)

L'utente non è convinto della top 10 a pesi uguali ribilanciata. Dal 5 dicembre 2026 la strategia
è: ogni sera la previsione gira su tutti i titoli e il capitale si ripartisce tra quelli previsti
in rialzo, mai su un titolo solo. Le scelte confermate sono del 5-7 dicembre 2026.

### Periodi e ruoli

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Periodo di scelta | 2012-2021: si scelgono modello, finestra e avversione al rischio sulle previsioni fuori campione già salvate. Nessuna scelta su modelli, iperparametri, architetture e feature ha usato dati dopo il 2021 | confermata |
| Periodo di verifica | 2022-2024: solo la strategia scelta (`allocation.chosen`), senza ritocchi. Poi l'holdout una volta sola, nell'incremento 13 | confermata |
| Orizzonti | La previsione a 1 giorno decide; quella a 5 giorni è solo misurata, per informazione. Dall'8 dicembre 2026 si prova il contrario (riga sotto) | confermata |
| Esito con la previsione a 1 giorno | Nessun vantaggio dalle previsioni sul 2012-2021. Con avversione 100 e 10.000 € la mediana è 32.252 €, contro 22.829 € dell'ETF, ma con ordini in 10 giorni su 10 anni: è un paniere comprato e tenuto. Gli stessi titoli a pesi uguali, comprati nel 2012 e tenuti, senza costi, arrivano a 36.575 €. Dalla chiusura i modelli ordinano bene i titoli, ma dall'apertura del giorno dopo tutti i decimi di previsione rendono meno di zero: il movimento previsto avviene di notte. Nessuna strategia scelta per la verifica | confermata |
| Prova a 5 giorni | Sul periodo di scelta decide la previsione a 5 giorni e quella a 1 giorno è solo misurata (`allocation.horizon_days: 5`). A 5 giorni i costi e la notte persa pesano meno: per LSTM e DeepAR i decimi dal 6° al 9° rendono dallo 0,2 allo 0,46% in 5 giorni anche dall'apertura | confermata |
| Esito con la previsione a 5 giorni | Va un po' peggio che a 1 giorno. Gli stessi titoli a pesi uguali, senza costi, portano 10.000 € a 35.462 €; con avversione 100 lo battono solo il 17% delle strategie, e la mediana è 28.874 €. Il TFT ad avversione 1 arriva a 45.166 €, ma metà del guadagno lordo viene da pochi titoli (Sesa e Reply, saliti di 22 e 49 volte), con 14.500 € di costi e un calo massimo del 69%; con 1.000 € resta sotto il riferimento | confermata |
| Esito dell'incremento | Nessuna strategia scelta e nessuna verifica sul 2022-2024: le previsioni attuali non hanno un vantaggio che sopravviva ai costi. Lo strumento resta per i modelli futuri. L'utente ha scelto l'8 dicembre 2026 di tornare ai modelli, a partire da cosa devono prevedere | confermata |
| Riferimento a pesi uguali | Tutti i titoli acquistabili in parti uguali, riequilibrati a fine mese, senza costi (come la strategia di riferimento dell'incremento 4), sullo stesso periodo. Sono gli stessi titoli quotati oggi, quindi mostra quanto di un risultato viene dall'universo e non dalle previsioni. L'ETF resta, ma contiene anche i titoli usciti dal listino | confermata |

### Regole della strategia

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Quando si cambia | Si tiene ciò che conviene ancora, controllando ogni sera; si cambia solo se conviene: il portafoglio passa ai pesi nuovi solo se il guadagno previsto supera il costo degli ordini. Niente acquisto e vendita nella stessa giornata | confermata |
| Liquidità | Sempre tutto investito: niente liquidità residua, a parte i resti delle azioni intere | confermata |
| Pesi | Markowitz solo long: massimizza il rendimento previsto meno avversione/2 × varianza. Diversificazione lasciata all'ottimizzazione, con un tetto del 50% per titolo | confermata |
| Commissioni | Tre profili a confronto: 5 € per eseguito; a scalare 8, 7, 6, 5, 4 €, poi 3 € dal 6° al 25° eseguito, 2 € dal 26° al 50°, 1,5 € dal 51°; 1,9‰ con minimo 1,5 € e massimo 18 € (l'attuale). Il conteggio degli eseguiti riparte ogni giorno. Tobin tax 0,2% sugli acquisti di azioni, tasse come nell'incremento 4 | confermata |
| Capitali | 1.000 € e 10.000 € | confermata |
| Riferimenti | Un ETF sul FTSE MIB comprato all'inizio del periodo e tenuto fino alla fine; la top 10 attuale per confronto. Momentum e filtro BOCPD non entrano nel confronto | confermata |
| Misure | L'IC resta per i confronti rapidi tra modelli. In più: taratura per decili (rendimento previsto contro realizzato, dalla chiusura e dall'apertura del giorno dopo), quanti segnali superano il costo di andata e ritorno, quante volte vanno davvero oltre e il rendimento medio netto dall'apertura. La scelta finale si fa sul backtest netto | confermata |
| Loss dei modelli | Invariate per ora | confermata |
| Stop loss e take profit | Stop loss obbligatorio, take profit eventuale: incremento 31, con la sua intervista | confermata |
| Modello del gap | Apertura contro chiusura precedente: incremento 32, solo dopo l'ok a cambiare la regola confermata "i modelli usano solo la chiusura" | confermata |

### Scelte tecniche proposte

| Decisione | Valore | Stato |
|-----------|--------|-------|
| ETF di riferimento | iShares FTSE MIB UCITS ETF Acc (CSMIB.MI, IE00B53L4X51), aggiunto a `data.etfs`: quotato dal 2010, mentre MIBA esiste solo dall'aprile 2021. Niente Tobin tax. 10.000 € diventano 22.851 € nel 2012-2021 e 14.174 € nel 2022-2024 (prezzi Yahoo, prima delle tasse) | da confermare |
| Covarianza | Rendimenti logaritmici giornalieri dell'ultimo anno (252 sedute), con almeno 200 rendimenti validi per comprare un titolo. Spinta per metà verso le sole varianze (shrinkage 0,5) per stabilità | da confermare |
| Avversione al rischio | Si provano 1, 10 e 100 sul periodo di scelta e se ne tiene una | da confermare |
| Rischio sull'orizzonte | Il rischio è la varianza sui giorni dell'orizzonte che decide: covarianza giornaliera per 5 con la previsione a 5 giorni. Così un'avversione al rischio vale lo stesso su ogni orizzonte | da confermare |
| Guadagno previsto | Valore del portafoglio × differenza di utilità (rendimento previsto meno la penalità di rischio dell'ottimizzatore) tra i pesi ottimi e quelli attuali. Costo: commissioni del profilo contate in ordine, vendite prima, più Tobin tax sugli acquisti | da confermare |
| Come si cambia | Quando conviene si passa a tutti i pesi ottimi, aggiustamenti piccoli compresi (il loro costo entra nel conto). La prima sera si investe sempre | da confermare |
| Ordini | Decisi con la chiusura, eseguiti all'apertura del giorno dopo, vendite prima. Quantità in azioni intere sulla chiusura; ciò che non entra resta in liquidità. Un acquisto non eseguito decade, una vendita senza prezzo aspetta il giorno dopo | da confermare |
| Titoli non più acquistabili | Escono dai pesi ottimi e si vendono alla prossima mossa che conviene | da confermare |
| Dividendi | Restano in liquidità fino alla prossima mossa | da confermare |
| Fonti delle previsioni | Ogni modello con le previsioni complete, più la media dei modelli (come nell'incremento 11) | da confermare |
| Top 10 di confronto | Solo con il profilo attuale (1,9‰), ribilanciata ogni giorno sulla previsione a 1 giorno | da confermare |
| Soglia dei segnali | 0,58%: 1,9‰ in acquisto, Tobin tax 0,2%, 1,9‰ in vendita, con ordini sopra 790 € | da confermare |

## Obiettivo dall'apertura di domani (incremento 36)

L'incremento 30 ha mostrato che dalla chiusura i modelli ordinano bene i titoli, ma il movimento
previsto avviene di notte: comprando all'apertura del giorno dopo non resta nulla che paghi i
costi. Nell'intervista dell'8 dicembre 2026 l'utente ha scelto che i modelli imparino il
rendimento che si può davvero incassare comprando all'apertura di domani, sugli orizzonti 5 e 10,
con tutti i modelli uno dopo l'altro; il criterio per fermarsi si decide dopo i primi risultati.

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Obiettivo | log(chiusura aggiustata tra h giorni / apertura aggiustata di domani). Apertura aggiustata = apertura × chiusura aggiustata / chiusura dello stesso giorno, così un dividendo non è una perdita. Il prezzo previsto resta la chiusura di oggi × exp(rendimento previsto), e tutte le misure lo confrontano con la chiusura di oggi × il rendimento realizzato dall'apertura (`target.kind: from_open`; `close_price` resta per confrontare con i risultati di prima) | da confermare |
| Ingressi | Restano le chiusure aggiustate e le feature di ogni modello: l'apertura entra solo nell'obiettivo | da confermare |
| Orizzonti | 5 e 10 giorni, testati separatamente; l'orizzonte di 1 giorno esce | confermata |
| Modelli | Tutti e cinque, uno dopo l'altro | confermata |
| LSTM e GRU | Imparano l'obiettivo esatto (prima PR) | da confermare |
| DeepAR, TFT e NeuralProphet | Prevedono i rendimenti giornalieri da chiusura a chiusura e li sommano, senza vedere l'apertura: la previsione dall'apertura è la somma dal giorno 2 al giorno h, e resta fuori solo la seduta di domani. L'addestramento non cambia (seconda PR) | da confermare |
| Distacco del walk-forward | 10 giorni di borsa tra training, validazione e test, almeno l'orizzonte più lungo | da confermare |
| Holdout | Resta il sigillo con 5 giorni di distacco. Il controllo "distacco dell'holdout di almeno l'orizzonte più lungo" esce: lo sviluppo non legge l'holdout, quindi gli ultimi 10 giorni dello sviluppo restano semplicemente senza obiettivo | da confermare |
| Iperparametri | Restano quelli del tuning (incremento 19, scelti sull'orizzonte 5 con l'obiettivo dalla chiusura) | da confermare |
| Previsioni salvate | In `artifacts/models_from_open/`, separate da quelle dalla chiusura in `artifacts/models/`: le une non si leggono mai al posto delle altre | da confermare |
| Allocazione | Decide la previsione a 5 giorni, quella a 10 è misurata per informazione (`allocation.info_horizon_days: 10`) | da confermare |
| Criterio per fermarsi | Da decidere dopo i primi risultati | da confermare |

## Basi delle serie storiche (incremento 37)

Intervista del 10 dicembre 2026, risposte dell'utente lo stesso giorno. Il documento è
[serie-storiche.md](serie-storiche.md).

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Forma | Un documento nel repository con teoria, confronto con i dati e lacune ordinate per importanza, con una PR | confermata |
| Livello | Tecnico e completo: definizioni precise, formule dove servono, nessuna semplificazione non necessaria | confermata |
| Verifiche | Test statistici leggeri sui dati di sviluppo del Mac (mai l'holdout) e sulle previsioni già salvate, nessuna rete addestrata | confermata |
| Ambito | Anche la parte trasversale: titoli insieme, correlazioni che cambiano nel tempo | confermata |
| Esito | Solo diagnosi: per ogni lacuna una proposta di incremento, nessun cambio al codice; le proposte le decide l'utente | confermata |
| Prove | Richiesta dell'utente dopo la PR #76: ogni affermazione del documento va provata. Le prove stanno dentro `serie-storiche.md`: in fondo a ogni sezione del capitolo 4 un riquadro apribile con metodo e risultati, scritto da `scripts/check_time_series.py`, che le ricalcola dai dati (richiesta dell'utente del 10 dicembre, testo modificato dopo la PR #77); formule e affermazioni sul codice nella sezione 8. Lo script e il modulo `forest.series_checks` (con test) sono nel repository; nuovo gruppo di dipendenze `analysis` (statsmodels, arch). La pipeline dei modelli non cambia | confermata |

## Apertura e chiusura negli ingressi (incremento 39)

Con l'obiettivo dall'apertura di domani i modelli leggono ancora solo i rendimenti da chiusura a
chiusura. L'utente ha chiesto, il 15 dicembre 2026, di dare ai modelli anche l'apertura: il
rendimento del giorno si divide nel gap della notte e nell'intraday. Intervista e risultati in
[incremento-39-note.md](incremento-39-note.md).

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Perimetro | Solo l'LSTM, orizzonte 5, dati di sviluppo, con `compare_variant.py` contro l'LSTM attuale con l'obiettivo dall'apertura; il riferimento si riaddestra perché in cache c'è solo quello con l'obiettivo dalla chiusura. Il GRU si prova solo se l'LSTM vince (utente, 15 dicembre 2026) | confermata |
| Come entra l'apertura | Il rendimento del giorno è sostituito dalle sue due parti, gap della notte e intraday: stessa informazione, divisa tra notte e giorno. Scartate per scelta dell'utente: le due parti accanto al rendimento, e le due parti meno la media dei titoli del giorno | confermata |
| Regola "i modelli usano solo la chiusura" | Cambia per l'LSTM solo se la variante vince; allora si aggiornano le righe "Dati usati dai modelli" ed "Esecuzione". Il modello del gap (incremento 32) resta separato: lì il gap è da prevedere, qui è un ingresso | confermata |
| Qualità delle aperture | I dati non si toccano. I conteggi stanno nella nota dell'incremento e `scripts/check_open_quality.py` li rifà: errori evidenti rari, circa 3-4 giorni acquistabili su 100 con l'apertura copiata dalla chiusura di ieri, di più sui titoli poco liquidi | confermata |
| Criterio | La variante vince se supera l'IC attuale di più della deviazione tra i semi, come nell'incremento 29. Se vince, prima di accenderla un `run_model.py` completo per vedere se il decile più alto dall'apertura si avvicina al costo di andata e ritorno (0,58%); se perde, l'incremento si chiude con l'esito | confermata |
| Esito | Confronto sul Mac del 16 dicembre 2026 (anni di validazione 2014, 2018, 2021, rolling, orizzonte 5 dall'apertura, semi 42-44; IC medio e, tra parentesi, deviazione tra i semi): attuale 0,0730 (0,0026), `split_return` 0,0725 (0,0010), −0,0005: pari. La variante perde nel 2014 (0,0756 contro 0,0820) e nel 2018 (0,0709 contro 0,0728), vince nel 2021 (0,0710 contro 0,0643). Non vince: niente backtest completo, niente GRU. L'LSTM resta com'è (`split_return: false`) e la regola "i modelli usano solo la chiusura" non cambia; l'interruttore resta nel codice, spento. Chiuso così dall'utente il 16 dicembre 2026 | confermata |

### Scelte di dettaglio dell'incremento 39

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Interruttore | `split_return` in `models.lstm` e `models.gru`, `false` di default. Spento resta fuori dalle chiavi dei risultati, quindi reti, risultati e ricerche già salvati restano validi. Non entra nello spazio del tuning | confermata |
| Formule | Quelle di `gap` e `intraday` del catalogo (incremento 27): gap = log(apertura × chiusura aggiustata / chiusura, tutto di oggi, / chiusura aggiustata di ieri), così un dividendo non sembra un calo; intraday = log(chiusura / apertura). La loro somma è esattamente il rendimento del giorno | confermata |
| Feature in ingresso | Restano come sono, dopo i due canali: per l'LSTM il rendimento relativo, che resta calcolato sulla chiusura | confermata |
| Scala | `split_return` solo con `input_scale: global`: la scala per finestra divide il canale del rendimento per la sua deviazione, e con due canali non c'è un rendimento da dividere | confermata |

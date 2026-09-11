# Quanto vale il query routing su NFCorpus, prima di qualsiasi modello

> Bozza di sezione per la tesi. I numeri marcati **[M]** sono misurati e
> definitivi; quelli marcati **[G]** derivano dal modello gaussiano e vanno
> riletti dall'output di `evaluation/routing_ceiling.py` sui dati reali —
> qui sono riportati dal calcolo preliminare, che usava una stima robusta
> della deviazione standard anziché quella campionaria, per cui differenze
> nella terza cifra sono attese.
>
> Riproduzione:
> ```
> python -m evaluation.routing_ceiling \
>     --labels ./labeled_queries_test.parquet \
>     --reliability 0.386 \
>     --observed ./results/routing_observed.csv
> ```

## Il problema

I router valutati su NFCorpus non superano il retriever denso: il migliore
guadagna +0.0027 di nDCG@10 su un valore base di 0.4072, con p = 0.49 al
test di Wilcoxon appaiato **[M]**. Presa da sola, questa è una constatazione
priva di contenuto: non distingue fra "i modelli sono inadeguati" e "non
c'era niente da guadagnare".

Questa sezione misura il secondo corno dell'alternativa. Tutte le quantità
che seguono si calcolano dai soli giudizi di rilevanza e dalle prestazioni
dei due bracci di retrieval: nessuna dipende dai modelli addestrati.

Definiamo il **gap** di una query come

    gap = nDCG@10(BM25) − nDCG@10(E5)

e il **gain** di un router come il guadagno medio per query rispetto alla
baseline che manda tutto al retriever denso. Poiché le query lasciate al
denso non contribuiscono per costruzione,

    gain = (1/n) · Σ_{query dirottate} gap

## 1. La decisione è asimmetrica

Sulle 216 query di test **[M]**:

| | query | margine medio | margine mediano |
|---|---|---|---|
| vince BM25 | 91 (42%) | 0.1332 | 0.0998 |
| vince E5 | 125 (58%) | 0.1637 | 0.1356 |

Il retriever denso vince più spesso **e** con margini più ampi; l'asimmetria
della distribuzione (skew −0.426, gap medio −0.0386) riflette la coda lunga
delle sue vittorie larghe.

Le due cose si compongono in uno svantaggio strutturale per il router. Ogni
dirottamento corretto frutta in media 0.1332 di nDCG@10, ogni dirottamento
errato ne costa 0.1637. La precisione alla quale il routing smette di
perdere non è quindi il 50%, ma

    p* = mean_loss / (mean_win + mean_loss) = 0.1637 / 0.2969 = 0.551

**Un router su NFCorpus deve azzeccare più del 55,1% dei propri
dirottamenti solo per non peggiorare la baseline.**

## 2. Il margine dell'oracolo

Un router perfetto dirotterebbe esattamente le 91 query in cui BM25 vince,
guadagnando

    91 × 0.1332 / 216 = +0.0561   (misurato: +0.0558) **[M]**

su una baseline di 0.4072: il 13,7% relativo. Il margine, in linea di
principio, è consistente.

L'oracolo è però una quantità ottimistica per costruzione: sceglie il
vincitore *a posteriori sulla stessa misurazione* che poi riporta, e
capitalizza quindi anche la componente casuale del nDCG per query.

## 3. Quanta parte del gap è rumore di misura

Il gap di una query è stimato dai documenti rilevanti che *risultano
giudicati*. Per quantificare quanto di esso sia proprietà della query e
quanto artefatto del campione di giudizi, abbiamo estratto due sottoinsiemi
indipendenti dei qrel e ricalcolato tutto su ciascuno **[M]**:

| quantità correlata fra i due sottoinsiemi | Spearman |
|---|---|
| nDCG@10 di BM25 | +0.658 |
| nDCG@10 di E5 | +0.643 |
| **gap** | **+0.386** |

La difficoltà di una query per un singolo sistema è una proprietà stabile e
ben misurata. *Quale dei due sistemi vinca* lo è molto meno.

Per la formula di Spearman-Brown, una correlazione split-half di 0.386
implica un'affidabilità della misura completa di 2(0.386)/1.386 ≈ **0.56**:
**circa il 44% della varianza del gap per query non è una proprietà della
query**.

> Nota metodologica. Un disegno a metà *complementari* — che partiziona i
> giudizi anziché estrarne due campioni indipendenti — è inadatto a questa
> misura: assegnare un documento rilevante a una metà lo sottrae all'altra,
> il che induce anticorrelazione meccanica su una *differenza* fra sistemi
> che recuperano documenti in parte disgiunti. Su questi dati produce infatti
> −0.144, con accordo sul segno del 41% (cioè sotto il caso) **[M]**. I due
> disegni sono estremi di segno opposto: quello complementare è distorto
> verso il basso, quello indipendente — che condivide circa il 25% dei
> giudizi — verso l'alto.

Rimossa la componente di rumore, l'oracolo raggiungibile anche in linea di
principio scende a circa **+0.036**, il 64% di quello nominale **[G]**.

## 4. Quale potere predittivo servirebbe

Modellando (gap, punteggio) come normale bivariata, un router che dirotta
quando il punteggio supera *t* ottiene

    E[gap · 1(score > t)] = μ(1 − Φ(t)) + r·σ·φ(t)

con *r* correlazione fra punteggio e gap. Massimizzando su *t* si ottiene la
mappa AUC → guadagno ottenibile. Il modello è verificabile: prevede un
oracolo di +0.0529 contro i +0.0558 misurati **[G]**.

| AUC del router | gain ottenibile | frazione dirottata all'ottimo |
|---|---|---|
| 0.585 (misurato) | +0.0023 | 13% |
| 0.65 | +0.010 | — |
| 0.74 | +0.020 | — |
| 0.85 | +0.030 | — |

Il router migliore misura AUC 0.591 sul test e guadagna +0.0027 **[M]**:
**esattamente quanto la sua capacità predittiva consente**. Il risultato non
è imputabile a sotto-addestramento, a iperparametri o alla scelta della
soglia decisionale — l'ottimo teorico su *tutte* le soglie è +0.0023.

Esiste inoltre un tetto invalicabile. Con affidabilità 0.56, la correlazione
massima ottenibile con il bersaglio osservato è √0.56 ≈ 0.75, cioè AUC ≈
0.77: **anche un modello perfetto del gap stabile si fermerebbe intorno a
+0.023**, il 41% dell'oracolo nominale **[G]**.

## 5. La tabella dei router, riordinata

La precisione di pareggio ordina per segno tutti i sistemi valutati **[M]**:

| router | precisione | vs 0.551 | gain nDCG@10 |
|---|---|---|---|
| feature_router | 0.481 | sotto | −0.0088 |
| gap_router | 0.514 | sotto | −0.0005 |
| neural_router (h128) | 0.558 | sopra | +0.0027 |
| neural_router (h64) | 0.591 | sopra | +0.0021 |

Nessuno dei quattro si discosta dal pareggio più di qualche punto
percentuale, ed è questa la ragione per cui i rispettivi guadagni sono tutti
racchiusi entro un centesimo dallo zero.

## 6. Una scala per il rumore sperimentale

Il router *casuale*, valutato due volte sullo stesso insieme di query, ha
ottenuto 0.3748 e 0.3917 di nDCG@10 **[M]**: **0.017 di oscillazione dovuta
al solo sorteggio**, contro i 0.002 di guadagno rivendicabile dal miglior
router. A n = 216, la variabilità campionaria è di un ordine di grandezza
superiore all'effetto che si vorrebbe misurare.

## 7. Conclusione

Su NFCorpus il routing fra BM25 ed E5-base-v2 dispone di un margine
nominale di +0.056 di nDCG@10, che si riduce a circa +0.036 una volta
scontato il rumore dei giudizi. Sfruttarlo richiede però una precisione
superiore al 55,1% — soglia innalzata dall'asimmetria dei margini — e un
potere predittivo intorno ad AUC 0.74 per un guadagno di due centesimi,
contro un tetto teorico di AUC 0.77 imposto dall'affidabilità del bersaglio
stesso.

Quattro famiglie di router — embedding di frase congelati, feature
ingegnerizzate con statistiche post-retrieval, regressione sul gap con
fine-tuning dell'encoder, e classificazione a costo sensibile pesata per
|gap| — si collocano tutte fra AUC 0.53 e 0.59, e ottengono di conseguenza
guadagni compresi fra −0.009 e +0.003, mai statisticamente distinguibili dal
solo retriever denso.

Il contributo non è dunque un router efficace, ma la caratterizzazione
quantitativa del motivo per cui non lo è: su una collezione con giudizi
densi, etichette pulite e classi bilanciate, il segnale di routing esiste ma
è in larga parte non identificabile dalla sola query, e il margine
disponibile è troppo stretto perché un predittore debole possa coprirne il
pedaggio.

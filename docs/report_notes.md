# Your own sentences for the report

Write one to three sentences under each heading, from your own runs. `python scripts/make_report.py`
puts them in the PDF and warns about any that are still empty. Lines starting with > are hints and are not printed.

## search
> Name one question where the methods disagree, and why (see reports/retrieval_runs.jsonl).

For Q03, which asks about agreed damages when loss is hard to prove, keyword search ranked the right passage 1st, but hybrid ranked it 15th. Meaning search missed it, and hybrid favours passages that both searches find.

Why because meaning search missed it and hybrid favours passages that both searches find.


## reranker
> Did training help or hurt against Hybrid and against the untrained model? Name one question that moved,
> with its rank before and after (reports/rerank_eval.csv). If it got worse, say so.

Right passage in top5:
Hybrid 4/10, Trained 7/10 and Untrained 7/10

Trained moved Ques Q09 from 3rd rank to 2nd, Q07 fell from 2nd to 9th after reranking (with or without training). So reranking helped, but my training added very little.


## meeting
> Name the weakest role and one wrong prediction (reports/meeting_predictions_fine_tuned.jsonl), and the
> neighbouring turn that would have settled it.

The weakest role is DOCUMENT_STATUS (F1 0.37).
"The last sheet has initials but no printed name" was labelled a FACT.

An earlier turn said that "There is also a signature problem on the authorization", which shows they're discussing a document's condition.

## entities
> Name one entity the tagger got wrong and what kind of error it was (reports/ner_eval.json).

Dates and amounts were perfect (F1 1.00) but Organisations were weak (0.49).
Malabar Trading, a company, was labelled PERSON all 3 times, so its a label error.
"COASTAL" instead of "COASTAL DEVICES" is a boundary error.

## speed
> Say why you kept or rejected the change.

Change was: passages sorted by length and scored in groups of 4, instead of all 20 together. The typical time fell from 343 to 300 ms (about 13%), and memory from 1,460 to 1,203 MiB.

Kept, because all 10 questions gave the same order.
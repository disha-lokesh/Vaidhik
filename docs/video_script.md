# Video outline, 3 to 4 minutes

Before recording: reset the demo, open the app, choose Client A, and run one search so the models are loaded.
The lines are prompts. Say them in your own words, with your own numbers from the **Results** tab.

| Time | Show | Say |
|---|---|---|
| 0:00 | The app with Client A selected | What the app does, in one sentence. It runs locally on the CPU. |
| 0:15 | **Documents**: Hindi Contract Act page 2, native and OCR text side by side | The copied text loses the Hindi word for "not", so the app rejects it and reads the page image. |
| 0:35 | Petition: click INR 80,000 | The value opens the exact sentence and a box on the page. |
| 0:50 | **Search**: "From the client's petition", Hybrid + reranker | The question comes from the petition. Open one source in the answer and one passage against the client. |
| 1:15 | Supplied question Q09, graph links off, then on | The path from the question to Section 74 to the Act. Say whether it changed the score. |
| 1:40 | **Results**: search and reranker tables | Hard against easy negatives, which one validation chose, and whether training really helped. |
| 2:05 | **Client review**: petition and original reply | 80,000 against 480,000, and the petition's missing date. These are claims, not proof. |
| 2:25 | Check the 28 March statement, then make the corrected reply current | Same sentence, new evidence: supported becomes unsupported. The old citation still opens the original. |
| 2:45 | **Meeting**: roles and minutes | One action with an owner and a date, and one that is "not stated". Macro-F1 before and after training. |
| 3:10 | Switch to Client B | B's invoice answer uses only B's files. A's transcript and minutes are gone. |
| 3:25 | **Documents**: upload an unreadable PDF, then **Reliability**: error log and timing table | The error message, the same reference in the log, and what got faster. |
| 3:45 | Close | One thing that does not work well yet. |

**One problem to explain:** choose one you can defend, such as dense search scoring below BM25 on legal wording,
or the search library clash that crashed on macOS and was replaced with a plain matrix search.

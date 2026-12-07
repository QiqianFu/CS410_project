# LinuxLens tutorial video: narration script

The video is recorded as three clips (about 5 min 50 s in total). Times are measured from the
moment the first screen of each clip appears, and come from timed rehearsals of the on-screen
actions; they repeat to within about one second. Each line is written to be read at a calm
pace (about two words per second) and to finish before the next screen change.

Materials: `slides.html` in this folder (arrow keys change slides), the web UI started with
`./run.sh --service`, and the service documentation at `http://localhost:8000/docs`.

## Clip 1: introduction and installation (slides 1–4, 1 min 59 s)

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:20 | Slide 1: title | Hi, I'm Qiqian Fu. This is LinuxLens, our CS410 course project, built with Abuzar Hussain Mohammad and Zixuan Ling. In this video I'll show what LinuxLens does, how to install and run it, and what we found. |
| 0:20–0:52 | Slide 2: what it does | People describe the same Linux problem in very different words, while commands and error messages need exact matching. LinuxLens searches forty-seven thousand questions from Unix and Linux Stack Exchange and finds existing questions that match yours. It offers three retrieval modes: BM25 keyword search, dense semantic search with MiniLM sentence embeddings, and a hybrid that fuses both rankings. |
| 0:52–1:23 | Slide 3: how it works | Here is how it works. We download the BEIR CQADupStack Unix data, clean the text, and build two indexes: a BM25 index and a dense embedding index. One search engine object serves all three modes. The command line, the HTTP service, the web interface and the evaluation code all use that same engine, so the ranking you see is exactly the ranking we evaluated. |
| 1:23–1:59 | Slide 4: install and run | Installation takes one command. Clone the repository and run `run.sh`. The script creates a virtual environment, installs the dependencies, downloads the data, builds the indexes and starts the web interface. On the right is the output of a clean install. The first run took about four minutes on a Mac with a GPU, and about fifty minutes on a CPU-only laptop, because every document is encoded once. After that, it starts in seconds. |

## Clip 2: the web interface and the search service (2 min 19 s)

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:14 | Web UI, empty | This is the web interface. On the left you choose a retrieval mode and the number of results. By default it compares all three modes side by side. |
| 0:14–0:39 | Query "how to find which process is using a port", three columns | Let's search: how to find which process is using a port. Each column is one method. Every result shows a title that links to the original post, a score and an excerpt, and the latency is at the top. Here all three methods agree on the first result. |
| 0:39–0:48 | Page scrolls down, then back up | Further down, the lists start to differ, because the methods rank differently. |
| 0:48–1:22 | Query "How to find reason a notebook wakes up?", green check marks | Now a harder query: how to find reason a notebook wakes up. This is one of our development queries, so the green check marks the post that is labeled relevant: how can I tell what woke my laptop from suspend. It shares almost no words with the query. Dense and hybrid rank it first. BM25 does not find it in its top ten. |
| 1:22–1:36 | BM25-only mode; at 1:28 the slider moves to 20 | You can also view a single mode. Here is BM25 only, and with the slider I raise the number of results to twenty. |
| 1:36–1:52 | Compare view, query "Write failed: Broken pipe" | Keyword search still has its place. For an exact error message, like "write failed, broken pipe", BM25 answers in about one millisecond and puts the posts with that exact text first. |
| 1:52–2:09 | Service documentation page (`/docs`) | The interface can also run on top of our HTTP search service, started with `run.sh --service`. It has two endpoints, search and health, with interactive documentation. |
| 2:09–2:19 | JSON response of a search request | A search request returns the ranked results as JSON, so other programs can use LinuxLens too. |

## Clip 3: findings and wrap-up (slides 5–7, 1 min 32 s)

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:30 | Slide 5: label leakage | While building this, we found that the benchmark leaks its own labels. Three hundred fifty-one posts start with a "possible duplicate" notice quoting the linked question's title, which is often the query itself. Three hundred thirty of these posts are relevant documents. We strip the notice before indexing and keep the rest of the post. Our scores are lower than published numbers, but they are leak-free. |
| 0:30–1:11 | Slide 6: final results | For evaluation, we tuned everything on two hundred fourteen development queries, froze the settings, and scored eight hundred fifty-eight held-out queries once. Dense retrieval reaches an nDCG at ten of zero point three six nine, clearly above BM25 at zero point two four three. The tuned hybrid reaches zero point three seven one, essentially the same as dense. So on this task fusion does not help much, and we report that as it is. BM25 is over ten times faster and still wins on ninety-two queries. |
| 1:11–1:32 | Slide 7: try it yourself | To try it yourself, clone the repository and run `run.sh`. The README covers usage, and the architecture document covers the implementation. The tests run in seconds with pytest. Thank you for watching. |

## Reading notes

- `run.sh` is read "run dot S H"; `--service` is read "dash dash service".
- nDCG@10 is read "N D C G at ten".
- BEIR is read "beer"; CQADupStack is read "C Q A dup stack".
- If a line runs long, drop its last sentence; the screen change does not wait.

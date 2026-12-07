# LinuxLens tutorial video: narration script

The video is a live demonstration in three clips, about 4 minutes in total. Clips 2 and 3 are
timed: times are measured from the moment the first screen of the clip appears and come from
timed rehearsals of the on-screen actions, which repeat to within about one second. Each line
is written to be read at a calm pace (about two words per second) and to finish before the
next screen change.

Materials: a terminal in the repository folder, the web UI and search service started with
`./run.sh --service`, and `slides.html` in this folder (slide 6 is the results page).

Clips 2 and 3 are performed by a script, so the timing is the same on every take:

```bash
deliverables/tutorial/demo.sh            # clips 2 and 3 in one take (3 min 18 s)
deliverables/tutorial/demo.sh ui         # clip 2 only
deliverables/tutorial/demo.sh service    # clip 3 only
```

A Chrome window opens on a dark "ready" page. Start the screen recording, click the page and
press Space; time 0:00 is when the ready page is replaced. In a single take, clip 3 starts at
1:55, so add 1:55 to its times. The script needs Google Chrome and sets up its own small
helper environment (`.demo-venv`) on first use.

## Clip 1: start the software in a terminal (about 45 s, not timed)

Record a terminal window in the repository folder. Speak the first paragraph, type the
command, and speak the second paragraph while it starts. To keep the terminal output short and
stop a browser tab from opening by itself, run `export STREAMLIT_SERVER_HEADLESS=true` in that
terminal before recording.

| Step | On screen | Narration |
|---|---|---|
| 1 | Terminal, empty prompt | Hi, I'm Qiqian Fu, and this is LinuxLens, our CS410 course project with Abuzar Hussain Mohammad and Zixuan Ling. LinuxLens finds existing Unix and Linux questions that match your problem, using keyword search, semantic search, or a hybrid of both. |
| 2 | Type `./run.sh --service` and press Enter | To start it, clone the repository and run `run.sh`. I add `--service` to also start the search API. The script creates the environment, installs the dependencies, downloads the data and builds the indexes. The first run takes about four minutes with a GPU, or about fifty minutes on a CPU-only laptop. Here everything is already built, so it starts in a few seconds. |
| 3 | "You can now view your Streamlit app in your browser" | When this line appears, the web interface is ready at localhost, port eighty-five oh one. |

## Clip 2: the web interface (1 min 55 s)

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:18 | Web UI, empty | This is the web interface. On the left you choose a retrieval mode and the number of results. By default it compares all three modes side by side. |
| 0:18–0:42 | Query "how to find which process is using a port", three columns | Let's search: how to find which process is using a port. Each column is one method. Every result shows a title that links to the original post, a score and an excerpt, and the latency is at the top. Here all three methods agree on the first result. |
| 0:42–0:52 | Page scrolls down, then back up | Further down, the lists start to differ, because the methods rank differently. |
| 0:52–1:26 | Query "How to find reason a notebook wakes up?", green check marks | Now a harder query: how to find reason a notebook wakes up. This is one of our development queries, so the green check marks the post that is labeled relevant: how can I tell what woke my laptop from suspend. It shares almost no words with the query. Dense and hybrid rank it first. BM25 does not find it in its top ten. |
| 1:26–1:40 | BM25-only mode; at 1:32 the slider moves to 20 | You can also view a single mode. Here is BM25 only, and with the slider I raise the number of results to twenty. |
| 1:40–1:55 | Compare view, query "Write failed: Broken pipe" | Keyword search still has its place. For an exact error message, like "write failed, broken pipe", BM25 answers in about one millisecond and puts the posts with that exact text first. |

## Clip 3: the search service and the results (1 min 23 s)

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:16 | Service documentation page (`/docs`) | Because we started with `--service`, the interface runs on top of our HTTP search service. It has two endpoints, search and health, with interactive documentation. |
| 0:16–0:27 | JSON response of a search request | A search request returns the ranked results as JSON, so other programs can use LinuxLens too. |
| 0:27–1:23 | Results page (slide 6) | Finally, our results. We tuned everything on two hundred fourteen development queries, froze the settings, and scored eight hundred fifty-eight held-out queries once. Dense retrieval reaches an nDCG at ten of zero point three six nine, clearly above BM25 at zero point two four three. The tuned hybrid reaches zero point three seven one, essentially the same as dense. So on this task fusion does not help much, and we report that as it is. BM25 is over ten times faster and still wins on ninety-two queries. The README covers usage, and the architecture document covers the implementation. Thank you for watching. |

## Reading notes

- `run.sh` is read "run dot S H"; `--service` is read "dash dash service".
- nDCG@10 is read "N D C G at ten".
- If a line runs long, drop its last sentence; the screen change does not wait.
- Slides 1–5 and 7 of `slides.html` (title, overview, architecture, installation, the label
  leak, closing) are not used in the video; they are kept as optional material.

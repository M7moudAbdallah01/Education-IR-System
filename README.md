# Education Information Storage and Retrieval (IR) System

> **Course:** IS 313 – Information Storage and Retrieval  
> **Assigned Domain:** Education (`d1.txt` – `d10.txt`)  
> **Term:** Fall 2026  
> **Stack:** PySpark · Positional Inverted Index · Sublinear TF-IDF · L2 Normalization · Phrase & Boolean Retrieval · Cosine Similarity Ranking · Tkinter Desktop GUI

A complete classical **Vector Space Model** search engine. The positional index is built with **PySpark (RDD API)**, the whole pipeline can be run from the **command line or from a desktop GUI**, and it works on **any folder of `.txt` documents**, not only the assigned Education dataset.

---

## Table of Contents
1. [Highlights](#highlights)
2. [Team](#team)
3. [System Architecture](#system-architecture)
4. [Datasets](#datasets)
5. [Mathematical Foundations](#mathematical-foundations)
6. [Graphical User Interface](#graphical-user-interface)
7. [Working with Any Dataset](#working-with-any-dataset)
8. [Benchmark Queries and Results](#benchmark-queries-and-results)
9. [Theoretical Concepts (Part C)](#theoretical-concepts-part-c)
10. [Project Structure](#project-structure)
11. [Installation](#installation)
12. [Usage](#usage)
13. [Testing](#testing)
14. [Acknowledgments](#acknowledgments)

---

## Highlights

| Capability | What the system does |
|---|---|
| **PySpark application** | Part A reads the documents with `wholeTextFiles`, tokenizes with `flatMap`, and builds the index with `groupByKey` / `mapValues` / `sortByKey` on a local Spark session (`local[*]`). |
| **Dataset import** | Reads every `.txt` file in a chosen folder (command-line argument or GUI folder picker). Document IDs come from the file names. |
| **Positional index** | For every term: the documents containing it and all 1-based token positions in each document. Saved as `positional_index.json` and displayed in the console and GUI. |
| **Query processing** | Single-term search, exact **phrase** queries, and Boolean **AND** / **AND NOT** between two phrases. |
| **TF, DF, IDF** | Raw TF, weighted TF (`1 + log10 TF`), DF and IDF (`log10(N / DF)`) tables. |
| **TF-IDF & normalization** | TF-IDF matrix, document vector lengths, and the length-normalized TF-IDF matrix. |
| **Similarity & ranking** | Query vector, cosine similarity per matching document, ranked from highest to lowest. |
| **Results presentation** | Every table is shown in the GUI and exported to CSV/JSON in the `output/` folder. Matching documents show highlighted text snippets. |
| **GUI** | Start screen, dataset picker, one page per stage of the pipeline, query pages, and a built-in test runner. |
| **Dataset flexibility** | Nothing is hard-coded to the Education documents: a new folder with a different number of files, file names, and domain is processed end to end. |

---

## Team

| Member | Phase | Main file(s) | Responsibility |
|---|---|---|---|
| Member 1 | Part A – Spark positional index | `partA/positional_index_spark.py` | PySpark RDD pipeline, tokenization, term → doc → positions, JSON export |
| Member 2 | Part B – TF, DF & IDF | `partB/tf_df_idf.py` | Raw TF, weighted TF, DF, IDF and their CSV exports |
| Member 3 | Part B – TF-IDF & normalization | `partB/tfidf_normalization.py` | TF-IDF matrix, vector lengths, normalized matrix |
| Member 4 | Part B – Phrase & Boolean retrieval | `partB/phrase_boolean.py` | Positional phrase matching, spans, `AND` / `AND NOT` |
| Member 5 | Part B – Similarity & ranking | `partB/similarity_ranking.py` | Query vectors, cosine similarity, rankings |
| Member 6 | Integration, testing & GUI | `main.py`, `test_results.py`, `GUI/` | Master pipeline, verification suite, desktop GUI |

*(Team member names are listed in the [Acknowledgments](#acknowledgments) section.)*

---

## System Architecture

```mermaid
flowchart TD
    A["Dataset folder<br/>(any set of .txt files)"] --> B["Part A: PySpark<br/>positional_index_spark.py"]
    B --> C["positional_index.json"]

    C --> D["tf_df_idf.py<br/>Raw TF · Weighted TF · DF · IDF"]
    D --> E["raw_tf.csv · weighted_tf.csv · df_idf.csv"]

    E --> F["tfidf_normalization.py<br/>TF-IDF · lengths · normalization"]
    F --> G["tf-idf.csv · doc_lengths.csv · normalized_tfidf.csv"]

    C --> H["phrase_boolean.py<br/>phrase · AND · AND NOT"]
    G --> I["similarity_ranking.py<br/>query vectors · cosine · ranking"]
    H --> I
    I --> J["query_vectors.csv · similarity_scores.csv · rankings.csv"]

    G --> K["Desktop GUI<br/>GUI/app.py"]
    J --> K
    C --> K
```

`main.py` runs all stages in order. The GUI calls the same pipeline when you pick a dataset, so the command line and the GUI always produce the same results.

---

## Datasets

The assigned **Education** corpus (`Dataset/`) has 10 short documents:

| Doc | Content | Tokens |
|---|---|:---:|
| `d1` | `online learning` | 2 |
| `d2` | `online learning supports student engagement` | 5 |
| `d3` | `student assessment methods improve learning` | 5 |
| `d4` | `classroom teaching supports student engagement and learning outcomes` | 8 |
| `d5` | `online learning student assessment online courses support online learning` | 9 |
| `d6` | `classroom teaching methods support teacher training` | 6 |
| `d7` | `academic performance reflects student progress and learning outcomes` | 8 |
| `d8` | `student assessment student assessment methods improve research and data analysis` | 10 |
| `d9` | `online learning platforms support student learning outcomes digital education systems` | 10 |
| `d10` | `academic performance analysis measures student engagement classroom learning assessment outcomes` | 10 |

**Statistics:** N = 10 documents · \|V\| = 28 distinct terms · 2–10 tokens per document.

The folder `project_datasets_Fall2026/` contains four ready-made datasets from different domains (**Healthcare, Technology, Education, Business**) that you can load to test the system on other data.

---

## Mathematical Foundations

### Tokenization and positional index
Text is lower-cased and split on whitespace; positions are **1-based**.

$$\text{Index}(t) = \{\, d_i : [p_1, p_2, \dots, p_k] \,\}, \qquad 1 \le p_j \le |d_i|$$

### TF, weighted TF, DF, IDF

$$\text{TF}(t,d) = \text{occurrences of } t \text{ in } d$$

$$w_{tf}(t,d) = \begin{cases} 1 + \log_{10}\text{TF}(t,d) & \text{TF}(t,d) > 0 \\ 0 & \text{otherwise} \end{cases}$$

$$\text{DF}(t) = \bigl|\{\, d : \text{TF}(t,d) > 0 \,\}\bigr| \qquad\quad \text{IDF}(t) = \log_{10}\frac{N}{\text{DF}(t)}$$

### TF-IDF and normalization

$$\text{TF-IDF}(t,d) = w_{tf}(t,d) \times \text{IDF}(t)$$

$$\|\vec d\| = \sqrt{\sum_{t \in V} \text{TF-IDF}(t,d)^2} \qquad\quad \hat d_t = \frac{\text{TF-IDF}(t,d)}{\|\vec d\|}$$

### Phrase matching and Boolean logic
A phrase $\langle t_1,\dots,t_m\rangle$ matches document $d$ when some position $p$ satisfies

$$p \in \text{pos}(t_1,d),\; p+1 \in \text{pos}(t_2,d),\; \dots,\; p+m-1 \in \text{pos}(t_m,d)$$

and the span is reported as $[p,\;p+m-1]$.

$$\text{Docs}(A \text{ AND } B) = \text{Docs}(A) \cap \text{Docs}(B) \qquad \text{Docs}(A \text{ AND NOT } B) = \text{Docs}(A) \setminus \text{Docs}(B)$$

### Query vector, cosine similarity, ranking
Query weights use the same scheme as documents (`w_tf × IDF`), then the query vector is length-normalized. For `AND NOT`, only the terms of the first (positive) phrase form the query vector.

$$\text{sim}(q,d) = \hat q \cdot \hat d = \sum_{t \in q} \hat q_t \, \hat d_t$$

Matching documents are ranked by `sim(q,d)` in descending order.

---

## Graphical User Interface

Launch with `python GUI/app.py`. The GUI opens on a **start screen** where you choose either the **default Dataset** or **Browse for a new dataset** (any folder of `.txt` files). After that, the sidebar gives access to every stage of the pipeline.

### Positional Index
Term → document → token positions, with a live filter box.

![Positional Index](images/gui/Screenshot%202026-11-30%20150456.png)

### Term Frequency (Raw / Weighted)
Switch between raw TF and `1 + log10(TF)`.

| Raw TF | Weighted TF |
|---|---|
| ![Raw TF](images/gui/Screenshot%202026-11-30%20150503.png) | ![Weighted TF](images/gui/Screenshot%202026-11-30%20150511.png) |

### Document Frequency and IDF

![DF and IDF](images/gui/Screenshot%202026-11-30%20150516.png)

### TF-IDF Matrix

![TF-IDF Matrix](images/gui/Screenshot%202026-11-30%20150523.png)

### Normalized TF-IDF and Document Vector Lengths

![Normalized TF-IDF](images/gui/Screenshot%202026-11-30%20150529.png)

### Phrase Search
Pick an assigned phrase or type your own. The page shows the matching documents with their position ranges, the query vector (TF, TF-IDF, normalized weight), and the cosine-similarity ranking.

![Phrase Search](images/gui/Screenshot%202026-11-30%20150535.png)

### Boolean Queries
Run the assigned `AND` / `AND NOT` queries or enter two custom phrases and choose the operator.

![Boolean Queries](images/gui/Screenshot%202026-11-30%20150543.png)

### Tests
Runs the verification suite from inside the application and lists every check as PASS / FAIL.

![Tests](images/gui/Screenshot%202026-11-30%20150550.png)

---

## Working with Any Dataset

The system does **not** depend on the Education documents.

1. Prepare a folder that contains `.txt` files (any number, any names).
2. Either pass it to the command line, or press **Browse for new dataset** in the GUI.
3. The full pipeline runs with PySpark on that folder.
4. Results are saved in their own folder: `output/<dataset-name>_<short-hash>/`, so different datasets never overwrite each other or the default results.
5. All GUI pages (index, matrices, queries, tests) switch to the new dataset automatically. Document columns, vocabulary, N, DF and IDF are all derived from the data.

The default dataset is opened instantly when `output/` already holds up-to-date results for it; otherwise the pipeline is re-run automatically.

---

## Benchmark Queries and Results

Results for the assigned Education dataset. They match the course answer key (tolerance < 10⁻⁴).

### 1. Phrase: `"online learning"`
- Query vector length = **0.4095** — `online`: IDF 0.3979, normalized 0.9716 · `learning`: IDF 0.0969, normalized 0.2366
- Matches: `d1` (1–2) · `d2` (1–2) · `d5` (1–2, 8–9) · `d9` (1–2)

| Rank | Document | Cosine similarity |
|:---:|:---:|:---:|
| 1 | d1 | 1.0000 |
| 2 | d5 | 0.4476 |
| 3 | d2 | 0.4226 |
| 4 | d9 | 0.1938 |

### 2. Phrase: `"student assessment"`
- Matches: `d3` (1–2) · `d5` (3–4) · `d8` (1–2, 3–4)

| Rank | Document | Cosine similarity |
|:---:|:---:|:---:|
| 1 | d3 | 0.4226 |
| 2 | d5 | 0.3051 |
| 3 | d8 | 0.2731 |

### 3. `"online learning" AND "student assessment"`
- $\{d_1,d_2,d_5,d_9\} \cap \{d_3,d_5,d_8\} = \{d_5\}$
- Query vector length = **0.5792** — normalized weights: online 0.6870 · learning 0.1673 · student 0.1673 · assessment 0.6870

| Rank | Document | Cosine similarity |
|:---:|:---:|:---:|
| 1 | d5 | 0.5322 |

### 4. `"online learning" AND NOT "student assessment"`
- $\{d_1,d_2,d_5,d_9\} \setminus \{d_3,d_5,d_8\} = \{d_1,d_2,d_9\}$

| Rank | Document | Cosine similarity |
|:---:|:---:|:---:|
| 1 | d1 | 1.0000 |
| 2 | d2 | 0.4226 |
| 3 | d9 | 0.1938 |

---

## Theoretical Concepts (Part C)

**1. How positional information supports phrase queries.**
A non-positional index only knows *which* documents contain a term, so it cannot tell whether "online" and "learning" are adjacent. A positional index stores every token position, so a phrase $\langle t_1,\dots,t_m\rangle$ is verified by checking that $pos(t_2)=pos(t_1)+1,\dots,pos(t_m)=pos(t_1)+m-1$ in the same document. This removes false positives and returns the exact span.

**2. DF vs. IDF, and repeated terms.**
$\text{IDF}=\log_{10}(N/\text{DF})$, so IDF falls as DF rises. `learning` (DF = 8, IDF = 0.0969) says little about a document, while `digital` (DF = 1, IDF = 1.0) is highly discriminative. A repeated term raises raw TF, but relevance does not grow linearly with repetition, so `1 + log10(TF)` dampens it (for example `online` appears 3 times in `d5` but its weighted TF is only 1.4771).

**3. Purpose of TF-IDF and normalization.**
TF-IDF combines how strongly a document discusses a term (local weight) with how rare the term is in the collection (global weight). Normalization divides each vector by its length so long documents are not favored simply for containing more terms; every vector then has length 1 and only its direction matters.

**4. How similarity scores rank documents.**
Query and documents live in the same $|V|$-dimensional space. The score is the cosine of the angle between the two unit vectors (0 = no shared terms, 1 = same direction). Documents are sorted from the highest score to the lowest.

**5. AND vs. AND NOT (dataset example).**
`"online learning"` → {d1, d2, d5, d9}; `"student assessment"` → {d3, d5, d8}.
`AND` keeps the intersection → **{d5}**. `AND NOT` keeps the first set minus the second → **{d1, d2, d9}**; `d5` is removed because it also contains "student assessment".

---

## Project Structure

```text
Education-IR-System/
├── Dataset/                          # Assigned Education corpus (d1–d10)
├── project_datasets_Fall2026/        # Healthcare, Technology, Education, Business datasets
│
├── partA/
│   └── positional_index_spark.py     # PySpark positional index
├── partB/
│   ├── tf_df_idf.py                  # Raw TF, weighted TF, DF, IDF
│   ├── tfidf_normalization.py        # TF-IDF, vector lengths, normalization
│   ├── phrase_boolean.py             # Phrase matching, AND, AND NOT
│   └── similarity_ranking.py         # Query vectors, cosine similarity, ranking
│
├── GUI/
│   ├── app.py                        # Main window, navigation, dataset loading
│   ├── start_page.py                 # Start screen (default / browse dataset)
│   ├── home.py                       # Current-dataset summary
│   ├── pages.py                      # Index, TF, DF/IDF, TF-IDF, normalized pages
│   ├── queries.py                    # Phrase and Boolean search pages
│   ├── tests_page.py                 # In-app test runner
│   ├── runner.py                     # Runs the pipeline on a chosen folder
│   └── helpers.py                    # Data loaders, styling, tables
│
├── output/                           # Generated results (default + one folder per dataset)
│   ├── positional_index.json
│   ├── raw_tf.csv · weighted_tf.csv · df_idf.csv
│   ├── tf-idf.csv · doc_lengths.csv · normalized_tfidf.csv
│   └── query_vectors.csv · similarity_scores.csv · rankings.csv
│
├── images/                           # Screenshots (gui/ and cmd/)
├── main.py                           # Runs the full pipeline
├── test_results.py                   # Automated verification suite
├── commands.txt                      # Quick command reference
├── IR_Project_Documentation_Education_Final1.docx   # Full project documentation
└── README.md
```

---

## Installation

**Requirements**
- Python 3.10+
- Java 11+ (needed by PySpark)
- `pyspark`
- `tkinter` for the GUI (included with the standard Python installer on Windows/macOS; on Linux: `sudo apt install python3-tk`)

```bash
git clone <repository-url>
cd Education-IR-System
pip install pyspark
```

---

## Usage

### Graphical interface
```bash
python GUI/app.py
```
Choose **Use default Dataset** or **Browse for new dataset**, then explore the pages from the sidebar.

### Command line
```bash
# Default Education dataset  ->  results in output/
python main.py

# Any dataset folder and output folder
python main.py "path/to/dataset_folder" "path/to/output_folder"
```
Example with one of the provided datasets:
```bash
python main.py "project_datasets_Fall2026/project_datasets_Fall2026/1. Healthcare" "output/healthcare"
```

`main.py` prints the positional index and the results of each stage, and writes all tables to the output folder.

### Individual stages
```bash
python partA/positional_index_spark.py     # Part A: positional index (PySpark)
python partB/phrase_boolean.py "online learning" "student assessment"   # Part B: phrase / Boolean queries
```

---

## Testing

```bash
python test_results.py
```

The verification suite checks, against the course answer key and against mathematical invariants:

- **Positional index** – vocabulary, posting documents, and exact token positions
- **Phrase & Boolean queries** – matching documents, spans, `AND`, `AND NOT`
- **TF / weighted TF / DF / IDF** – every cell of every table
- **TF-IDF & normalization** – TF-IDF cells, document lengths, unit length of every normalized vector
- **Similarity & ranking** – query vector lengths, cosine scores, ranking order
- **GUI logic & dataset flexibility** – GUI search functions and a full end-to-end run on a different dataset (Healthcare)

The same suite can be run from the **Tests** page of the GUI (see the screenshot above).

---

## Acknowledgments

We would like to thank everyone who contributed to this project, and our instructors for their guidance throughout the **IS 313 – Information Storage and Retrieval** course.

**Team members**

| # | Name |
|---|---|
| 1 | _______________________ |
| 2 | _______________________ |
| 3 | _______________________ |
| 4 | _______________________ |
| 5 | _______________________ |
| 6 | _______________________ |

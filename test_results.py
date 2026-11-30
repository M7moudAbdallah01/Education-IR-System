# ---------------------------------------------------------
# Test script (Member 6)
# Compares our program's output with the PDF answer key
# and verifies pipeline modules, CSV outputs, GUI queries,
# and multi-dataset support across the project.
# ---------------------------------------------------------

import contextlib
import csv
import importlib
import io
import json
import math
import os
import shutil
import sys
import tempfile

from partA import positional_index_spark
from partB import phrase_boolean, similarity_ranking, tfidf_normalization

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_ROOT, "Dataset")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
INDEX_FILE = os.path.join(OUTPUT_DIR, "positional_index.json")
GUI_DIR = os.path.join(PROJECT_ROOT, "GUI")
HEALTHCARE_DIR = os.path.join(
    PROJECT_ROOT, "project_datasets_Fall2026", "project_datasets_Fall2026", "1. Healthcare"
)

TOLERANCE = 0.0001

passed = 0
failed = 0


# helpful functions
def report(name, ok, details=""):
    global passed, failed
    if ok:
        passed += 1
        print("PASS  " + name)
    else:
        failed += 1
        print("FAIL  " + name + "   " + details)


def check_number(name, actual, expected):
    ok = abs(actual - expected) <= TOLERANCE
    report(name, ok, "got " + str(actual) + ", expected " + str(expected))


def check_list(name, actual, expected):
    report(name, actual == expected, "got " + str(actual) + ", expected " + str(expected))


def _read_csv_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)


def _load_tf_df_idf_isolated(index_path):
    """
    Import or reload partB.tf_df_idf against a temporary copy of index_path
    so running tests neither prints noisy matrices nor overwrites output/*.csv.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        shutil.copy2(index_path, os.path.join(tmp_dir, "positional_index.json"))
        prev_env = os.environ.get("IR_OUTPUT_DIR")
        os.environ["IR_OUTPUT_DIR"] = tmp_dir
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                if "partB.tf_df_idf" in sys.modules:
                    mod = importlib.reload(sys.modules["partB.tf_df_idf"])
                else:
                    from partB import tf_df_idf as mod
        finally:
            if prev_env is None:
                os.environ.pop("IR_OUTPUT_DIR", None)
            else:
                os.environ["IR_OUTPUT_DIR"] = prev_env

        raw_tf_csv = _read_csv_rows(os.path.join(tmp_dir, "raw_tf.csv"))
        weighted_tf_csv = _read_csv_rows(os.path.join(tmp_dir, "weighted_tf.csv"))
        df_idf_csv = _read_csv_rows(os.path.join(tmp_dir, "df_idf.csv"))

    return mod, raw_tf_csv, weighted_tf_csv, df_idf_csv


# Answer key: Positional Index (Education version)
EXPECTED_INDEX = {
    "academic":    {"d7": [1], "d10": [1]},
    "analysis":    {"d8": [10], "d10": [3]},
    "and":         {"d4": [6], "d7": [6], "d8": [8]},
    "assessment":  {"d3": [2], "d5": [4], "d8": [2, 4], "d10": [9]},
    "classroom":   {"d4": [1], "d6": [1], "d10": [7]},
    "courses":     {"d5": [6]},
    "data":        {"d8": [9]},
    "digital":     {"d9": [8]},
    "education":   {"d9": [9]},
    "engagement":  {"d2": [5], "d4": [5], "d10": [6]},
    "improve":     {"d3": [4], "d8": [6]},
    "learning":    {"d1": [2], "d2": [2], "d3": [5], "d4": [7], "d5": [2, 9],
                    "d7": [7], "d9": [2, 6], "d10": [8]},
    "measures":    {"d10": [4]},
    "methods":     {"d3": [3], "d6": [3], "d8": [5]},
    "online":      {"d1": [1], "d2": [1], "d5": [1, 5, 8], "d9": [1]},
    "outcomes":    {"d4": [8], "d7": [8], "d9": [7], "d10": [10]},
    "performance": {"d7": [2], "d10": [2]},
    "platforms":   {"d9": [3]},
    "progress":    {"d7": [5]},
    "reflects":    {"d7": [3]},
    "research":    {"d8": [7]},
    "student":     {"d2": [4], "d3": [1], "d4": [4], "d5": [3], "d7": [4],
                    "d8": [1, 3], "d9": [5], "d10": [5]},
    "support":     {"d5": [7], "d6": [4], "d9": [4]},
    "supports":    {"d2": [3], "d4": [3]},
    "systems":     {"d9": [10]},
    "teacher":     {"d6": [5]},
    "teaching":    {"d4": [2], "d6": [2]},
    "training":    {"d6": [6]},
}

EXPECTED_DOCS = [f"d{i}" for i in range(1, 11)]


# ---------------------------------------------------------
# Test 1: Positional Index (Part A)
# ---------------------------------------------------------
def test_positional_index():
    print("\n--- Positional Index ---")

    # Unit checks for Part A helper functions (natural sort + tokenization)
    sorted_ids = sorted(["d10", "d2", "d1", "doc10", "doc2"], key=positional_index_spark.doc_number)
    check_list("Part A natural doc_number sort", sorted_ids, ["d1", "d2", "d10", "doc2", "doc10"])

    tokens = list(positional_index_spark.tokenize(("d1", "Online Learning")))
    check_list("Part A tokenize 1-based lowercase", tokens, [(("online", "d1"), 1), (("learning", "d1"), 2)])

    if not os.path.exists(INDEX_FILE):
        report("index file exists", False, "not found: " + INDEX_FILE)
        return

    with open(INDEX_FILE, encoding="utf-8") as f:
        actual_index = json.load(f)

    # Check index matches Dataset/*.txt
    if os.path.isdir(DATASET_DIR):
        from_dataset = {}
        for doc in EXPECTED_DOCS:
            txt_path = os.path.join(DATASET_DIR, f"{doc}.txt")
            if os.path.isfile(txt_path):
                with open(txt_path, encoding="utf-8") as df:
                    for (term, doc_id), pos in positional_index_spark.tokenize((doc, df.read())):
                        from_dataset.setdefault(term, {}).setdefault(doc_id, []).append(pos)
        report("index matches Dataset/*.txt", actual_index == from_dataset,
               "positional_index.json does not match Dataset files")

    # same number of terms?
    check_number("number of terms", len(actual_index), len(EXPECTED_INDEX))

    # every expected term must be present with the exact same postings
    for term in EXPECTED_INDEX:
        if term not in actual_index:
            report("term '" + term + "'", False, "missing from our index")
        else:
            report("term '" + term + "'", actual_index[term] == EXPECTED_INDEX[term],
                   "got " + str(actual_index[term]) + ", expected " + str(EXPECTED_INDEX[term]))

    # no extra terms that are not in the answer key
    for term in actual_index:
        if term not in EXPECTED_INDEX:
            report("extra term '" + term + "'", False, "not in the answer key")


# ---------------------------------------------------------
# Test 2: Phrase and Boolean queries (Member 4)
# ---------------------------------------------------------
def test_phrase_queries():
    print("\n--- Phrase and Boolean Queries ---")

    if not os.path.exists(INDEX_FILE):
        report("phrase/boolean index file exists", False, "not found: " + INDEX_FILE)
        return

    results = phrase_boolean.run_phrase_boolean_queries(INDEX_FILE, verbose=False)

    # matching documents
    check_list("phrase 'online learning'", results["phrase_1"], ["d1", "d2", "d5", "d9"])
    check_list("phrase 'student assessment'", results["phrase_2"], ["d3", "d5", "d8"])
    check_list("AND", results["and"], ["d5"])
    check_list("AND NOT", results["and_not"], ["d1", "d2", "d9"])

    # start/end positions of every match (from the PDF)
    expected_1 = {"d1": [(1, 2)], "d2": [(1, 2)], "d5": [(1, 2), (8, 9)], "d9": [(1, 2)]}
    expected_2 = {"d3": [(1, 2)], "d5": [(3, 4)], "d8": [(1, 2), (3, 4)]}
    report("positions 'online learning'", results["matches_1"] == expected_1,
           "got " + str(results["matches_1"]))
    report("positions 'student assessment'", results["matches_2"] == expected_2,
           "got " + str(results["matches_2"]))

    # Custom phrases, punctuation/case normalization, and order sensitivity
    custom = phrase_boolean.run_phrase_boolean_queries(
        INDEX_FILE, verbose=False,
        phrase_1="classroom teaching", phrase_2="learning outcomes"
    )
    check_list("custom phrase 'classroom teaching'", custom["phrase_1"], ["d4", "d6"])
    check_list("custom phrase 'learning outcomes'", custom["phrase_2"], ["d4", "d7", "d9"])
    check_list("custom AND", custom["and"], ["d4"])
    check_list("custom AND NOT", custom["and_not"], ["d6"])

    normalized_q = phrase_boolean.run_phrase_boolean_queries(
        INDEX_FILE, verbose=False,
        phrase_1="  Online   Learning! ", phrase_2="STUDENT Assessment?"
    )
    check_list("normalized punctuation/case phrase 1", normalized_q["phrase_1"], ["d1", "d2", "d5", "d9"])
    check_list("normalized punctuation/case phrase 2", normalized_q["phrase_2"], ["d3", "d5", "d8"])

    index = phrase_boolean.load_index(INDEX_FILE)
    report("order-sensitive non-matching phrase 'learning online'",
           phrase_boolean.phrase_match(index, "learning online") == {},
           "expected empty matches")

    try:
        phrase_boolean.boolean_query(["d1"], ["d2"], "OR")
        report("boolean_query rejects invalid operator", False, "did not raise ValueError")
    except ValueError:
        report("boolean_query rejects invalid operator", True)


# ---------------------------------------------------------
# Test 3: Raw TF, Weighted TF, DF & IDF (Member 2)
# ---------------------------------------------------------
def test_tf_df_idf():
    print("\n--- TF, Weighted TF, DF & IDF ---")

    if not os.path.exists(INDEX_FILE):
        report("tf_df_idf index file exists", False, "not found: " + INDEX_FILE)
        return None

    tf_df_idf, raw_csv, wtf_csv, df_csv = _load_tf_df_idf_isolated(INDEX_FILE)

    check_list("tf_df_idf natural document order", tf_df_idf.documents, EXPECTED_DOCS)
    check_number("raw_tf terms count", len(tf_df_idf.raw_tf), len(EXPECTED_INDEX))
    check_number("weighted_tf terms count", len(tf_df_idf.weighted_tf), len(EXPECTED_INDEX))
    check_number("df_table terms count", len(tf_df_idf.df_table), len(EXPECTED_INDEX))

    N = 10
    raw_tf_errors = 0
    wtf_errors = 0

    for term, postings in EXPECTED_INDEX.items():
        if term not in tf_df_idf.raw_tf or term not in tf_df_idf.df_table:
            report("tf/idf term '" + term + "'", False, "missing from Member 2 output")
            raw_tf_errors += 1
            wtf_errors += 1
            continue

        for doc in EXPECTED_DOCS:
            exp_tf = len(postings.get(doc, []))
            exp_wtf = (1 + math.log10(exp_tf)) if exp_tf > 0 else 0.0

            act_tf = tf_df_idf.raw_tf[term].get(doc, -1)
            act_wtf = tf_df_idf.weighted_tf[term].get(doc, -1)

            if act_tf != exp_tf:
                raw_tf_errors += 1
                report(f"raw_tf '{term}' in {doc}", False, f"got {act_tf}, expected {exp_tf}")
            if abs(act_wtf - exp_wtf) > TOLERANCE:
                wtf_errors += 1
                report(f"weighted_tf '{term}' in {doc}", False, f"got {act_wtf}, expected {exp_wtf}")

        exp_df = len(postings)
        exp_idf = math.log10(N / exp_df) if exp_df > 0 else 0.0

        act_df = tf_df_idf.df_table[term]["DF"]
        act_idf = tf_df_idf.df_table[term]["IDF"]

        check_number(f"DF '{term}'", act_df, exp_df)
        check_number(f"IDF '{term}'", act_idf, exp_idf)

    if raw_tf_errors == 0:
        report("all Raw TF matrix values (280 cells)", True)
    if wtf_errors == 0:
        report("all Weighted TF matrix values (280 cells)", True)

    # Verify generated CSVs (both isolated run and output/ directory)
    check_list("raw_tf.csv headers", raw_csv[0], ["term"] + EXPECTED_DOCS)
    check_list("weighted_tf.csv headers", wtf_csv[0], ["term"] + EXPECTED_DOCS)
    check_list("df_idf.csv headers", df_csv[0], ["term", "DF", "IDF"])

    for fname in ("raw_tf.csv", "weighted_tf.csv", "df_idf.csv"):
        fpath = os.path.join(OUTPUT_DIR, fname)
        if not os.path.isfile(fpath):
            report(f"output/{fname} exists", False, "not found: " + fpath)
        else:
            fields, rows = _read_csv_rows(fpath)
            ok = len(rows) == len(EXPECTED_INDEX)
            if fname != "df_idf.csv":
                ok = ok and fields == ["term"] + EXPECTED_DOCS
            else:
                ok = ok and fields == ["term", "DF", "IDF"]
            report(f"output/{fname} structure", ok, f"fields={fields}, rows={len(rows)}")

    return tf_df_idf


# ---------------------------------------------------------
# Test 4: TF-IDF, Document Lengths & Normalization (Member 3)
# ---------------------------------------------------------
def test_tfidf_normalization(tf_df_idf_mod=None):
    print("\n--- TF-IDF & Normalization ---")

    if tf_df_idf_mod is None:
        report("tfidf_normalization prerequisites", False, "Member 2 module unavailable")
        return

    idf_dict = {term: vals["IDF"] for term, vals in tf_df_idf_mod.df_table.items()}
    act_tfidf = tfidf_normalization.compute_tfidf(tf_df_idf_mod.weighted_tf, idf_dict)
    act_lengths = tfidf_normalization.compute_doc_lengths(act_tfidf)
    act_norm = tfidf_normalization.compute_normalized(act_tfidf, act_lengths)

    N = 10
    docs = EXPECTED_DOCS
    exp_tfidf = {}

    for term, postings in EXPECTED_INDEX.items():
        exp_tfidf[term] = {}
        df = len(postings)
        idf = math.log10(N / df) if df > 0 else 0.0
        for doc in docs:
            tf = len(postings.get(doc, []))
            wtf = (1 + math.log10(tf)) if tf > 0 else 0.0
            exp_tfidf[term][doc] = wtf * idf

    exp_lengths = {
        doc: math.sqrt(sum(exp_tfidf[t][doc] ** 2 for t in EXPECTED_INDEX))
        for doc in docs
    }

    for doc in docs:
        check_number(f"doc length '{doc}'", act_lengths.get(doc, -1), exp_lengths[doc])

    tfidf_errors = 0
    norm_errors = 0

    for term in EXPECTED_INDEX:
        if term not in act_tfidf or term not in act_norm:
            tfidf_errors += 1
            norm_errors += 1
            report(f"tfidf/normalized term '{term}'", False, "missing from Member 3 output")
            continue

        for doc in docs:
            act_val = act_tfidf[term].get(doc, -1)
            if abs(act_val - exp_tfidf[term][doc]) > TOLERANCE:
                tfidf_errors += 1
                report(
                    f"tfidf '{term}' in {doc}",
                    False,
                    f"got {act_val:.4f}, expected {exp_tfidf[term][doc]:.4f}",
                )

            exp_n = (exp_tfidf[term][doc] / exp_lengths[doc]) if exp_lengths[doc] > 0 else 0.0
            act_n = act_norm[term].get(doc, -1)
            if abs(act_n - exp_n) > TOLERANCE:
                norm_errors += 1
                report(
                    f"normalized '{term}' in {doc}",
                    False,
                    f"got {act_n:.4f}, expected {exp_n:.4f}",
                )

    if tfidf_errors == 0:
        report("all TF-IDF matrix values (280 cells)", True)
    if norm_errors == 0:
        report("all Normalized TF-IDF matrix values (280 cells)", True)

    # Unit-length invariant for normalized vectors
    unit_ok = all(
        abs(math.sqrt(sum(act_norm.get(t, {}).get(doc, 0.0) ** 2 for t in act_norm)) - 1.0) <= TOLERANCE
        for doc in docs
    )
    report("normalized document vectors have L2 norm = 1.0", unit_ok, "non-unit vector detected")

    # Test CSV-based run_all (used by main.py) and output/*.csv files
    wtf_csv_path = os.path.join(OUTPUT_DIR, "weighted_tf.csv")
    df_csv_path = os.path.join(OUTPUT_DIR, "df_idf.csv")
    if os.path.isfile(wtf_csv_path) and os.path.isfile(df_csv_path):
        csv_tfidf, csv_lengths, csv_norm = tfidf_normalization.run_all(
            output_dir=OUTPUT_DIR, verbose=False, save=False
        )
        run_all_ok = (
            all(abs(csv_lengths.get(d, -1) - exp_lengths[d]) <= TOLERANCE for d in docs)
            and all(
                abs(csv_norm.get(t, {}).get(d, -1) - (
                    exp_tfidf[t][d] / exp_lengths[d] if exp_lengths[d] > 0 else 0.0
                )) <= TOLERANCE
                for t in EXPECTED_INDEX for d in docs
            )
        )
        report("tfidf_normalization.run_all from CSVs", run_all_ok, "CSV pipeline mismatch")
    else:
        report("tfidf_normalization.run_all from CSVs", False, "missing weighted_tf.csv or df_idf.csv")

    for fname in ("tf-idf.csv", "doc_lengths.csv", "normalized_tfidf.csv"):
        fpath = os.path.join(OUTPUT_DIR, fname)
        if not os.path.isfile(fpath):
            report(f"output/{fname} exists", False, "not found: " + fpath)
        else:
            fields, rows = _read_csv_rows(fpath)
            if fname == "doc_lengths.csv":
                ok = fields == ["document", "vector_length"] and [r["document"] for r in rows] == docs
            else:
                ok = fields == ["term"] + docs and len(rows) == len(EXPECTED_INDEX)
            report(f"output/{fname} structure", ok, f"fields={fields}, rows={len(rows)}")


# ---------------------------------------------------------
# Test 5: TF-IDF, Normalization & Ranking (Members 2, 3, 5)
# ---------------------------------------------------------
def test_similarity_ranking():
    print("\n--- TF-IDF & Similarity Ranking ---")

    required = [
        INDEX_FILE,
        os.path.join(OUTPUT_DIR, "df_idf.csv"),
        os.path.join(OUTPUT_DIR, "normalized_tfidf.csv"),
    ]
    missing = [p for p in required if not os.path.isfile(p)]
    if missing:
        report("similarity_ranking prerequisites", False, "missing: " + ", ".join(missing))
        return

    all_rankings_csv = similarity_ranking.run_all(
        verbose=False, save=False, use_csv=True, output_dir=OUTPUT_DIR
    )
    all_rankings_idx = similarity_ranking.run_all(
        verbose=False, save=False, use_csv=False, output_dir=OUTPUT_DIR
    )

    expected_rankings = {
        "Phrase: online learning": [("d1", 1.0000), ("d5", 0.4476), ("d2", 0.4226), ("d9", 0.1939)],
        "Phrase: student assessment": [("d3", 0.4226), ("d5", 0.3051), ("d8", 0.2731)],
        "online learning AND student assessment": [("d5", 0.5322)],
        "online learning AND NOT student assessment": [("d1", 1.0000), ("d2", 0.4226), ("d9", 0.1939)],
    }

    expected_q_lengths = {
        "Phrase: online learning": 0.4096,
        "Phrase: student assessment": 0.4096,
        "online learning AND student assessment": 0.5792,
        "online learning AND NOT student assessment": 0.4096,
    }

    idf = similarity_ranking.load_idf_csv(os.path.join(OUTPUT_DIR, "df_idf.csv"))

    for query_name, expected_list in expected_rankings.items():
        # Query vector length check
        _, q_len = similarity_ranking.build_query_vector(
            similarity_ranking.query_terms_for(query_name), idf
        )
        check_number("query vector length '" + query_name + "'", q_len, expected_q_lengths[query_name])

        for mode_label, rankings in (("use_csv=True", all_rankings_csv), ("use_csv=False", all_rankings_idx)):
            if query_name not in rankings:
                report(f"query '{query_name}' ({mode_label})", False, "missing from rankings")
                continue

            actual_list = rankings[query_name]
            actual_docs = [doc for doc, _ in actual_list]
            expected_docs = [doc for doc, _ in expected_list]
            check_list(f"ranking order '{query_name}' ({mode_label})", actual_docs, expected_docs)

            for (act_doc, act_score), (exp_doc, exp_score) in zip(actual_list, expected_list):
                if act_doc == exp_doc:
                    check_number(
                        f"score '{query_name}' -> {exp_doc} ({mode_label})",
                        act_score,
                        exp_score,
                    )

    # Verify saved Member 5 CSVs in output/
    for fname in ("query_vectors.csv", "similarity_scores.csv", "rankings.csv"):
        fpath = os.path.join(OUTPUT_DIR, fname)
        report(f"output/{fname} exists", os.path.isfile(fpath), "not found: " + fpath)


# ---------------------------------------------------------
# Test 6: GUI Data Loader, Search Engine & Runner Helpers
# ---------------------------------------------------------
def test_gui_logic():
    print("\n--- GUI Data Loader, Search & Runner ---")

    if GUI_DIR not in sys.path:
        sys.path.insert(0, GUI_DIR)

    import helpers as gui_helpers
    import queries as gui_queries
    import runner as gui_runner

    if not os.path.isfile(INDEX_FILE):
        report("GUI default output prerequisites", False, "not found: " + INDEX_FILE)
        return

    try:
        data = gui_helpers.load_data(output_dir=OUTPUT_DIR)
        report("GUI load_data default output", True)
    except Exception as exc:
        report("GUI load_data default output", False, f"{type(exc).__name__}: {exc}")
        return

    check_number("GUI loaded N", data["N"], 10)
    check_number("GUI loaded terms count", len(data["terms"]), len(EXPECTED_INDEX))
    check_list("GUI loaded docs order", data["docs"], EXPECTED_DOCS)

    gui_cases = [
        ("Phrase", "online learning", ["d1", "d2", "d5", "d9"], 0.4096,
         [("d1", 1.0000), ("d5", 0.4476), ("d2", 0.4226), ("d9", 0.1939)]),
        ("Phrase", "student assessment", ["d3", "d5", "d8"], 0.4096,
         [("d3", 0.4226), ("d5", 0.3051), ("d8", 0.2731)]),
        ("AND", "online learning AND student assessment", ["d5"], 0.5792,
         [("d5", 0.5322)]),
        ("AND NOT", "online learning AND NOT student assessment", ["d1", "d2", "d9"], 0.4096,
         [("d1", 1.0000), ("d2", 0.4226), ("d9", 0.1939)]),
        ("Term", "courses", ["d5"], 1.0000,
         [("d5", 0.7448)]),
    ]

    for mode, query, exp_docs, exp_qlen, exp_rank in gui_cases:
        docs, _, qlen, ranking = gui_queries.evaluate_query(data, query, mode)
        check_list(f"GUI {mode} docs '{query}'", docs, exp_docs)
        check_number(f"GUI {mode} qlen '{query}'", qlen, exp_qlen)
        check_list(f"GUI {mode} rank order '{query}'", [d for d, _ in ranking], [d for d, _ in exp_rank])
        if ranking and len(ranking) == len(exp_rank):
            check_number(f"GUI {mode} top score '{query}'", ranking[0][1], exp_rank[0][1])

    if os.path.isdir(DATASET_DIR):
        report("GUI runner output_matches_dataset (Default)",
               gui_runner.output_matches_dataset(DATASET_DIR, OUTPUT_DIR),
               "output/ does not match Dataset/")

        check_number("GUI loaded doc_texts count", len(data.get("doc_texts", {})), 10)
        d5_snip, d5_spans = gui_queries.build_context_snippet(
            data["doc_texts"].get("d5", ""),
            [(1, 2, "match1"), (8, 9, "match1")],
        )
        check_list(
            "GUI snippet d5 multi-match spans",
            [(d5_snip[s:e], tag) for s, e, tag in d5_spans],
            [("online learning", "match1"), ("online learning", "match1")],
        )
        long_text = " ".join(f"w{i}" for i in range(1, 36))
        long_snip, long_spans = gui_queries.build_context_snippet(
            long_text, [(2, 3, "match1"), (30, 31, "match2")]
        )
        report(
            "GUI snippet long doc uses ' ... || ... ' separator",
            " ... || ... " in long_snip and [(long_snip[s:e], tag) for s, e, tag in long_spans] == [
                ("w2 w3", "match1"), ("w30 w31", "match2")
            ],
            f"got {long_snip!r}",
        )

    import tests_page as gui_tests_page
    sample_stdout = (
        "--- Positional Index ---\n"
        "PASS  sample check\n"
        "FAIL  sample fail   expected 1, got 2\n"
    )
    parsed_sample = gui_tests_page.parse_test_output(sample_stdout)
    check_list(
        "GUI tests_page parses grouped PASS/FAIL output",
        parsed_sample,
        [
            ("Positional Index", "PASS", "sample check", ""),
            ("Positional Index", "FAIL", "sample fail", "expected 1, got 2"),
        ],
    )


# ---------------------------------------------------------
# Test 7: Multi-Dataset Pipeline Support (Custom Dataset)
# ---------------------------------------------------------
def test_custom_dataset_pipeline():
    print("\n--- Multi-Dataset Pipeline (Custom Dataset) ---")

    if not os.path.isdir(HEALTHCARE_DIR):
        report("Healthcare dataset directory exists", False, "not found: " + HEALTHCARE_DIR)
        return

    if GUI_DIR not in sys.path:
        sys.path.insert(0, GUI_DIR)

    import helpers as gui_helpers
    import queries as gui_queries
    import runner as gui_runner

    txt_files = gui_runner.list_txt_files(HEALTHCARE_DIR)
    check_number("Healthcare .txt file count", len(txt_files), 10)

    # Build Part A index without Spark socket overhead, then run all Part B stages in temp dir
    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_index = gui_runner._expected_index(HEALTHCARE_DIR)
        sorted_index = {
            term: {
                doc: postings[doc]
                for doc in sorted(postings, key=positional_index_spark.doc_number)
            }
            for term, postings in sorted(raw_index.items())
        }
        tmp_index = os.path.join(tmp_dir, "positional_index.json")
        with open(tmp_index, "w", encoding="utf-8") as f:
            json.dump(sorted_index, f, indent=2)

        prev_env = os.environ.get("IR_OUTPUT_DIR")
        os.environ["IR_OUTPUT_DIR"] = tmp_dir
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                importlib.reload(sys.modules["partB.tf_df_idf"]) if "partB.tf_df_idf" in sys.modules else __import__("partB.tf_df_idf")
            _, lengths, norm = tfidf_normalization.run_all(output_dir=tmp_dir, verbose=False, save=True)
            pb_res = phrase_boolean.run_phrase_boolean_queries(
                index_path=tmp_index, verbose=False,
                phrase_1="patient care", phrase_2="medical research"
            )
            similarity_ranking.run_all(verbose=False, save=True, use_csv=True, output_dir=tmp_dir)
        finally:
            if prev_env is None:
                os.environ.pop("IR_OUTPUT_DIR", None)
            else:
                os.environ["IR_OUTPUT_DIR"] = prev_env

        check_list("Healthcare phrase 'patient care'", pb_res["phrase_1"], ["d1", "d5", "d6"])
        check_list("Healthcare phrase 'medical research'", pb_res["phrase_2"], ["d3", "d5", "d8"])
        check_list("Healthcare AND", pb_res["and"], ["d5"])
        check_list("Healthcare AND NOT", pb_res["and_not"], ["d1", "d6"])

        unit_ok = all(
            abs(math.sqrt(sum(norm[t][d] ** 2 for t in norm)) - 1.0) <= TOLERANCE
            for d in lengths
        )
        report("Healthcare normalized vectors L2 norm = 1.0", unit_ok, "non-unit vector detected")

        report("Healthcare output_matches_dataset",
               gui_runner.output_matches_dataset(HEALTHCARE_DIR, tmp_dir),
               "generated outputs do not satisfy runner checks")

        hc_data = gui_helpers.load_data(output_dir=tmp_dir, dataset_path=HEALTHCARE_DIR)
        docs, _, qlen, ranking = gui_queries.evaluate_query(hc_data, "patient care", "Phrase")
        check_list("Healthcare GUI query 'patient care'", docs, ["d1", "d5", "d6"])
        report("Healthcare GUI top ranked doc is d1",
               len(ranking) == 3 and ranking[0][0] == "d1" and qlen > 0,
               f"got ranking={ranking}, qlen={qlen}")

        import tests_page as gui_tests_page
        hc_data["is_default"] = False
        hc_test_rows = gui_tests_page.run_custom_dataset_tests(hc_data)
        hc_failed = [r for r in hc_test_rows if r[1] == "FAIL"]
        report("Healthcare GUI custom dataset tests all pass",
               len(hc_test_rows) >= 20 and len(hc_failed) == 0,
               f"failed={hc_failed}")


def main():
    test_positional_index()
    test_phrase_queries()
    tf_df_idf_mod = test_tf_df_idf()
    test_tfidf_normalization(tf_df_idf_mod)
    test_similarity_ranking()
    test_gui_logic()
    test_custom_dataset_pipeline()

    print("\n==============================")
    print("Passed: " + str(passed) + "   Failed: " + str(failed))
    print("==============================")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

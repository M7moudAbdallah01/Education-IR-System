import math
import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path

from helpers import (
    BG, BORDER, BTN, BTN_ACTIVE, BTN_HOVER, DARK, FONT, RED, SOFT,
    doc_order, load_doc_texts, make_scrollable_page, make_table, title
)
from queries import evaluate_query, phrase_matches


TOLERANCE = 1e-4

SECTION_ALIASES = {
    "Positional Index": "Positional Index",
    "Phrase and Boolean Queries": "Phrase & Boolean Queries",
    "TF, Weighted TF, DF & IDF": "TF, Weighted TF, DF & IDF",
    "TF-IDF & Normalization": "TF-IDF & Normalization",
    "TF-IDF & Similarity Ranking": "Similarity Ranking",
    "GUI Data Loader, Search & Runner": "GUI Search & Loader",
    "Multi-Dataset Pipeline (Custom Dataset)": "Multi-Dataset Pipeline",
}


def parse_test_output(stdout):
    """Parse section headers and PASS/FAIL lines from test_results.py stdout."""
    rows = []
    current_section = "General"
    for line in stdout.splitlines():
        section_match = re.match(r"^---\s*(.+?)\s*---$", line.strip())
        if section_match:
            raw_section = section_match.group(1).strip()
            current_section = SECTION_ALIASES.get(raw_section, raw_section)
            continue

        match = re.match(r"^(PASS|FAIL)\s{2}(.*)$", line)
        if not match:
            continue
        status, remainder = match.groups()
        test_name, separator, details = remainder.partition("   ")
        rows.append((current_section, status, test_name.strip(), details.strip() if separator else ""))
    return rows


def run_custom_dataset_tests(data):
    """
    Run read-only mathematical & pipeline consistency checks against the active
    custom dataset without modifying any files in output/.
    """
    rows = []
    index = data.get("index", {})
    terms = data.get("terms", [])
    docs = data.get("docs", [])
    n_docs = data.get("N", len(docs))
    raw_tf = data.get("raw_tf", {})
    weighted_tf = data.get("weighted_tf", {})
    df_map = data.get("df", {})
    idf_map = data.get("idf", {})
    tfidf = data.get("tfidf", {})
    normalized = data.get("normalized", {})
    lengths = data.get("lengths", {})
    output_dir = data.get("output_dir", "")
    dataset_path = data.get("dataset_path", "")

    def add(section, name, ok, details=""):
        rows.append((section, "PASS" if ok else "FAIL", name, "" if ok else details))

    # 1. Positional Index
    sec = "Positional Index"
    add(sec, "positional_index.json exists",
        bool(output_dir) and os.path.isfile(os.path.join(output_dir, "positional_index.json")),
        f"missing in {output_dir}")
    add(sec, "vocabulary is non-empty", len(index) > 0, "index has 0 terms")
    add(sec, "natural document ordering", docs == sorted(docs, key=doc_order),
        f"got {docs}")

    if dataset_path and os.path.isdir(dataset_path):
        raw_texts = load_doc_texts(dataset_path)
        rebuilt = {}
        for doc_id, text in raw_texts.items():
            for pos, term in enumerate(text.lower().split(), start=1):
                rebuilt.setdefault(term, {}).setdefault(doc_id, []).append(pos)
        matches_disk = (
            set(rebuilt) == set(index)
            and all(rebuilt[t] == index[t] for t in rebuilt)
        )
        add(sec, "index matches dataset .txt files", matches_disk,
            "positional_index.json differs from .txt files")

    # 2. Phrase & Boolean Queries
    sec = "Phrase & Boolean Queries"
    sample_terms = sorted(terms)
    t1 = sample_terms[0] if sample_terms else ""
    t2 = sample_terms[1] if len(sample_terms) > 1 else t1
    if t1:
        p1_matches = phrase_matches(index, t1)
        p2_matches = phrase_matches(index, t2)
        add(sec, f"phrase match returns postings for '{t1}'",
            set(p1_matches) == set(index.get(t1, {})),
            f"got {sorted(p1_matches)}, expected {sorted(index.get(t1, {}))}")

        and_docs, _, _, _ = evaluate_query(data, f"{t1} AND {t2}", "AND")
        expected_and = sorted(set(p1_matches) & set(p2_matches), key=doc_order)
        add(sec, f"Boolean AND '{t1} AND {t2}'", and_docs == expected_and,
            f"got {and_docs}, expected {expected_and}")

        and_not_docs, _, _, _ = evaluate_query(data, f"{t1} AND NOT {t2}", "AND NOT")
        expected_not = sorted(set(p1_matches) - set(p2_matches), key=doc_order)
        add(sec, f"Boolean AND NOT '{t1} AND NOT {t2}'", and_not_docs == expected_not,
            f"got {and_not_docs}, expected {expected_not}")
    else:
        add(sec, "sample phrase evaluation", False, "no terms available")

    # 3. TF, Weighted TF, DF & IDF
    sec = "TF, Weighted TF, DF & IDF"
    tf_errors = 0
    wtf_errors = 0
    df_errors = 0
    idf_errors = 0
    for term in terms:
        postings = index.get(term, {})
        for doc in docs:
            exp_tf = len(postings.get(doc, []))
            if raw_tf.get(term, {}).get(doc, -1) != exp_tf:
                tf_errors += 1
            exp_wtf = (1 + math.log10(exp_tf)) if exp_tf > 0 else 0.0
            if abs(weighted_tf.get(term, {}).get(doc, -1) - exp_wtf) > TOLERANCE:
                wtf_errors += 1
        exp_df = len(postings)
        if df_map.get(term, -1) != exp_df:
            df_errors += 1
        exp_idf = math.log10(n_docs / exp_df) if (exp_df > 0 and n_docs > 0) else 0.0
        if abs(idf_map.get(term, -1) - exp_idf) > TOLERANCE:
            idf_errors += 1

    add(sec, "raw TF counts match postings", tf_errors == 0, f"{tf_errors} mismatched cell(s)")
    add(sec, "weighted TF = 1 + log10(TF)", wtf_errors == 0, f"{wtf_errors} mismatched cell(s)")
    add(sec, "DF counts match document postings", df_errors == 0, f"{df_errors} mismatched term(s)")
    add(sec, "IDF = log10(N / DF)", idf_errors == 0, f"{idf_errors} mismatched term(s)")
    for fname in ("raw_tf.csv", "weighted_tf.csv", "df_idf.csv"):
        add(sec, f"{fname} exists", bool(output_dir) and os.path.isfile(os.path.join(output_dir, fname)),
            f"missing in {output_dir}")

    # 4. TF-IDF & Normalization
    sec = "TF-IDF & Normalization"
    csv_tol = 2e-4
    tfidf_errors = 0
    norm_errors = 0
    len_errors = 0
    unit_errors = 0
    for doc in docs:
        doc_tfidfs = {
            t: weighted_tf.get(t, {}).get(doc, 0.0) * idf_map.get(t, 0.0)
            for t in terms
        }
        exp_len = math.sqrt(sum(val ** 2 for val in doc_tfidfs.values()))
        if abs(lengths.get(doc, -1) - exp_len) > csv_tol:
            len_errors += 1
        for term, exp_tfidf in doc_tfidfs.items():
            if abs(tfidf.get(term, {}).get(doc, -1) - exp_tfidf) > csv_tol:
                tfidf_errors += 1
            exp_norm = (exp_tfidf / exp_len) if exp_len > 0 else 0.0
            if abs(normalized.get(term, {}).get(doc, -1) - exp_norm) > csv_tol:
                norm_errors += 1
        if exp_len > 0:
            unit_len = math.sqrt(sum(normalized.get(t, {}).get(doc, 0.0) ** 2 for t in terms))
            if abs(unit_len - 1.0) > csv_tol:
                unit_errors += 1

    add(sec, "TF-IDF = weighted TF * IDF", tfidf_errors == 0, f"{tfidf_errors} mismatched cell(s)")
    add(sec, "document vector L2 lengths", len_errors == 0, f"{len_errors} mismatched document(s)")
    add(sec, "normalized TF-IDF = TF-IDF / length", norm_errors == 0, f"{norm_errors} mismatched cell(s)")
    add(sec, "normalized vectors have L2 norm = 1.0", unit_errors == 0, f"{unit_errors} non-unit vector(s)")
    for fname in ("tf-idf.csv", "doc_lengths.csv", "normalized_tfidf.csv"):
        add(sec, f"{fname} exists", bool(output_dir) and os.path.isfile(os.path.join(output_dir, fname)),
            f"missing in {output_dir}")

    # 5. Similarity Ranking
    sec = "Similarity Ranking"
    # Pick a term with DF < N (non-zero IDF) if available so similarity > 0
    informative_term = next((t for t in sample_terms if 0 < df_map.get(t, 0) < n_docs), t1)
    if informative_term:
        q_docs, _, q_len, ranking = evaluate_query(data, informative_term, "Term")
        scores = [score for _, score in ranking]
        add(sec, f"ranking order descending for '{informative_term}'",
            scores == sorted(scores, reverse=True), f"scores={scores}")
        add(sec, f"cosine similarity scores in [0, 1] for '{informative_term}'",
            all(-TOLERANCE <= s <= 1.0 + TOLERANCE for s in scores) and q_len > 0,
            f"scores={scores}, q_len={q_len}")
        add(sec, f"ranked docs match postings for '{informative_term}'",
            sorted([d for d, _ in ranking], key=doc_order) == q_docs,
            f"ranking={[d for d, _ in ranking]}, q_docs={q_docs}")

    for fname in ("query_vectors.csv", "similarity_scores.csv", "rankings.csv"):
        add(sec, f"{fname} exists", bool(output_dir) and os.path.isfile(os.path.join(output_dir, fname)),
            f"missing in {output_dir}")

    return rows


def tests_page(parent, data):
    page, body = make_scrollable_page(parent)
    is_default = data.get("is_default", not data.get("dataset_path"))

    subtitle = (
        "Run the verification suite against the Default Dataset answer key, GUI search, and pipeline outputs."
        if is_default else
        "Run pipeline integrity, TF-IDF math, L2 normalization, and query checks on the active custom dataset."
    )
    title(body, "Tests", subtitle)

    project_root = Path(__file__).resolve().parent.parent
    all_rows = []
    running = {"active": False}

    # --- Controls Bar ---
    controls = tk.Frame(body, bg=BG)
    controls.pack(fill="x", padx=24, pady=(2, 10))

    run_button = tk.Button(
        controls,
        text="Run All Tests",
        command=lambda: run_tests(),
        bg=BTN,
        fg="white",
        activebackground=BTN_HOVER,
        activeforeground="white",
        relief="flat",
        bd=0,
        font=(FONT, 10, "bold"),
        padx=18,
        pady=8,
        cursor="hand2",
    )
    run_button.pack(side="left")
    run_button.bind("<Enter>", lambda _e: run_button.config(bg=BTN_HOVER) if run_button["state"] == "normal" else None)
    run_button.bind("<Leave>", lambda _e: run_button.config(bg=BTN))

    tk.Label(controls, text="Section:", bg=BG, fg=DARK, font=(FONT, 10, "bold")).pack(side="left", padx=(20, 6))
    section_var = tk.StringVar(value="All Sections")
    section_menu = tk.OptionMenu(controls, section_var, "All Sections")
    section_menu.config(
        bg=BTN, fg="white", activebackground=BTN_HOVER, activeforeground="white",
        relief="flat", bd=0, font=(FONT, 9, "bold"), highlightthickness=0
    )
    section_menu["menu"].config(font=(FONT, 9))
    section_menu.pack(side="left")

    tk.Label(controls, text="Status:", bg=BG, fg=DARK, font=(FONT, 10, "bold")).pack(side="left", padx=(16, 6))
    status_var = tk.StringVar(value="All")
    status_menu = tk.OptionMenu(controls, status_var, "All", "PASS", "FAIL")
    status_menu.config(
        bg=BTN, fg="white", activebackground=BTN_HOVER, activeforeground="white",
        relief="flat", bd=0, font=(FONT, 9, "bold"), highlightthickness=0
    )
    status_menu["menu"].config(font=(FONT, 9))
    status_menu.pack(side="left")

    dataset_badge_text = (
        "Mode: Default Dataset (Answer-Key Suite)"
        if is_default else
        f"Mode: Custom Dataset ({os.path.basename(os.path.normpath(data.get('dataset_path', ''))) or 'Active'})"
    )
    tk.Label(controls, text=dataset_badge_text, bg=BG, fg=SOFT, font=(FONT, 9, "bold")).pack(side="right")

    # --- Summary Counter Cards ---
    cards_row = tk.Frame(body, bg=BG)
    cards_row.pack(fill="x", padx=24, pady=(0, 10))
    for col in range(4):
        cards_row.columnconfigure(col, weight=1, uniform="test_cards")

    def _make_card(col, heading, initial_val, fg_color):
        card = tk.Frame(cards_row, bg="white", highlightbackground=BORDER, highlightthickness=1)
        card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0 if col == 3 else 6))
        val_lbl = tk.Label(card, text=initial_val, bg="white", fg=fg_color, font=(FONT, 17, "bold"))
        val_lbl.pack(pady=(10, 2))
        tk.Label(card, text=heading, bg="white", fg=SOFT, font=(FONT, 9, "bold")).pack(pady=(0, 10))
        return val_lbl

    total_lbl = _make_card(0, "Total Tests", "0", DARK)
    passed_lbl = _make_card(1, "Passed", "0", "#2E6F40")
    failed_lbl = _make_card(2, "Failed", "0", RED)

    status_card = tk.Frame(cards_row, bg="white", highlightbackground=BORDER, highlightthickness=1)
    status_card.grid(row=0, column=3, sticky="ew", padx=(6, 0))
    badge_lbl = tk.Label(
        status_card, text="READY", bg="#EFE2CF", fg=DARK,
        font=(FONT, 11, "bold"), padx=14, pady=5
    )
    badge_lbl.pack(pady=(12, 4))
    status_sub_lbl = tk.Label(
        status_card, text="Press Run All Tests to start", bg="white", fg=SOFT, font=(FONT, 9)
    )
    status_sub_lbl.pack(pady=(0, 9))

    # --- Grouped Section Summary Chips ---
    chips_frame = tk.Frame(body, bg=BG)
    chips_frame.pack(fill="x", padx=24, pady=(0, 8))

    # --- Results Table ---
    table_frame, tree = make_table(
        body,
        ("Section", "Status", "Test", "Details"),
        (210, 80, 350, 440),
        height=14,
    )
    table_frame.pack(fill="both", expand=True, padx=24, pady=(0, 8))
    tree.tag_configure("pass_even", background="#FFFFFF", foreground="#3b2a18")
    tree.tag_configure("pass_odd", background="#FBF5EC", foreground="#3b2a18")
    tree.tag_configure("fail_row", background="#FDECEA", foreground=RED)

    # --- Selected Test Details Strip ---
    detail_box = tk.Frame(body, bg="white", highlightbackground=BORDER, highlightthickness=1)
    detail_box.pack(fill="x", padx=24, pady=(0, 16))
    detail_lbl = tk.Label(
        detail_box,
        text="Select any test row to inspect full details.",
        bg="white", fg=SOFT, font=(FONT, 9), anchor="w", wraplength=1100, justify="left",
        padx=10, pady=7,
    )
    detail_lbl.pack(fill="x")

    def _on_row_select(_event):
        selected = tree.selection()
        if not selected:
            return
        values = tree.item(selected[0], "values")
        if values:
            sec, st, name, details = values
            msg = f"[{st}] {sec}  —  {name}"
            if details:
                msg += f"  |  {details}"
            detail_lbl.config(text=msg, fg=RED if st == "FAIL" else DARK)

    tree.bind("<<TreeviewSelect>>", _on_row_select)

    def _apply_filters(*_):
        chosen_sec = section_var.get()
        chosen_status = status_var.get()
        filtered = [
            row for row in all_rows
            if (chosen_sec == "All Sections" or row[0] == chosen_sec)
            and (chosen_status == "All" or row[1] == chosen_status)
        ]
        tree.delete(*tree.get_children())
        for idx, row in enumerate(filtered):
            tag = "fail_row" if row[1] == "FAIL" else ("pass_odd" if idx % 2 else "pass_even")
            tree.insert("", "end", values=row, tags=(tag,))
        page.after_idle(page.update_scrollregion)

    section_var.trace_add("write", _apply_filters)
    status_var.trace_add("write", _apply_filters)

    def _rebuild_section_controls(rows):
        sections = []
        counts = {}
        for sec, st, _, _ in rows:
            if sec not in counts:
                sections.append(sec)
                counts[sec] = [0, 0]
            counts[sec][0] += 1
            if st == "PASS":
                counts[sec][1] += 1

        menu = section_menu["menu"]
        menu.delete(0, "end")
        for opt in ["All Sections"] + sections:
            menu.add_command(label=opt, command=lambda v=opt: section_var.set(v))
        if section_var.get() not in (["All Sections"] + sections):
            section_var.set("All Sections")

        for child in chips_frame.winfo_children():
            child.destroy()

        if not sections:
            return

        chip_buttons = [
            (
                f"All ({len(rows)})",
                "All Sections",
                BTN_ACTIVE if section_var.get() == "All Sections" else "#EFE2CF",
                "white" if section_var.get() == "All Sections" else DARK,
                "#E3C9A3",
            )
        ]
        for sec in sections:
            total_s, pass_s = counts[sec]
            ok = pass_s == total_s
            chip_buttons.append((
                f"{sec}: {pass_s}/{total_s}",
                sec,
                "#E6F4EA" if ok else "#FDECEA",
                "#2E6F40" if ok else RED,
                "#E3C9A3",
            ))

        cols = 4
        for idx, (label_text, target_sec, cbg, cfg, active_bg) in enumerate(chip_buttons):
            btn = tk.Button(
                chips_frame,
                text=label_text,
                command=lambda s=target_sec: section_var.set(s),
                bg=cbg, fg=cfg,
                activebackground=active_bg, activeforeground=DARK,
                relief="flat", bd=0, font=(FONT, 8, "bold"), padx=10, pady=4, cursor="hand2"
            )
            btn.grid(row=idx // cols, column=idx % cols, sticky="w", padx=(0, 6), pady=2)

    def _finish_run(rows, return_code, stderr):
        if not page.winfo_exists():
            return
        running["active"] = False
        run_button.config(state="normal", bg=BTN)

        all_rows.clear()
        all_rows.extend(rows)

        total = len(rows)
        passed = sum(1 for r in rows if r[1] == "PASS")
        failed = sum(1 for r in rows if r[1] == "FAIL")

        total_lbl.config(text=str(total))
        passed_lbl.config(text=str(passed))
        failed_lbl.config(text=str(failed))

        if rows:
            if failed == 0:
                badge_lbl.config(text="ALL PASSED", bg="#E6F4EA", fg="#2E6F40")
                status_sub_lbl.config(text=f"{passed} of {total} checks passed", fg="#2E6F40")
            else:
                badge_lbl.config(text="FAILED", bg="#FDECEA", fg=RED)
                status_sub_lbl.config(text=f"{failed} check(s) failed", fg=RED)
        elif return_code == 0:
            badge_lbl.config(text="NO RESULTS", bg="#EFE2CF", fg=DARK)
            status_sub_lbl.config(text="Process finished with no PASS/FAIL output", fg=SOFT)
        else:
            detail_lines = (stderr or "").strip().splitlines()
            msg = detail_lines[-1] if detail_lines else f"Exit code {return_code}"
            badge_lbl.config(text="ERROR", bg="#FDECEA", fg=RED)
            status_sub_lbl.config(text=msg[:60], fg=RED)
            detail_lbl.config(text=f"Test execution error: {msg}", fg=RED)

        _rebuild_section_controls(rows)
        _apply_filters()

    def run_tests():
        if running["active"]:
            return
        running["active"] = True
        run_button.config(state="disabled", bg=BTN_ACTIVE)
        badge_lbl.config(text="RUNNING...", bg="#FFF3CD", fg="#7A4B2A")
        status_sub_lbl.config(text="Executing verification checks...", fg=SOFT)
        detail_lbl.config(text="Running tests...", fg=SOFT)
        tree.delete(*tree.get_children())

        def worker():
            try:
                if is_default:
                    process = subprocess.run(
                        [sys.executable, "test_results.py"],
                        cwd=project_root,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=300,
                        check=False,
                    )
                    result = (parse_test_output(process.stdout), process.returncode, process.stderr)
                else:
                    rows = run_custom_dataset_tests(data)
                    rc = 1 if any(r[1] == "FAIL" for r in rows) else 0
                    result = (rows, rc, "")
            except subprocess.TimeoutExpired:
                result = ([], 1, "The test process exceeded the 5-minute time limit.")
            except Exception as error:
                result = ([], 1, f"{type(error).__name__}: {error}")

            if page.winfo_exists():
                page.after(0, lambda: _finish_run(*result))

        threading.Thread(target=worker, daemon=True).start()

    return page

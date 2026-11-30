import math
import re
import tkinter as tk
from tkinter import ttk

from helpers import (
    BG, BTN, BTN_HOVER, BTN_ACTIVE, BORDER, DARK, SOFT, FONT,
    fmt, doc_order, make_scrollable_page, make_table, fill, title,
    load_doc_texts, bind_inner_scroll
)


PHRASE_1 = "online learning"
PHRASE_2 = "student assessment"


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def phrase_matches(index, phrase):
    words = tokens(phrase)
    if not words:
        return {}

    postings = [index.get(word, {}) for word in words]
    if any(not posting for posting in postings):
        return {}

    common_documents = set(postings[0])
    for posting in postings[1:]:
        common_documents.intersection_update(posting)

    matches = {}
    for document in common_documents:
        starts = [
            start for start in postings[0][document]
            if all(
                start + offset in postings[offset].get(document, [])
                for offset in range(1, len(words))
            )
        ]
        if starts:
            matches[document] = [
                (start, start + len(words) - 1) for start in starts
            ]
    return matches


def evaluate_query(data, query, mode):
    query_text = query.strip()
    if not query_text:
        raise ValueError("Please enter a search query.")

    index = data.get("index", {})

    if mode == "AND NOT":
        parts = re.split(r"\s+AND\s+NOT\s+", query_text, flags=re.IGNORECASE)
        if len(parts) != 2 or not all(tokens(part) for part in parts):
            raise ValueError("Enter two phrases in this format: phrase AND NOT phrase.")
        first_matches = phrase_matches(index, parts[0])
        second_matches = phrase_matches(index, parts[1])
        documents = sorted(set(first_matches) - set(second_matches), key=doc_order)
        query_terms = tokens(parts[0])

    elif mode == "AND":
        parts = re.split(r"\s+AND\s+", query_text, flags=re.IGNORECASE)
        if len(parts) != 2 or not all(tokens(part) for part in parts):
            raise ValueError("Enter two phrases in this format: phrase AND phrase.")
        first_matches = phrase_matches(index, parts[0])
        second_matches = phrase_matches(index, parts[1])
        documents = sorted(set(first_matches).intersection(second_matches), key=doc_order)
        query_terms = tokens(parts[0]) + tokens(parts[1])

    elif mode == "Phrase":
        matches = phrase_matches(index, query_text)
        documents = sorted(matches, key=doc_order)
        query_terms = tokens(query_text)

    elif mode == "Term":
        query_terms = tokens(query_text)
        if len(query_terms) != 1:
            raise ValueError("Term mode accepts exactly one word.")
        postings = index.get(query_terms[0], {})
        documents = sorted(postings, key=doc_order)
        matches = {
            doc: [(position, position) for position in positions]
            for doc, positions in postings.items()
        }

    else:
        raise ValueError(f"Unsupported search mode: {mode}")

    term_counts = {}
    for term in query_terms:
        term_counts[term] = term_counts.get(term, 0) + 1

    idf_values = data.get("idf", {})
    query_weights = {
        term: (1 + math.log10(freq)) * idf_values.get(term, 0)
        for term, freq in term_counts.items()
    }
    query_length = math.sqrt(sum(weight * weight for weight in query_weights.values()))
    normalized_query = {
        term: weight / query_length if query_length else 0
        for term, weight in query_weights.items()
    }

    normalized_matrix = data.get("normalized", {})
    ranking = sorted(
        (
            (
                doc,
                sum(
                    normalized_query.get(term, 0)
                    * normalized_matrix.get(term, {}).get(doc, 0)
                    for term in normalized_query
                )
            )
            for doc in documents
        ),
        key=lambda item: (-item[1], doc_order(item[0]))
    )

    query_vector = [
        (term, term_counts[term], query_weights[term], normalized_query[term])
        for term in term_counts
    ]
    return documents, query_vector, query_length, ranking


def _button(parent, text, command, active=False):
    normal = BTN_ACTIVE if active else BTN
    button = tk.Button(
        parent,
        text=text,
        command=command,
        bg=normal,
        fg="white",
        activebackground=BTN_HOVER,
        activeforeground="white",
        relief="flat",
        bd=0,
        font=(FONT, 9, "bold"),
        padx=12,
        pady=7,
        cursor="hand2"
    )
    button.normal_color = normal
    button.bind("<Enter>", lambda _event: button.config(bg=BTN_HOVER))
    button.bind("<Leave>", lambda _event: button.config(bg=button.normal_color))
    return button


def _positions_text(found):
    if not found:
        return "-"
    return ", ".join(
        str(start) if start == end else f"{start}-{end}"
        for start, end in found
    )


def build_context_snippet(text, tagged_spans, context_words=3, max_full_tokens=24):
    """
    Build a readable snippet from `text` and map 1-based (start, end, tag)
    token spans to relative character offsets [(char_start, char_end, tag), ...].
    Long documents use context windows joined by ' ... || ... '.
    """
    clean_text = " ".join((text or "").split())
    if not clean_text:
        return "(document text unavailable)", []

    token_matches = list(re.finditer(r"\S+", clean_text))
    total = len(token_matches)
    if not token_matches:
        return clean_text, []

    valid = [
        (start, end, tag)
        for start, end, tag in tagged_spans
        if 1 <= start <= end <= total
    ]
    if not valid:
        return clean_text, []

    if total <= max_full_tokens:
        windows = [(1, total)]
    else:
        raw_windows = sorted(
            (max(1, start - context_words), min(total, end + context_words))
            for start, end, _ in valid
        )
        windows = [raw_windows[0]]
        for w_start, w_end in raw_windows[1:]:
            prev_start, prev_end = windows[-1]
            if w_start <= prev_end + 1:
                windows[-1] = (prev_start, max(prev_end, w_end))
            else:
                windows.append((w_start, w_end))

    parts = []
    char_spans = []
    cursor = 0

    for idx, (w_start, w_end) in enumerate(windows):
        if idx > 0:
            sep = " ... || ... "
            parts.append(sep)
            cursor += len(sep)

        prefix = "..." if (idx == 0 and w_start > 1) else ""
        suffix = "..." if (idx == len(windows) - 1 and w_end < total) else ""

        win_char_start = token_matches[w_start - 1].start()
        win_char_end = token_matches[w_end - 1].end()
        win_text = clean_text[win_char_start:win_char_end]

        chunk = f"{prefix}{win_text}{suffix}"
        parts.append(chunk)

        base_offset = cursor + len(prefix) - win_char_start
        for s_pos, e_pos, tag in valid:
            if w_start <= s_pos and e_pos <= w_end:
                c_start = token_matches[s_pos - 1].start() + base_offset
                c_end = token_matches[e_pos - 1].end() + base_offset
                char_spans.append((c_start, c_end, tag))

        cursor += len(chunk)

    return "".join(parts), char_spans


def _render_snippets(snippet_box, entries, empty_message="No matching documents for this query."):
    """Populate the read-only tk.Text snippet panel with highlighted matches."""
    snippet_box.config(state="normal")
    snippet_box.delete("1.0", "end")
    snippet_box._doc_anchors = {}

    if not entries:
        snippet_box.insert("1.0", empty_message, ("empty",))
        snippet_box.config(state="disabled")
        return

    for idx, (doc, meta_text, text, tagged_spans) in enumerate(entries):
        if idx > 0:
            snippet_box.insert("end", "\n\n")

        anchor = snippet_box.index("end-1c")
        snippet_box._doc_anchors[doc] = anchor
        card_tags = ("odd_bg",) if idx % 2 else ()

        snippet_box.insert("end", doc, ("doc_id",) + card_tags)
        snippet_box.insert("end", f"   ({meta_text})\n", ("positions",) + card_tags)

        snippet_text, char_spans = build_context_snippet(text, tagged_spans)
        body_start = snippet_box.index("end-1c")
        snippet_box.insert("end", snippet_text, ("body",) + card_tags)

        # Style ' ... || ... ' separators gently without overriding match spans
        sep = " ... || ... "
        search_from = 0
        while True:
            pos = snippet_text.find(sep, search_from)
            if pos == -1:
                break
            snippet_box.tag_add(
                "sep",
                f"{body_start}+{pos}c",
                f"{body_start}+{pos + len(sep)}c",
            )
            search_from = pos + len(sep)

        for c_start, c_end, tag in char_spans:
            snippet_box.tag_add(
                tag,
                f"{body_start}+{c_start}c",
                f"{body_start}+{c_end}c",
            )

    snippet_box.config(state="disabled")
    snippet_box.yview_moveto(0.0)


def _result_tables(parent, boolean=False, is_default=True):
    area = tk.Frame(parent, bg=BG)
    area.pack(fill="both", expand=True, padx=20, pady=(6, 14))

    area.columnconfigure(0, weight=5, uniform="result_columns")
    area.columnconfigure(1, weight=3, uniform="result_columns")
    area.columnconfigure(2, weight=3, uniform="result_columns")
    area.rowconfigure(1, weight=1)

    match_columns = (
        (("Document", f'"{PHRASE_1}"', f'"{PHRASE_2}"') if is_default
         else ("Document", "First phrase", "Second phrase"))
        if boolean else ("Document", "Positions / ranges")
    )
    match_widths = (95, 145, 145) if boolean else (110, 260)

    tk.Label(
        area, text="Matching documents", bg=BG, fg=SOFT,
        font=(FONT, 10, "bold"), anchor="w"
    ).grid(row=0, column=0, sticky="w", padx=5, pady=(0, 4))

    match_panel = tk.Frame(area, bg=BG)
    match_panel.grid(row=1, column=0, sticky="nsew", padx=5)
    match_panel.columnconfigure(0, weight=1)
    match_panel.rowconfigure(0, weight=0)
    match_panel.rowconfigure(1, weight=0)
    match_panel.rowconfigure(2, weight=1)

    match_frame, match_tree = make_table(match_panel, match_columns, match_widths, height=5)
    match_frame.grid(row=0, column=0, sticky="ew")

    snippet_header = tk.Frame(match_panel, bg=BG)
    snippet_header.grid(row=1, column=0, sticky="ew", pady=(8, 3))
    tk.Label(
        snippet_header, text="Document text & highlighted matches", bg=BG, fg=SOFT,
        font=(FONT, 9, "bold"), anchor="w"
    ).pack(side="left")

    if boolean:
        tk.Label(
            snippet_header, text=" Phrase 1 ", bg="#F2C94C", fg="#3B2313",
            font=(FONT, 8, "bold"), padx=4, pady=1
        ).pack(side="right", padx=(4, 0))
        tk.Label(
            snippet_header, text=" Phrase 2 ", bg="#E6C280", fg="#3B2313",
            font=(FONT, 8, "bold"), padx=4, pady=1
        ).pack(side="right")

    snippet_frame = tk.Frame(
        match_panel, bg="white", highlightbackground=BORDER, highlightthickness=1
    )
    snippet_frame.grid(row=2, column=0, sticky="nsew")
    snippet_frame.rowconfigure(0, weight=1)
    snippet_frame.columnconfigure(0, weight=1)

    snippet_box = tk.Text(
        snippet_frame,
        wrap="word",
        bg="white",
        fg="#3B2313",
        font=(FONT, 10),
        padx=10,
        pady=8,
        bd=0,
        highlightthickness=0,
        cursor="arrow",
        state="disabled",
        height=8,
    )
    snippet_scroll = ttk.Scrollbar(snippet_frame, orient="vertical", command=snippet_box.yview)
    snippet_box.configure(yscrollcommand=snippet_scroll.set)
    snippet_box.grid(row=0, column=0, sticky="nsew")
    snippet_scroll.grid(row=0, column=1, sticky="ns")

    snippet_box.tag_configure("odd_bg", background="#FBF5EC")
    snippet_box.tag_configure("doc_id", font=(FONT, 10, "bold"), foreground=DARK)
    snippet_box.tag_configure("positions", font=(FONT, 9, "bold"), foreground=SOFT)
    snippet_box.tag_configure("body", font=(FONT, 10), foreground="#3B2313")
    snippet_box.tag_configure("sep", font=(FONT, 9, "bold"), foreground=SOFT)
    snippet_box.tag_configure("empty", font=(FONT, 10, "italic"), foreground=SOFT)
    snippet_box.tag_configure("match1", font=(FONT, 10, "bold"), background="#F2C94C", foreground="#3B2313")
    snippet_box.tag_configure("match2", font=(FONT, 10, "bold"), background="#E6C280", foreground="#3B2313")
    snippet_box.tag_raise("match1")
    snippet_box.tag_raise("match2")
    snippet_box._doc_anchors = {}
    bind_inner_scroll(snippet_box)

    def _on_select_doc(_event):
        selected = match_tree.selection()
        if not selected:
            return
        values = match_tree.item(selected[0], "values")
        if values:
            anchor = snippet_box._doc_anchors.get(values[0])
            if anchor:
                snippet_box.see(anchor)

    match_tree.bind("<<TreeviewSelect>>", _on_select_doc)

    other_specs = [
        (1, "Query vector", ("Term", "TF", "TF-IDF", "Normalized"), (85, 55, 85, 95)),
        (2, "Ranking", ("Rank", "Document", "Cosine similarity"), (55, 95, 130)),
    ]

    trees = [match_tree]
    for column, heading, columns, widths in other_specs:
        tk.Label(
            area, text=heading, bg=BG, fg=SOFT,
            font=(FONT, 10, "bold"), anchor="w"
        ).grid(row=0, column=column, sticky="w", padx=5, pady=(0, 4))

        frame, tree = make_table(area, columns, widths, height=9)
        frame.grid(row=1, column=column, sticky="nsew", padx=5)
        trees.append(tree)

    return trees, snippet_box


def _fill_results(data, trees, snippet_box, query_text, mode, summary):
    documents, vector, query_length, ranking = evaluate_query(data, query_text, mode)
    doc_texts = data.get("doc_texts")
    if doc_texts is None:
        doc_texts = load_doc_texts(data.get("dataset_path"))

    snippet_entries = []

    if mode == "Phrase":
        found = phrase_matches(data.get("index", {}), query_text)
        rows = [
            (doc, _positions_text(found.get(doc, [])))
            for doc in documents
        ]
        fill(trees[0], rows)
        for doc in documents:
            spans = found.get(doc, [])
            snippet_entries.append((
                doc,
                f"positions: {_positions_text(spans)}",
                doc_texts.get(doc, ""),
                [(start, end, "match1") for start, end in spans],
            ))

    else:
        parts = re.split(
            r"\s+AND(?:\s+NOT)?\s+",
            query_text.strip(),
            flags=re.IGNORECASE
        )
        first_phrase = parts[0].strip()
        second_phrase = parts[1].strip()
        first = phrase_matches(data.get("index", {}), first_phrase)
        second = phrase_matches(data.get("index", {}), second_phrase)
        rows = [
            (
                doc,
                _positions_text(first.get(doc, [])),
                _positions_text(second.get(doc, []))
            )
            for doc in documents
        ]
        fill(trees[0], rows)
        for doc in documents:
            first_spans = first.get(doc, [])
            second_spans = second.get(doc, [])
            if mode == "AND":
                meta = (
                    f'"{first_phrase}": {_positions_text(first_spans)}  |  '
                    f'"{second_phrase}": {_positions_text(second_spans)}'
                )
                tagged = (
                    [(start, end, "match1") for start, end in first_spans]
                    + [(start, end, "match2") for start, end in second_spans]
                )
            else:
                meta = f'"{first_phrase}": {_positions_text(first_spans)}'
                tagged = [(start, end, "match1") for start, end in first_spans]
            snippet_entries.append((doc, meta, doc_texts.get(doc, ""), tagged))

    _render_snippets(snippet_box, snippet_entries)

    fill(trees[1], [
        (term, frequency, fmt(weight), fmt(normalized))
        for term, frequency, weight, normalized in vector
    ])
    fill(trees[2], [
        (rank, document, fmt(score))
        for rank, (document, score) in enumerate(ranking, start=1)
    ])

    summary.config(
        text=(
            f'{len(documents)} matching document(s)  |  '
            f'Query vector length = {fmt(query_length)}'
        ),
        fg=DARK
    )


def phrase_page(parent, data):
    page, body = make_scrollable_page(parent)
    # The assigned phrases belong to the Default Dataset only.
    is_default = data.get("is_default", not data.get("dataset_path"))
    title(
        body,
        "Phrase Search",
        ("Choose one of the assigned phrases or enter your own phrase to search."
         if is_default else "Enter a phrase to search in the selected dataset.")
    )

    summary = tk.Label(
        body, text=("Choose a phrase or enter a custom phrase." if is_default
                    else "Type a phrase and press Search."),
        bg=BG, fg=DARK, font=(FONT, 10, "bold"), anchor="w"
    )
    summary.pack(fill="x", padx=24, pady=(2, 8))

    preset_row = tk.Frame(body, bg=BG)
    if is_default:
        preset_row.pack(fill="x", padx=24, pady=(0, 8))
    tk.Label(
        preset_row, text="Assigned phrases:",
        bg=BG, fg=DARK, font=(FONT, 10, "bold")
    ).pack(side="left", padx=(0, 8))

    def run(phrase):
        try:
            _fill_results(data, trees, snippet_box, phrase, "Phrase", summary)
        except (ValueError, KeyError, TypeError) as error:
            summary.config(text=str(error), fg="#A8432F")
            for tree in trees:
                fill(tree, [])
            _render_snippets(snippet_box, [], str(error))
        page.after_idle(page.update_scrollregion)

    for phrase in (PHRASE_1, PHRASE_2):
        _button(
            preset_row,
            f'"{phrase}"',
            lambda value=phrase: run(value)
        ).pack(side="left", padx=5)

    custom_row = tk.Frame(body, bg=BG)
    custom_row.pack(fill="x", padx=24, pady=(0, 8))
    tk.Label(
        custom_row, text="Custom phrase:",
        bg=BG, fg=DARK, font=(FONT, 10, "bold")
    ).pack(side="left")

    custom_phrase = tk.StringVar()
    entry = tk.Entry(custom_row, textvariable=custom_phrase, font=(FONT, 11), width=42)
    entry.pack(side="left", padx=8)

    _button(
        custom_row, "Search",
        lambda: run(custom_phrase.get())
    ).pack(side="left")

    entry.bind("<Return>", lambda _event: run(custom_phrase.get()))

    trees, snippet_box = _result_tables(body, boolean=False, is_default=is_default)
    if is_default:
        run(PHRASE_1)
    else:
        _render_snippets(snippet_box, [], "Enter a phrase and press Search to view highlighted document text.")
    return page


def boolean_page(parent, data):
    page, body = make_scrollable_page(parent)
    # The assigned queries belong to the Default Dataset only.
    is_default = data.get("is_default", not data.get("dataset_path"))
    title(
        body,
        "Boolean Queries",
        ("Run the assigned Boolean queries or enter two custom phrases and choose AND / AND NOT."
         if is_default else
         "Enter two phrases and choose AND / AND NOT to search the selected dataset.")
    )

    summary = tk.Label(
        body, text=("Choose an assigned query or create your own." if is_default
                    else "Type two phrases, choose an operator and press Run Custom Query."),
        bg=BG, fg=DARK, font=(FONT, 10, "bold"), anchor="w"
    )
    summary.pack(fill="x", padx=24, pady=(2, 8))

    preset_row = tk.Frame(body, bg=BG)
    if is_default:
        preset_row.pack(fill="x", padx=24, pady=(0, 8))
    tk.Label(
        preset_row, text="Assigned queries:",
        bg=BG, fg=DARK, font=(FONT, 10, "bold")
    ).pack(side="left", padx=(0, 8))

    def run(first_phrase, operator, second_phrase):
        query_text = f"{first_phrase.strip()} {operator} {second_phrase.strip()}"
        try:
            _fill_results(data, trees, snippet_box, query_text, operator, summary)
        except (ValueError, KeyError, TypeError) as error:
            summary.config(text=str(error), fg="#A8432F")
            for tree in trees:
                fill(tree, [])
            _render_snippets(snippet_box, [], str(error))
        page.after_idle(page.update_scrollregion)

    _button(
        preset_row,
        f'"{PHRASE_1}" AND "{PHRASE_2}"',
        lambda: run(PHRASE_1, "AND", PHRASE_2)
    ).pack(side="left", padx=5)

    _button(
        preset_row,
        f'"{PHRASE_1}" AND NOT "{PHRASE_2}"',
        lambda: run(PHRASE_1, "AND NOT", PHRASE_2)
    ).pack(side="left", padx=5)

    custom_box = tk.Frame(body, bg=BG)
    custom_box.pack(fill="x", padx=24, pady=(0, 8))

    tk.Label(
        custom_box, text="First phrase:",
        bg=BG, fg=DARK, font=(FONT, 10, "bold")
    ).grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)

    first_value = tk.StringVar(value=PHRASE_1 if is_default else "")
    first_entry = tk.Entry(custom_box, textvariable=first_value, font=(FONT, 10), width=25)
    first_entry.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=3)

    tk.Label(
        custom_box, text="Operator:",
        bg=BG, fg=DARK, font=(FONT, 10, "bold")
    ).grid(row=0, column=2, sticky="w", padx=(0, 6), pady=3)

    operator_value = tk.StringVar(value="AND")
    operator_menu = tk.OptionMenu(custom_box, operator_value, "AND", "AND NOT")
    operator_menu.config(
        bg=BTN, fg="white", activebackground=BTN_HOVER,
        activeforeground="white", relief="flat", bd=0,
        font=(FONT, 9, "bold"), highlightthickness=0
    )
    operator_menu["menu"].config(font=(FONT, 9))
    operator_menu.grid(row=0, column=3, sticky="w", padx=(0, 12), pady=3)

    tk.Label(
        custom_box, text="Second phrase:",
        bg=BG, fg=DARK, font=(FONT, 10, "bold")
    ).grid(row=0, column=4, sticky="w", padx=(0, 6), pady=3)

    second_value = tk.StringVar(value=PHRASE_2 if is_default else "")
    second_entry = tk.Entry(custom_box, textvariable=second_value, font=(FONT, 10), width=25)
    second_entry.grid(row=0, column=5, sticky="w", padx=(0, 8), pady=3)

    _button(
        custom_box, "Run Custom Query",
        lambda: run(first_value.get(), operator_value.get(), second_value.get())
    ).grid(row=0, column=6, sticky="w", pady=3)

    first_entry.bind(
        "<Return>",
        lambda _event: run(first_value.get(), operator_value.get(), second_value.get())
    )
    second_entry.bind(
        "<Return>",
        lambda _event: run(first_value.get(), operator_value.get(), second_value.get())
    )

    trees, snippet_box = _result_tables(body, boolean=True, is_default=is_default)
    if is_default:
        run(PHRASE_1, "AND", PHRASE_2)
    else:
        _render_snippets(snippet_box, [], "Enter two phrases and run a query to view highlighted document text.")
    return page
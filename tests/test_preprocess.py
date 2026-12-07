from linuxlens.preprocess import (CLEAN, STRIPPED, TITLE_ONLY, Tokenizer, display_body, normalize_title, search_text,
                                  snippet, strip_duplicate_notice, strip_html)


def test_tokenizer_keeps_paths_and_commands():
    assert Tokenizer()("Edit /etc/fstab with vim; run apt-get") == ["edit", "etc/fstab", "with", "vim", "run", "apt-get"]


def test_stopwords_removed():
    assert Tokenizer(stopwords=True)("how do I mount the drive") == ["mount", "drive"]


def test_stemming_skips_non_alpha_tokens():
    tokens = Tokenizer(stem=True)("mounting drives python3.12")
    assert tokens[0] == "mount"
    assert tokens[1] == "drive"
    assert tokens[2] == "python3.12"


def test_split_compounds():
    assert Tokenizer(split_compounds=True)("Edit /etc/fstab, run apt-get") == ["edit", "etc", "fstab", "run", "apt", "get"]


NOTICE = "> **Possible Duplicate:**   >  How to recover a file just deleted   >  Undelete files on ext4 I ran `rm -rf` by mistake."
KNOWN = {normalize_title("How to recover a file just deleted"), normalize_title("Undelete files on ext4")}


def test_notice_stripped_with_all_quoted_titles():
    assert strip_duplicate_notice(NOTICE, KNOWN) == "I ran `rm -rf` by mistake."


def test_notice_with_unknown_title_is_undelimitable():
    assert strip_duplicate_notice(NOTICE, {normalize_title("Undelete files on ext4")}) is None


def test_search_text_statuses():
    doc = {"title": "Lost files", "text": NOTICE}
    assert search_text(doc, KNOWN) == ("Lost files\nI ran `rm -rf` by mistake.", STRIPPED)
    assert search_text(doc) == ("Lost files", TITLE_ONLY)  # conservative pilot behaviour
    assert search_text({"title": "t", "text": "plain body"}, KNOWN) == ("t\nplain body", CLEAN)


def test_question_url_removed():
    doc = {"title": "t", "text": "see https://unix.stackexchange.com/questions/1/foo for details"}
    text, status = search_text(doc, KNOWN)
    assert status == STRIPPED and "stackexchange" not in text and text.endswith("for details")


def test_html_removed_from_search_text(corpus):
    text, status = search_text(corpus[0])
    assert status == CLEAN and "<p>" not in text and text.startswith("How to mount")


def test_strip_html_unescapes():
    assert strip_html("<b>a &amp; b</b>").strip() == "a & b"


def test_snippet_truncates_on_word_boundary():
    s = snippet("word " * 200, limit=20)
    assert s.endswith(" …") and len(s) <= 22


def test_display_body_strips_notice():
    assert display_body(NOTICE, KNOWN) == "I ran `rm -rf` by mistake."
    assert display_body("plain body", KNOWN) == "plain body"


def test_display_body_unknown_title_keeps_post_text():
    shown = display_body(NOTICE, set())
    assert "Possible Duplicate" not in shown and not shown.startswith(">")
    assert shown.endswith("I ran `rm -rf` by mistake.")

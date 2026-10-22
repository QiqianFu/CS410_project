from linuxlens.preprocess import Tokenizer, search_text, snippet, strip_html


def test_tokenizer_keeps_paths_and_commands():
    assert Tokenizer()("Edit /etc/fstab with vim; run apt-get") == ["edit", "etc/fstab", "with", "vim", "run", "apt-get"]


def test_stopwords_removed():
    assert Tokenizer(stopwords=True)("how do I mount the drive") == ["mount", "drive"]


def test_stemming_skips_non_alpha_tokens():
    tokens = Tokenizer(stem=True)("mounting drives python3.12")
    assert tokens[0] == "mount"
    assert tokens[1] == "drive"
    assert tokens[2] == "python3.12"


def test_duplicate_notice_is_title_only(corpus):
    text, flagged = search_text(corpus[3])
    assert flagged and text == "Old question"


def test_html_removed_from_search_text(corpus):
    text, flagged = search_text(corpus[0])
    assert not flagged and "<p>" not in text and text.startswith("How to mount")


def test_strip_html_unescapes():
    assert strip_html("<b>a &amp; b</b>").strip() == "a & b"


def test_snippet_truncates_on_word_boundary():
    s = snippet("word " * 200, limit=20)
    assert s.endswith(" …") and len(s) <= 22

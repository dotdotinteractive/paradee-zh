from paradee_zh.zh_sentence_split import sentence_parts


def test_sentence_parts_keeps_closing_quote_with_sentence():
    assert sentence_parts('他说：“你好。” 今天天气很好。') == [
        '他说：“你好。”',
        '今天天气很好。',
    ]


def test_sentence_parts_keeps_repeated_punctuation_and_brackets_together():
    assert sentence_parts('什么？！真的吗？》') == ['什么？！', '真的吗？》']


def test_sentence_parts_returns_tail_without_terminal_punctuation():
    assert sentence_parts('第一句。第二句') == ['第一句。', '第二句']


def test_sentence_parts_empty_input():
    assert sentence_parts('  \n ') == []

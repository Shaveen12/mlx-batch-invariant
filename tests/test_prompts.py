from mbi.prompts import QUESTIONS, make_prompts


class Words:  # stand-in tokenizer: one token per word
    def encode(self, text):
        return text.split()


def test_prompts_are_distinct_and_varied_in_length():
    prompts = make_prompts(Words())
    assert len(prompts) == len(QUESTIONS) == 16
    assert len({tuple(p) for p in prompts}) == 16
    assert max(map(len, prompts)) > 10 * min(map(len, prompts))


def test_any_prefix_mixes_short_and_long_prompts():
    lengths = [len(p) for p in make_prompts(Words())]
    for n in (4, 8, 16):
        assert max(lengths[:n]) > 5 * min(lengths[:n])

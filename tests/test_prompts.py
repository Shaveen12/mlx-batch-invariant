from mbi.prompts import EDGE_PROMPTS, QUESTIONS, make_prompts


class Words:  # stand-in tokenizer: one token per word
    def encode(self, text):
        return text.split()


def test_prompts_are_distinct_and_varied_in_length():
    prompts = make_prompts(Words())
    assert len(prompts) == len(QUESTIONS) + len(EDGE_PROMPTS) == 18
    assert len({tuple(p) for p in prompts}) == 18
    assert max(map(len, prompts)) > 10 * min(map(len, prompts))


def test_edge_prompts_are_one_and_two_tokens_long_and_early():
    lengths = [len(p) for p in make_prompts(Words())]
    assert lengths[2] == 1 and lengths[5] == 2


def test_any_prefix_mixes_short_and_long_prompts():
    lengths = [len(p) for p in make_prompts(Words())]
    for n in (6, 8, 18):
        assert max(lengths[:n]) > 5 * min(lengths[:n])

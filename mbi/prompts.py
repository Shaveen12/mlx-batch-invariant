"""The one prompt set used by every test and script.

18 prompts of natural, varied text with very different lengths, so batches always contain padding
and several cache lengths. Each of the first 16 is 0-3 background paragraphs followed by a question.
Two edge cases are slotted in early, so even `--prompts 4` includes one: a 1-token prompt (nothing to
prefill: mlx-lm sends its only token straight to decode) and a 2-token prompt (prefills one token).
Any prefix of the list mixes short and long prompts.
"""

PARAGRAPHS = [
    "Floating point numbers store a sign, an exponent and a mantissa. Because the mantissa has a fixed "
    "number of bits, most real numbers can only be approximated, and every arithmetic operation rounds "
    "its result. Rounding makes addition non-associative: adding a long list of numbers in a different "
    "order can give a slightly different total. Hardware that splits a sum across many threads therefore "
    "returns results that depend on how the work was divided.",
    "The Roman Republic was governed by elected magistrates and a senate drawn from aristocratic "
    "families. Over several centuries it expanded from a city on the Tiber to a power that dominated "
    "the Mediterranean. Prolonged wars, land disputes and the ambitions of generals eventually "
    "undermined its institutions, and the republic gave way to rule by emperors in the first century "
    "before the common era.",
    "Photosynthesis lets plants, algae and some bacteria turn light into chemical energy. Inside the "
    "chloroplast, pigments absorb sunlight and use its energy to split water, releasing oxygen. The "
    "energy is stored in molecules that power the Calvin cycle, which assembles carbon dioxide from the "
    "air into sugars. Those sugars feed the plant and, through food chains, most other living things.",
    "A compiler translates a program written in a high-level language into instructions a processor "
    "can run. It first parses the source into a tree, then checks types and names, then rewrites the "
    "program into an intermediate form where optimizations such as inlining and dead code removal are "
    "easier to apply. Finally a backend chooses machine instructions and assigns values to registers.",
    "Plate tectonics describes the slow motion of the rigid pieces that make up the Earth's outer "
    "shell. Where plates collide, one may slide beneath the other, building mountain ranges and "
    "feeding volcanoes. Where they pull apart, new crust forms along ridges on the ocean floor. "
    "Earthquakes cluster along these boundaries because stress builds up until the rock suddenly slips.",
]

QUESTIONS = [
    "What is a good name for a pet goldfish?",
    "Summarize the passage above in one sentence.",
    "Why do two correct programs sometimes print different decimal results for the same sum?",
    "List three questions a curious student might ask after reading this.",
    "Explain the main idea to a ten year old.",
    "Write a short poem about the sea at night.",
    "What are the strengths and weaknesses of the argument made above?",
    "Give two concrete examples that illustrate the topic of the passage.",
    "Translate the first sentence of the passage into French.",
    "Describe how you would teach this subject in a single afternoon.",
    "What would change if the opposite were true?",
    "Suggest a title for this text and explain your choice.",
    "How could the ideas above be tested with a simple experiment?",
    "Who might disagree with the passage, and why?",
    "Write a haiku about coffee.",
    "What follows from all of this, and what remains uncertain?",
]

EDGE_PROMPTS = {2: "Hello", 5: "Hello world"}  # position in the final list -> text

CONTEXT_PARAGRAPHS = [0, 3, 1, 2]  # paragraphs before the question, cycled: short, long, medium, mid-long


def make_prompts(tok):
    """Token ids of the 18 prompts, in a fixed order."""
    prompts = []
    for i, question in enumerate(QUESTIONS):
        k = CONTEXT_PARAGRAPHS[i % len(CONTEXT_PARAGRAPHS)]
        context = [PARAGRAPHS[(i + j) % len(PARAGRAPHS)] for j in range(k)]
        prompts.append(tok.encode("\n\n".join(context + [question])))
    for position, text in sorted(EDGE_PROMPTS.items()):
        prompts.insert(position, tok.encode(text))
    return prompts


LONG_LENGTHS = [30, 700, 1300, 2100, 2700, 400, 3300, 1000]  # tokens; 2100+ needs several 2048-token prefill chunks


def make_long_prompts(tok):
    """8 prompts of the lengths above, cut from the same paragraphs repeated: contexts spanning many
    key chunks and several prefill chunks, mixed with short ones so batches carry heavy padding."""
    text = "\n\n".join(PARAGRAPHS + QUESTIONS)
    prompts = []
    for i, n in enumerate(LONG_LENGTHS):
        ids = tok.encode(text[i * 211 :] + "\n\n" + text)  # a different starting point for each prompt
        while len(ids) < n:
            ids = ids + ids
        prompts.append(ids[:n])
    return prompts

from collections import defaultdict


class TestLLM:
    def __init__(self):
        self.ngram_counts: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.train_data: list[str] = []

    def train(self, data: list[str]) -> None:
        self.train_data = data.copy()
        self.ngram_counts.clear()

        for sentence in self.train_data:
            words = sentence.split()
            for current_word, next_word in zip(words, words[1:]):
                self.ngram_counts[current_word][next_word] += 1

    def predict_next_word(self, start_word: str) -> str:
        if start_word not in self.ngram_counts:
            return "Слово не найдено в обучающей выборке."

        next_words: defaultdict[str, int] = self.ngram_counts[start_word]
        if not next_words:
            return "Нет данных для предсказания."

        most_frequent: str = max(next_words, key=next_words.get)
        return most_frequent

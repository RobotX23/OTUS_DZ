from model import TestLLM


def main() -> None:
    data: list[str] = [
        "кот спит на диване",
        "кот ест рыбу",
        "кот играет с мячом",
        "кот спит на окне",
        "кот гуляет по улице",
        "кот ест молоко",
        "кот играет с мышкой",
        "кот спит в коробке",
        "кот смотрит в окно",
        "кот гуляет в парке",
    ]

    test_llm_model = TestLLM()
    test_llm_model.train(data)

    test_word = "кот"
    prediction_word = test_llm_model.predict_next_word(test_word)

    print(f"Входное слово: '{test_word}'")
    print(f"Предсказанное следующее слово: '{prediction_word}'")


if __name__ == "__main__":
    main()

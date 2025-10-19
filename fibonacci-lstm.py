import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import random

# Примерни реализации на Fibonacci редицата
code_samples = [
    "def fibonacci(n):\n    if n <= 0:\n        return []\n    elif n == 1:\n        return [0]\n    elif n == 2:\n        return [0, 1]\n    else:\n        fib_sequence = [0, 1]\n        for i in range(2, n):\n            fib_sequence.append(fib_sequence[-1] + fib_sequence[-2])\n        return fib_sequence",
    "def fibonacci(n):\n    a, b = 0, 1\n    result = []\n    for _ in range(n):\n        result.append(a)\n        a, b = b, a + b\n    return result",
    "def fibonacci(n):\n    fib = [0, 1]\n    for i in range(2, n):\n        fib.append(fib[i-1] + fib[i-2])\n    return fib[:n]"
]

# Токенизиране на кода
tokenizer = Tokenizer(char_level=False, filters='')
tokenizer.fit_on_texts(code_samples)
total_words = len(tokenizer.word_index) + 1

# Преобразуване на кода в числови последователности
input_sequences = []
for line in code_samples:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

# Допълване на последователностите
max_sequence_length = max(len(seq) for seq in input_sequences)
input_sequences = pad_sequences(input_sequences, maxlen=max_sequence_length, padding='pre')

# Разделяне на входни и изходни данни
X, y = input_sequences[:, :-1], input_sequences[:, -1]
y = tf.keras.utils.to_categorical(y, num_classes=total_words)

# Създаване на модел
model = Sequential([
    Embedding(total_words, 100),  # Embedding слой
    LSTM(150, return_sequences=True),  # Първи LSTM слой
    LSTM(100),  # Втори LSTM слой
    Dense(100, activation='relu'),  # Плътен слой
    Dense(total_words, activation='softmax')  # Изходен слой
])

# Компилиране на модела
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Обучение на модела
model.fit(X, y, epochs=200, verbose=1)

# Функция за избор на дума от предсказаните вероятности
def sample(predicts, diversity=0.75):
    predicts = np.asarray(predicts).astype("float64")
    predicts = np.log(predicts) / diversity
    exp_preds = np.exp(predicts)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

# Функция за генериране на код
def generate_code(seed_text, next_words=50, temperature=0.7):
    generated_code = seed_text
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([generated_code])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_length-1, padding='pre')
        predicted_probs = model.predict(token_list, verbose=0)[0]
        predicted = sample(predicted_probs, diversity=temperature)
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break
        generated_code += " " + output_word
    return generated_code

# Генериране на код за Fibonacci
print("Generated Fibonacci Code:")
print(generate_code("def", next_words=30, temperature=0.7))

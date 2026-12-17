import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Небольшой стартовый учебный датасет (НЕ пересекается с eval/eval_cases.jsonl)
TRAIN_DATA = [
    # billing
    ("С меня сняли лишнюю сумму за подписку", "billing"),
    ("Нужен возврат средств за отмененный заказ", "billing"),
    ("Не могу оплатить заказ банковской картой", "billing"),
    ("Пришлите электронный чек на почту", "billing"),
    ("Когда придут деньги обратно на карту?", "billing"),
    ("Ошибка платежа при оформлении покупки", "billing"),
    # delivery
    ("Где сейчас находится моя посылка?", "delivery"),
    ("Заказ задерживается, новый срок доставки", "delivery"),
    ("Хочу изменить адрес или время курьера", "delivery"),
    ("Посылка приехала в поврежденной упаковке", "delivery"),
    ("Можно ли перенаправить заказ в другой пункт?", "delivery"),
    ("Курьер не позвонил перед приездом", "delivery"),
    # account
    ("Забыл пароль и не могу войти в аккаунт", "account"),
    ("Как изменить номер телефона в профиле?", "account"),
    ("Не приходит SMS для подтверждения входа", "account"),
    ("Учетную запись заблокировали по ошибке", "account"),
    ("Хочу удалить свой личный кабинет", "account"),
    ("Не получается обновить email в настройках", "account"),
]


def is_invalid_text(text: str) -> bool:
    """Простая проверка мусорного/пустого ввода до вызова модели."""
    if not text or not text.strip():
        return True
    cleaned = text.strip()
    # Если меньше 3 символов или нет ни одной буквы
    if len(cleaned) < 3 or not re.search(r"[а-яА-ЯёЁa-zA-Z]", cleaned):
        return True
    # Если строка состоит из набора случайных согласных/цифр без пробелов (простейшая эвристика для baseline)
    letters = re.findall(r"[а-яА-ЯёЁa-zA-Z]", cleaned)
    vowels = re.findall(r"[аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouyAEIOUY]", cleaned)
    if len(letters) >= 5 and len(vowels) == 0:
        return True
    return False


class BaselineTicketClassifier:
    def __init__(self, version: str = "baseline-v0.1"):
        self.version = version
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1))),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ])
        self._is_trained = False

    def fit(self) -> None:
        texts = [t for t, _ in TRAIN_DATA]
        labels = [y for _, y in TRAIN_DATA]
        self.pipeline.fit(texts, labels)
        self._is_trained = True

    def predict(self, text: str) -> dict:
        if not self._is_trained:
            self.fit()

        if is_invalid_text(text):
            return {
                "category": "invalid",
                "confidence": 1.0,
                "model_version": self.version,
            }

        probs = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_
        best_idx = int(probs.argmax())
        return {
            "category": str(classes[best_idx]),
            "confidence": round(float(probs[best_idx]), 4),
            "model_version": self.version,
        }

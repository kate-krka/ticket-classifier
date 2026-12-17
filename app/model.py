import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASELINE_TRAIN_DATA = [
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

CANDIDATE_TRAIN_DATA = BASELINE_TRAIN_DATA + [
    # дополнительные примеры для billing (включая возврат/компенсацию и оплату)
    ("Прошу компенсировать стоимость из-за задержки заказа", "billing"),
    ("Верните часть оплаты за товар", "billing"),
    ("Списали средства, но заказ не оформился", "billing"),
    ("Не пришел возврат за отмененную позицию", "billing"),
    # дополнительные примеры для delivery (статус посылки и отслеживание)
    ("Статус посылки не обновляется несколько дней", "delivery"),
    ("Долго висит статус доставки в трекинге", "delivery"),
    ("Посылка застряла на сортировке, что делать?", "delivery"),
    ("Доставка идет дольше обещанного срока", "delivery"),
    # дополнительные примеры для account
    ("Не могу зайти в профиль после смены пароля", "account"),
    ("Код для входа не приходит на телефон", "account"),
]


def is_invalid_text(text: str, strict_gibberish: bool = False) -> bool:
    """Проверка пустого или бессмысленного ввода до вызова модели."""
    if not text or not text.strip():
        return True
    cleaned = text.strip()
    if len(cleaned) < 3 or not re.search(r"[а-яА-ЯёЁa-zA-Z]", cleaned):
        return True

    letters = re.findall(r"[а-яА-ЯёЁa-zA-Z]", cleaned)
    vowels = re.findall(r"[аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouyAEIOUY]", cleaned)
    if len(letters) >= 5 and len(vowels) == 0:
        return True

    if strict_gibberish:
        # Проверяем токены без пробелов на длинные цепочки согласных (характерно для набора «клавиатурного мусора»)
        consonant_cluster = re.compile(r"[бвгджзйклмнпрстфхцчшщbcdfghjklmnpqrstvwxyz]{5,}", re.IGNORECASE)
        for token in cleaned.split():
            if consonant_cluster.search(token):
                return True

    return False


class TicketClassifier:
    def __init__(self, version: str = "baseline-v0.1"):
        self.version = version
        is_candidate = version.startswith("candidate")

        self.ngram_range = (1, 2) if is_candidate else (1, 1)
        self.strict_gibberish = is_candidate
        self.train_data = CANDIDATE_TRAIN_DATA if is_candidate else BASELINE_TRAIN_DATA

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=self.ngram_range)),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ])
        self._is_trained = False

    def fit(self) -> None:
        texts = [t for t, _ in self.train_data]
        labels = [y for _, y in self.train_data]
        self.pipeline.fit(texts, labels)
        self._is_trained = True

    def predict(self, text: str) -> dict:
        if not self._is_trained:
            self.fit()

        if is_invalid_text(text, strict_gibberish=self.strict_gibberish):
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


# Алиас для обратной совместимости
BaselineTicketClassifier = TicketClassifier

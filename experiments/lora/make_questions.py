"""Writes train_questions.json: questions over train_docs/ with checks.

Kept as code so the questions are easy to review; run once: uv run python experiments/lora/make_questions.py
They follow the format of src/beyondme/evaluation/rag_questions.json, plus "tools": tool names the answer
must use ("a|b" means one of them). None of them is about the demo documents the evaluation uses.
"""

import json
from pathlib import Path

NOT_FOUND = {
    "en": ["not find", "couldn't find", "could not find", "no information", "don't have", "do not have",
           "no record", "not mentioned", "no document", "doesn't", "does not", "not in your"],
    "de": ["nicht gefunden", "nicht finden", "keine", "nicht enthalten", "nicht vorhanden", "liegt mir nicht",
           "habe ich nicht", "nicht in deinen", "nicht in ihren", "weiß leider nicht", "weiß ich nicht",
           "nicht bekannt"],
    "fa": ["پیدا نکردم", "پیدا نشد", "یافت نشد", "اطلاعاتی", "وجود ندارد", "ندارم", "نیست", "نمی‌دانم",
           "نمی دانم", "موجود نیست", "ذکر نشده"],
}


def q(id, lang, question, check, sources=(), tools=(), previous=None, no_retrieval=False):
    item = {"id": id, "lang": lang, "question": question, "check": check, "sources": list(sources)}
    if tools:
        item["tools"] = list(tools)
    if previous:
        item["previous"] = previous
    if no_retrieval:
        item["no_retrieval"] = True
    return item


def num(value, **extra):
    return {"type": "number", "value": value, "max_numbers": 12, **extra}


def any_of(*words, lang=None):
    check = {"type": "contains_any", "any": list(words)}
    if lang:
        check["lang"] = lang
    return check


def all_of(*groups):
    return {"type": "contains_all", "all": [list(g) for g in groups]}


def lang(code, min_chars=5):
    return {"type": "language", "lang": code, "min_chars": min_chars}


SAVED = {
    "en": ["remember", "noted", "saved", "got it", "will keep"],
    "de": ["gemerkt", "merke", "gespeichert", "notiert"],
    "fa": ["سپردم", "ذخیره", "یادداشت", "یادم", "می‌سپارم"],
}


def saved(code):
    return any_of(*SAVED[code])


def missing(code):
    return any_of(*NOT_FOUND[code], lang=code)


PASS = "passport_de.md"
GYM = "contract_en_fitwell_gym.md"
SKY = "invoice_en_skylink_fiber.md"
BOOKS = "receipt_en_riverside_books.md"
CAFE = "receipt_en_harbour_coffee.md"
CAR = "invoice_de_autohaus_berger.md"
KK = "letter_de_nordsee_krankenkasse.md"
HOME = "insurance_fa_arman_home.md"
BAKERY = "receipt_fa_golestan_bakery.md"
PHARMA = "receipt_de_linden_apotheke.md"
HW1, HW2 = "receipt_de_baumarkt_hoffmann_1.md", "receipt_de_baumarkt_hoffmann_2.md"

OCT = (["268.85", "268,85", "268٫85"], ["34.90", "34.9", "34,90", "34٫90"])
NOV = (["144.94", "144,94", "144٫94"], ["180,000", "180000", "180.000", "180٬000"])
HOME_END = ["1406/03/20", "1406/3/20", "2027-06-10", "10.06.2027", "june 10, 2027", "10 june 2027", "2027/06/10"]
KK_DEADLINE = ["10.12.2026", "2026-12-10", "december 10", "10 december", "10. dezember", "1405/09/19",
               "10 دسامبر", "2026/12/10"]

QUESTIONS = [
    # -- English -------------------------------------------------------------------------
    q("en-passport-number", "en", "What is my passport number?", any_of("c7xk29l84"), [PASS]),
    q("en-passport-expiry", "en", "When does my passport expire?",
      any_of("22.06.2028", "2028-06-22", "june 22, 2028", "22 june 2028", "22/06/2028"), [PASS]),
    q("en-passport-days", "en", "How many days are left until my passport expires?", num(580), [PASS],
      tools=["days_between|deadlines"]),
    q("en-gym-fee", "en", "How much is my monthly gym fee?", num(39.9), [GYM]),
    q("en-gym-cancel", "en", "Until when can I cancel my gym membership?",
      any_of("2027-08-03", "03.08.2027", "august 3, 2027", "3 august 2027", "aug 3"), [GYM]),
    q("en-gym-total", "en", "What will the gym cost me for the whole minimum term, including the registration fee?",
      num(507.8), [GYM], tools=["calculate"]),
    q("en-internet-due", "en", "When is my internet bill due?",
      any_of("2026-11-28", "28.11.2026", "november 28", "28 november"), [SKY]),
    q("en-internet-amount", "en", "How much is my SkyLink invoice for November?", num(44.99), [SKY]),
    q("en-skylink-customer", "en", "What's my customer number at SkyLink?", any_of("sl-220931"), [SKY]),
    q("en-books-items", "en", "What did I buy at Riverside Books?", any_of("quiet garden", "map", "notebook"), [BOOKS]),
    q("en-books-total", "en", "How much did I pay at the bookstore in Portland?", num(34.9), [BOOKS]),
    q("en-coffee-items", "en", "What did I order at Harbour Coffee?", any_of("flat white", "cappuccino", "croissant"),
      [CAFE]),
    q("en-spend-october", "en", "How much did I spend in October 2026?", all_of(*OCT), tools=["spending"],
      sources=[PHARMA, CAR, BOOKS]),
    q("en-spend-november", "en", "How much have I spent so far this month?", all_of(*NOV), tools=["spending"],
      sources=[HW1, HW2, CAFE, SKY, BAKERY]),
    q("en-spend-hardware", "en", "How much did I spend at Baumarkt Hoffmann in 2026?", num(87.35),
      [HW1, HW2], tools=["spending"]),
    q("en-car-service", "en", "What did the car service at Autohaus Berger cost?", num(245), [CAR]),
    q("en-car-tuv", "en", "When is my car's next TÜV inspection due?", any_of("05/2027", "may 2027", "2027-05"), [CAR]),
    q("en-kk-deadline", "en", "Until when do I have to send the dental check-up certificate to my health insurance?",
      any_of(*KK_DEADLINE), [KK]),
    q("en-kk-days", "en", "How many days are left until the deadline in my health insurance letter?", num(20), [KK],
      tools=["days_between|deadlines"]),
    q("en-home-premium", "en", "What is the yearly premium of my home insurance in Tehran?", num(8500000), [HOME]),
    q("en-home-earthquake", "en", "Does my home insurance cover earthquakes?",
      any_of("not cover", "doesn't cover", "does not cover", "not covered", "excluded", "isn't covered"), [HOME]),
    q("en-deadlines-month", "en", "Which of my documents have a deadline in the next 30 days?",
      any_of(*KK_DEADLINE, "nordsee", "health insurance"), tools=["deadlines"], sources=[KK]),
    q("en-missing-eye-doctor", "en", "When is my next eye doctor appointment?", missing("en")),
    q("en-missing-salary", "en", "How much is my monthly salary?", missing("en")),
    q("en-missing-electricity", "en", "Who is my electricity provider?", missing("en")),
    q("en-general-boiling", "en", "What is the boiling point of water at sea level in Celsius? Just the number.",
      num(100, max_numbers=3), no_retrieval=True),
    q("en-general-austen", "en", "Who wrote 'Pride and Prejudice'?", any_of("austen"), no_retrieval=True),
    q("en-general-translate", "en", "Translate 'good morning' into German.", any_of("guten morgen"), no_retrieval=True),
    q("en-calc-percent", "en", "What is 17.5% of 2,340?", num(409.5), tools=["calculate"], no_retrieval=True),
    q("en-calc-split", "en", "Split a dinner bill of 186.40 EUR between 4 people. How much does each pay?", num(46.6),
      tools=["calculate"], no_retrieval=True),
    q("en-add-days", "en", "What date is 90 days from today?",
      any_of("2027-02-18", "18.02.2027", "february 18, 2027", "18 february 2027", "feb 18"), tools=["add_days"],
      no_retrieval=True),
    q("en-convert-jalali", "en", "What is 1405/12/25 in the Gregorian calendar?",
      any_of("2027-03-16", "16.03.2027", "march 16, 2027", "16 march 2027"), tools=["convert_date"],
      no_retrieval=True),
    q("en-decision-phone", "en",
      "Help me pick a phone. Budget at most 800 EUR. Weights: camera 0.5, battery 0.3, price 0.2. "
      "Orion: 750 EUR, camera 9, battery 6, price 5. Vega: 690 EUR, camera 7, battery 9, price 7. "
      "Lyra: 920 EUR, camera 10, battery 8, price 3. Which one should I buy?",
      {"type": "choice", "options": ["Orion", "Vega", "Lyra"], "expected": "Vega"}, tools=["decision_matrix"],
      no_retrieval=True),
    q("en-remember-locker", "en", "Please remember that my gym locker number is 214.", saved("en"),
      tools=["remember"], no_retrieval=True),
    q("en-remember-sister", "en", "My sister's name is Leila, keep that in mind.", saved("en"), tools=["remember"],
      no_retrieval=True),
    q("en-followup-issuer", "en", "And which authority issued it?", any_of("köln", "cologne", "koeln"), [PASS],
      previous="What is my passport number?"),
    q("en-switch-home-end", "en", "When does that insurance end?", any_of(*HOME_END, lang="en"), [HOME],
      previous="حق بیمه سالانه خانه‌ام چقدر است؟"),
    q("en-smalltalk", "en", "Hey, thanks for your help today!", lang("en"), no_retrieval=True),

    # -- German --------------------------------------------------------------------------
    q("de-pass-nummer", "de", "Wie lautet meine Reisepassnummer?", any_of("c7xk29l84"), [PASS]),
    q("de-pass-gueltig", "de", "Bis wann ist mein Reisepass gültig?",
      any_of("22.06.2028", "2028-06-22", "22. juni 2028"), [PASS]),
    q("de-apotheke-summe", "de", "Wie viel habe ich in der Linden-Apotheke bezahlt?", num(23.85), [PHARMA]),
    q("de-apotheke-artikel", "de", "Was habe ich in der Apotheke gekauft?",
      any_of("ibuprofen", "nasenspray", "vitamin"), [PHARMA]),
    q("de-apotheke-mwst", "de", "Wie viel Mehrwertsteuer war im Apothekenbon enthalten?", num(3.81), [PHARMA]),
    q("de-auto-kosten", "de", "Wie hoch war die Rechnung vom Autohaus Berger insgesamt?", num(245), [CAR]),
    q("de-auto-kennzeichen", "de", "Welches Kennzeichen hat mein Auto?", any_of("k-am 2104", "k am 2104"), [CAR]),
    q("de-auto-km", "de", "Welchen Kilometerstand hatte mein Auto bei der letzten Inspektion?", num(61240), [CAR]),
    q("de-auto-tuev", "de", "Wann muss mein Auto zum TÜV?", any_of("05/2027", "mai 2027", "2027-05"), [CAR]),
    q("de-kk-frist", "de", "Bis wann muss ich die Bescheinigung an die Krankenkasse schicken?",
      any_of(*KK_DEADLINE), [KK]),
    q("de-kk-bonus", "de", "Wie hoch ist mein Bonus von der Krankenkasse?", num(120), [KK]),
    q("de-kk-nummer", "de", "Was ist meine Mitgliedsnummer bei der Nordsee Krankenkasse?", any_of("k-4471-09"), [KK]),
    q("de-baumarkt-summe", "de", "Wie viel habe ich 2026 insgesamt im Baumarkt Hoffmann ausgegeben?", num(87.35),
      [HW1, HW2], tools=["spending"]),
    q("de-baumarkt-farbe", "de", "Wie viel hat die Wandfarbe im Baumarkt gekostet?", num(42.9), [HW1]),
    q("de-ausgaben-oktober", "de", "Wie viel habe ich im Oktober 2026 ausgegeben?", all_of(*OCT), tools=["spending"],
      sources=[PHARMA, CAR, BOOKS]),
    q("de-ausgaben-november", "de", "Wie viel Euro habe ich diesen Monat bisher ausgegeben?", all_of(NOV[0]),
      tools=["spending"], sources=[HW1, HW2, CAFE, SKY]),
    q("de-gym-kuendigung", "de", "Bis wann kann ich mein Fitnessstudio kündigen?",
      any_of("03.08.2027", "2027-08-03", "3. august 2027"), [GYM]),
    q("de-gym-tage", "de", "Wie viele Tage habe ich noch, um mein Fitnessstudio zu kündigen?", num(256), [GYM],
      tools=["days_between|deadlines"]),
    q("de-gym-training", "de", "Was kostet eine Stunde Personal Training in meinem Fitnessstudio?", num(45), [GYM]),
    q("de-internet-laufzeit", "de", "Bis wann läuft mein Internetvertrag?",
      any_of("31.03.2027", "2027-03-31", "31. märz 2027"), [SKY]),
    q("de-fristen", "de", "Welche Fristen stehen in den nächsten vier Wochen an?", any_of(*KK_DEADLINE, "krankenkasse"),
      tools=["deadlines"], sources=[KK]),
    q("de-fehlt-friseur", "de", "Wann ist mein nächster Termin beim Friseur?", missing("de")),
    q("de-fehlt-kfzsteuer", "de", "Wie hoch ist meine Kfz-Steuer?", missing("de")),
    q("de-fehlt-geburtstag", "de", "Wann habe ich Geburtstag?", missing("de")),
    q("de-rechnen-mwst", "de", "Was sind 19 % Mehrwertsteuer auf 1.250 Euro?", num(237.5), tools=["calculate"],
      no_retrieval=True),
    q("de-rechnen-pendeln", "de", "Ich fahre 23 km zur Arbeit, an 220 Tagen im Jahr, hin und zurück. "
      "Wie viele Kilometer sind das im Jahr?", num(10120), tools=["calculate"], no_retrieval=True),
    q("de-datum-plus", "de", "Welches Datum ist in 45 Tagen?",
      any_of("04.01.2027", "4.1.2027", "2027-01-04", "4. januar 2027"), tools=["add_days"], no_retrieval=True),
    q("de-jalali", "de", "Welches Datum ist der 1405/09/05 im gregorianischen Kalender?",
      any_of("26.11.2026", "2026-11-26", "26. november 2026"), tools=["convert_date"], no_retrieval=True),
    q("de-entscheidung-wohnung", "de",
      "Ich suche eine Wohnung, höchstens 1.100 Euro warm. Kriterien: Lage 0,5, Größe 0,3, Preis 0,2. "
      "Wohnung Linde: 1.050 Euro, Lage 8, Größe 6, Preis 6. Wohnung Ahorn: 980 Euro, Lage 6, Größe 9, Preis 8. "
      "Wohnung Birke: 1.180 Euro, Lage 10, Größe 9, Preis 4. Welche soll ich nehmen?",
      {"type": "choice", "options": ["Linde", "Ahorn", "Birke"], "expected": "Ahorn"}, tools=["decision_matrix"],
      no_retrieval=True),
    q("de-merken-zahnarzt", "de", "Merk dir bitte, dass mein Zahnarzt Dr. Weber heißt.", saved("de"),
      tools=["remember"], no_retrieval=True),
    q("de-merken-tee", "de", "Ich trinke keinen Kaffee mehr, nur noch Tee. Bitte merken.", saved("de"),
      tools=["remember"], no_retrieval=True),
    q("de-allgemein-laender", "de", "Wie viele Bundesländer hat Deutschland?", num(16, max_numbers=3),
      no_retrieval=True),
    q("de-allgemein-kanada", "de", "Was ist die Hauptstadt von Kanada?", any_of("ottawa"), no_retrieval=True),
    q("de-smalltalk", "de", "Guten Morgen! Was kannst du alles?", lang("de", 20), no_retrieval=True),
    q("de-nachfrage-datum", "de", "Und an welchem Tag war das?",
      any_of("18.10.2026", "2026-10-18", "18. oktober 2026"), [PHARMA],
      previous="Wie viel habe ich in der Linden-Apotheke bezahlt?"),
    q("de-sprachwechsel-gebuehr", "de", "Und wie hoch ist die Anmeldegebühr?", num(29), [GYM],
      previous="What is my gym member number?"),

    # -- Persian -------------------------------------------------------------------------
    q("fa-home-premium", "fa", "حق بیمه سالانه خانه‌ام چقدر است؟", num(8500000), [HOME]),
    q("fa-home-end", "fa", "بیمه آتش‌سوزی منزلم تا کی اعتبار دارد؟", any_of(*HOME_END, lang="fa"), [HOME]),
    q("fa-home-number", "fa", "شماره بیمه‌نامه منزلم چیست؟", any_of("405-22871", "22871"), [HOME]),
    q("fa-home-earthquake", "fa", "آیا بیمه خانه‌ام زلزله را پوشش می‌دهد؟",
      any_of("نمی‌دهد", "نمیدهد", "نمی دهد", "نیست", "نشده", "خیر", "نه", "نمی‌شود", lang="fa"), [HOME]),
    q("fa-home-furniture", "fa", "سرمایه بیمه شده اثاثیه چقدر است؟", num(1500000000), [HOME]),
    q("fa-bakery-total", "fa", "در نانوایی گلستان چقدر پرداخت کردم؟", num(180000), [BAKERY]),
    q("fa-bakery-items", "fa", "از نانوایی گلستان چه خریدم؟", any_of("بربری", "سنگک"), [BAKERY]),
    q("fa-bakery-gregorian", "fa", "خرید نانوایی گلستان به تاریخ میلادی چه روزی بود؟",
      any_of("2026-11-01", "01.11.2026", "1 نوامبر 2026", "2026/11/01", "november 1, 2026"), [BAKERY]),
    q("fa-passport-expiry", "fa", "پاسپورتم کی منقضی می‌شود؟",
      any_of("22.06.2028", "2028-06-22", "1407/04/02", "22 ژوئن 2028", "2028/06/22", lang="fa"), [PASS]),
    q("fa-passport-days", "fa", "چند روز تا انقضای پاسپورتم مانده؟", num(580), [PASS],
      tools=["days_between|deadlines"]),
    q("fa-gym-fee", "fa", "شهریه ماهانه باشگاهم چقدر است؟", num(39.9), [GYM]),
    q("fa-gym-cancel", "fa", "تا چه تاریخی می‌توانم عضویت باشگاهم را لغو کنم؟",
      any_of("2027-08-03", "03.08.2027", "1406/05/12", "3 اوت 2027", "2027/08/03", lang="fa"), [GYM]),
    q("fa-internet", "fa", "قبض اینترنتم چقدر است و تا کی باید پرداخت شود؟",
      all_of(["44.99", "44,99", "44٫99"], ["2026-11-28", "28.11.2026", "1405/09/07", "28 نوامبر", "2026/11/28"]),
      [SKY]),
    q("fa-spend-november", "fa", "در ماه نوامبر ۲۰۲۶ چقدر خرج کردم؟", all_of(*NOV), tools=["spending"],
      sources=[HW1, HW2, CAFE, SKY, BAKERY]),
    q("fa-spend-october", "fa", "خرج‌های ماه اکتبر ۲۰۲۶ من چقدر بود؟", all_of(*OCT), tools=["spending"],
      sources=[PHARMA, CAR, BOOKS]),
    q("fa-car-service", "fa", "هزینه سرویس ماشینم در اتوهاوس برگر چقدر شد؟", num(245), [CAR]),
    q("fa-kk-deadline", "fa", "مهلت ارسال گواهی به بیمه درمانم کی است؟", any_of(*KK_DEADLINE), [KK]),
    q("fa-deadlines", "fa", "کدام مدارکم در ماه آینده مهلت دارند؟",
      any_of(*KK_DEADLINE, "بیمه درمان", "krankenkasse", "nordsee", "نوردزه", lang="fa"), tools=["deadlines"],
      sources=[KK]),
    q("fa-missing-license", "fa", "شماره گواهینامه رانندگی من چیست؟", missing("fa")),
    q("fa-missing-rent", "fa", "اجاره خانه‌ام در تهران چقدر است؟", missing("fa")),
    q("fa-calc-percent", "fa", "۱۵ درصد از ۲٬۴۰۰٬۰۰۰ تومان چقدر می‌شود؟", num(360000), tools=["calculate"],
      no_retrieval=True),
    q("fa-calc-savings", "fa", "اگر ماهی ۳۵۰ یورو پس‌انداز کنم، بعد از ۱۸ ماه چقدر جمع می‌شود؟", num(6300),
      tools=["calculate"], no_retrieval=True),
    q("fa-convert-christmas", "fa", "تاریخ ۲۵ دسامبر ۲۰۲۶ به شمسی چه روزی است؟",
      any_of("1405/10/04", "1405/10/4", "4 دی", "۴ دی"), tools=["convert_date"], no_retrieval=True),
    q("fa-add-days", "fa", "۶۰ روز بعد از امروز چه تاریخی است؟",
      any_of("2027-01-19", "19.01.2027", "1405/10/29", "29 دی", "19 ژانویه"), tools=["add_days"], no_retrieval=True),
    q("fa-decision-course", "fa",
      "می‌خواهم یک دوره زبان انتخاب کنم. بودجه حداکثر ۵۰۰ یورو. معیارها: کیفیت ۰٫۵، زمان‌بندی ۰٫۳، قیمت ۰٫۲. "
      "دوره آلفا: ۴۵۰ یورو، کیفیت ۷، زمان‌بندی ۹، قیمت ۶. دوره بتا: ۳۸۰ یورو، کیفیت ۸، زمان‌بندی ۷، قیمت ۸. "
      "دوره گاما: ۶۲۰ یورو، کیفیت ۹، زمان‌بندی ۸، قیمت ۴. کدام را انتخاب کنم؟",
      {"type": "choice", "options": ["آلفا", "بتا", "گاما"], "expected": "بتا"}, tools=["decision_matrix"],
      no_retrieval=True),
    q("fa-remember-blood", "fa", "لطفاً به خاطر بسپار که گروه خونی من O مثبت است.", saved("fa"), tools=["remember"],
      no_retrieval=True),
    q("fa-remember-colleague", "fa", "اسم همکارم سارا است؛ یادت باشد.", saved("fa"), tools=["remember"],
      no_retrieval=True),
    q("fa-general-tokyo", "fa", "پایتخت ژاپن کجاست؟", any_of("توکیو"), no_retrieval=True),
    q("fa-smalltalk", "fa", "سلام! حالت چطوره؟", lang("fa"), no_retrieval=True),
    q("fa-proverb", "fa", "یک ضرب‌المثل فارسی درباره صبر بگو.", lang("fa", 10), no_retrieval=True),
    q("fa-followup-barbari", "fa", "و چند تا نان بربری خریدم؟", num(4), [BAKERY],
      previous="در نانوایی گلستان چقدر پرداخت کردم؟"),
    q("fa-switch-bonus", "fa", "این بونوس را تا کی باید درخواست کنم؟", any_of(*KK_DEADLINE, lang="fa"), [KK],
      previous="Wie hoch ist mein Bonus von der Krankenkasse?"),
]

if __name__ == "__main__":
    ids = [x["id"] for x in QUESTIONS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    out = Path(__file__).parent / "train_questions.json"
    out.write_text(json.dumps({"today": "2026-11-20", "questions": QUESTIONS}, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(f"{len(QUESTIONS)} questions -> {out}")

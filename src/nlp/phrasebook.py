"""
İşaret dizisi (gloss) -> Türkçe cümle kalıpları.

Neden gerekli? "WHERE BATHROOM -> Tuvalet nerede?" gibi hazır bir eğitim
seti yok. Bu yüzden kalıplardan SENTETİK veri üretiyoruz:
    1) Tek anlamlı kalıplar ("niyet"): HEAD HURT -> başım ağrıyor.
    2) İki niyetin birleşimi:  SICK + HEAD HURT -> hastayım. başım ağrıyor.
Seq2Seq modeli bu çiftlerden öğrenir. Testte HİÇ GÖRMEDİĞİ birleşimleri
doğru çevirebiliyor mu, ona bakarız. Asıl ölçüt bu.

Bu dosya ayrıca kural tabanlı bir çevirmen içerir (rule_translate).
Model kötü çıkarsa demoyu bu kurtarır.
"""
import itertools
import random

# İşaret -> Türkçe isim
ITEMS = {"WATER": "su", "MILK": "süt", "FOOD": "yemek", "DRINK": "içecek"}


def _intents():
    """Her niyet: (kategori, [gloss varyantları], hedef cümle).
    Kategori, hangi niyetlerin birleştirilebileceğini belirler."""
    out = []

    def add(cat, variants, target):
        out.append((cat, [tuple(v) for v in variants], target))

    # İstekler (B)
    for g, tr in ITEMS.items():
        add("B", [[g]], f"{tr} istiyorum.")
        add("B", [[g, "PLEASE"], ["PLEASE", g]], f"{tr} alabilir miyim lütfen?")
        add("B", [["HOT", g], [g, "HOT"]], f"sıcak {tr} istiyorum.")
        add("B", [["HOT", g, "PLEASE"], ["PLEASE", "HOT", g]],
            f"sıcak {tr} alabilir miyim lütfen?")
    add("B", [["WHERE", "BATHROOM"], ["BATHROOM", "WHERE"]], "tuvalet nerede?")
    add("B", [["BATHROOM"]], "tuvalete gitmem gerekiyor.")
    add("B", [["BATHROOM", "PLEASE"], ["PLEASE", "BATHROOM"]],
        "tuvalete gidebilir miyim lütfen?")

    # Durumlar (A)
    add("A", [["HUNGRY"]], "açım.")
    add("A", [["THIRSTY"]], "susadım.")
    add("A", [["SICK"]], "hastayım.")
    add("A", [["HURT"]], "bir yerim ağrıyor.")
    # Sadece HEAD HURT: ASL'de önce konu, sonra yorum gelir. "HURT HEAD"
    # eklenirse "HURT HEAD HURT" dizisi iki türlü okunabilir hale gelir.
    add("A", [["HEAD", "HURT"]], "başım ağrıyor.")

    # Sosyal ifadeler (C)
    add("C", [["HELLO"]], "merhaba.")
    add("C", [["GOODBYE"]], "güle güle.")
    add("C", [["YES"]], "evet.")
    add("C", [["NO"]], "hayır.")
    add("C", [["YES", "PLEASE"]], "evet, lütfen.")
    add("C", [["NO", "THANK_YOU"]], "hayır, teşekkür ederim.")
    add("C", [["THANK_YOU"]], "teşekkür ederim.")
    add("C", [["WAIT"], ["WAIT", "PLEASE"], ["PLEASE", "WAIT"]], "lütfen bekleyin.")
    return out


INTENTS = _intents()

# Hangi kategori hangisinden sonra gelebilir? (anlamlı ve belirsizliksiz birleşimler)
ALLOWED = {("A", "B"), ("A", "A"), ("C", "B"), ("B", "C")}


def generate_pairs():
    """Tüm (gloss dizisi, hedef cümle) çiftlerini üretir.
    Dönüş: (tekli_çiftler, ikili_çiftler) — ikililer ayrıca gruplanır ki
    test için bazı BİRLEŞİMLERİ tamamen dışarıda tutabilelim."""
    singles = [(v, t) for _, variants, t in INTENTS for v in variants]
    combos = {}   # (niyet1, niyet2) -> [(gloss, hedef), ...]
    for (c1, v1s, t1), (c2, v2s, t2) in itertools.permutations(INTENTS, 2):
        if (c1, c2) not in ALLOWED:
            continue
        # Belirsizlik kuralı: "YES PLEASE WATER" iki türlü okunabilir
        # ("evet, lütfen. su..." / "evet. lütfen su..."). Kural: PLEASE
        # SOLDAKİ işarete bağlanır, yani ikinci niyet PLEASE ile başlayamaz.
        v2s = [b for b in v2s if b[0] != "PLEASE"]
        key = (t1, t2)
        combos[key] = [(a + b, f"{t1} {t2}") for a in v1s for b in v2s]
    return singles, combos


def train_test_split(test_ratio=0.15, seed=0):
    """Tekli kalıpların hepsi eğitimde. İkili BİRLEŞİMLERİN %15'i sadece testte:
    model bu birleşimleri eğitimde hiç görmez."""
    singles, combos = generate_pairs()
    keys = sorted(combos)
    random.Random(seed).shuffle(keys)
    n_test = int(len(keys) * test_ratio)
    test = [p for k in keys[:n_test] for p in combos[k]]
    train = singles + [p for k in keys[n_test:] for p in combos[k]]
    return train, test


# ---------------------------------------------------------------------------
# Kural tabanlı çevirmen (yedek plan)
# ---------------------------------------------------------------------------
_PATTERNS = sorted(((v, t) for _, vs, t in INTENTS for v in vs),
                   key=lambda p: -len(p[0]))    # önce en uzun kalıp


# Hiçbir kalıba uymayan tek işaretler için kelime karşılıkları
WORD_TR = {
    "YES": "evet", "NO": "hayır", "PLEASE": "lütfen", "THANK_YOU": "teşekkürler",
    "WHERE": "nerede", "WAIT": "bekleyin", "SICK": "hasta", "HURT": "ağrı",
    "HEAD": "baş", "BATHROOM": "tuvalet", "WATER": "su", "DRINK": "içecek",
    "MILK": "süt", "FOOD": "yemek", "HUNGRY": "aç", "THIRSTY": "susamış",
    "HOT": "sıcak","HELLO": "merhaba", "GOODBYE": "güle güle",
}


def rule_parse(glosses):
    """Soldan sağa, her adımda eşleşen en uzun kalıbı alır.
    Dönüş: (cümle parçaları, kalıba uymayan işaretler)"""
    glosses, i, parts, unknown = tuple(glosses), 0, [], []
    while i < len(glosses):
        for pattern, target in _PATTERNS:
            if glosses[i:i + len(pattern)] == pattern:
                parts.append(target)
                i += len(pattern)
                break
        else:
            unknown.append(glosses[i])
            parts.append(WORD_TR.get(glosses[i], glosses[i].lower()) + ".")
            i += 1
    return parts, unknown


_KNOWN = None


def in_domain(glosses):
    """Seq2Seq'in eğitildiği alanın içinde mi? Yani: girdi, sentetik veriyi
    üreten kalıplardan (tekli ya da İZİN VERİLEN ikili birleşim) birebir biri mi?

    Değilse model 'uydurur' ya da kelime yutar. Canlı demoda gördüklerimiz:
        HOT         -> 'Sıcak süt istiyorum.'   (olmayan bir şey ekledi)
        FOOD DRINK  -> 'Yemek istiyorum.'       (içecek kayboldu: istek+istek hiç görülmedi)
        WATER HUNGRY-> 'Su istiyorum.'          (açım kayboldu: istek+durum hiç görülmedi)
    Bu durumlarda her parçayı ayrı çeviren kural tabanlı yedeğe güveniriz."""
    global _KNOWN
    if _KNOWN is None:
        singles, combos = generate_pairs()
        _KNOWN = {g for g, _ in singles} | {g for ps in combos.values() for g, _ in ps}
    return tuple(glosses) in _KNOWN


def rule_translate(glosses):
    """Kural tabanlı çeviri. Kalıba uymayan işaret tek kelime olarak yazılır."""
    return " ".join(rule_parse(glosses)[0])


# ---------------------------------------------------------------------------
# Yazım: küçük harfli hedefi düzgün cümleye çevir
# ---------------------------------------------------------------------------
def _tr_upper(ch):
    return {"i": "İ", "ı": "I"}.get(ch, ch.upper())


def prettify(text):
    """'hastayım. başım ağrıyor.' -> 'Hastayım. Başım ağrıyor.'
    Türkçe büyük harf kuralına dikkat: i -> İ (Python'un upper() fonksiyonu I yapar)."""
    out, capital = [], True
    for ch in text:
        if capital and ch.isalpha():
            out.append(_tr_upper(ch))
            capital = False
        else:
            out.append(ch)
        if ch in ".?!":
            capital = True
    return "".join(out)

# Annotation guidelines (version 0.2, 2026-12-03)

Translated from the Vietnamese original that the annotator used. Part A covers language labels for tokens (the LID gold set). Part B covers sentiment labels for whole comments. Vietnamese examples are kept as they are, with glosses where needed.

The list of ambiguous words in A.4 and the list of named entities in A.5 are the source of `src/mixlid/resources/ambiguous.txt` and `named_entities.txt` (SRS FR-LID-6b). If a list changes here, change those files too.

---

## A. Language labels for tokens

### A.1 Four labels

| Label | Use for | Examples |
|---|---|---|
| `vi` | Vietnamese words, with or without diacritics, including loanwords with Vietnamese spelling | nhanh, qua, đẹp, dep, pin (phone battery), phim, buýt |
| `en` | English words in English spelling | ship, deadline, review, sale, ok, lol |
| `univ` | Tokens of no language | 😍, 100k, 2tr, @minh, #sale, https://..., punctuation, `<USER>`, Shopee, iPhone |
| `unk` | Tokens that fit none of the above, mostly Vietnamese teencode and abbreviations | ko, k, dc, đc, j, vs, mk, ny, khum, okela |

### A.2 Tokenisation

Label exactly the tokens that `mixlid.tokenize` produces. Do not merge or split them. The annotation sheet shows each token and its position `(start, end)` in the NFC-normalised text.

Some consequences:
- "don't" is split into "don", "'", "t". Label "don" and "t" `en` and the apostrophe `univ`.
- "e-commerce" is split into "e", "-", "commerce". Label "e" and "commerce" `en`.
- "ok😍" is two tokens: "ok" (`en`) and "😍" (`univ`).

### A.3 Decision rules

Go through the rules in order and stop at the first that matches.

1. **Not a word** (emoji, numbers, URLs, emails, @mentions, #hashtags, punctuation, the placeholders `<USER>`, `<PHONE>`, `<EMAIL>`, `<URL>`) → `univ`. Hashtags are always `univ`, even "#reviewthật".
2. **Named entities in list A.5** (brands, platforms, products) → `univ`. Foreign names outside the list (people, places, products) are also `univ`. Vietnamese names of people and places ("Minh", "Hà Nội") are `vi`.
3. **Words with Vietnamese diacritics** → `vi`.
4. **Words spelled the same in both languages** (list A.4): choose by **meaning in the sentence**.
   - "pin trâu quá" (pin = phone battery) → `vi`.
   - "nhớ pin bài lên đầu nhóm" (pin = the English verb) → `en`.
   - "hàng hot lắm" → `en`; "trời hot quá" → `en`. "hot" is always English, because no Vietnamese word "hót" has this meaning. "chim hót" (birdsong) written without diacritics is `vi`.
   - If the meaning cannot be told, choose `vi`.
5. **Loanwords with Vietnamese spelling** → `vi`: phim, ga, buýt, cà phê, sô cô la, ti vi, mít tinh, pin (phone battery).
6. **Words that keep their English spelling** → `en`, however common: ship, shipper, deadline, review, sale, check, test, game, fan, online, like, share, comment, feedback, size, ok, oke.
7. **English abbreviations** (ok, lol, omg, btw, idk, asap) → `en`. Note that "100k" is one numeric token and therefore `univ`, while "k" on its own (meaning "không", not) is teencode, see rule 9.
   - **Upper-case abbreviations** (since v0.2) follow their full form:
     - Abbreviation of an English phrase → `en`: IELTS, CV, CEO, GPA, SQL, GPT, ATM, LGBT, USD.
     - Abbreviation of a Vietnamese phrase → `unk` (as in rule 9): VN, TQ, HN, HCM, THPT, CSGT, XHCN.
     - Abbreviated name of an organisation, school or company → `univ` (named entity, rule 2), whether the full name is English or Vietnamese: FTU, RMIT, FPT, UCL, NEU.
     - If the type cannot be told → `unk`, with a note.
8. **Vietnamese words without diacritics that are otherwise spelled correctly** ("dep", "nhanh", "qua") → `vi`.
9. **Vietnamese teencode and abbreviations that are not valid syllables** (ko, k, dc, đc, j, vs, mk, ny, khum, hok, vl, đt) → `unk`. The label is `unk` even if a reader understands the word, because the definition of CMI treats `unk` as a token of no language (SRS FR-FEAT-2).
10. **Words with lengthened characters** ("đẹppp", "quáaaa", "deadlineee", "goood") → label by the base form: `vi` or `en`.
11. **One token that mixes both languages** ("okela") → `unk`.
12. Anything else that is unclear → `unk`, with a comment in the `note` field.

### A.4 Words spelled the same in both languages

Each word below is a valid Vietnamese syllable when written without diacritics and also an English word. `mixlid` decides them by context (tier 3); the annotator decides by meaning (rule A.3.4).

an, am, ban, bang, be, cam, can, chat, con, cut, day, do, hat, hen, hi, hit, hot, in, it, map, mat, me, men, my, nap, net, no, on, pin, sang, so, son, song, tan, tap, ten, that, the, tin, to, ton, top, up

The eight words be, day, hi, my, so, song, that, the were added in v0.2 after an analysis of VietMix and ViHSD.

Notes for annotation:
- "chat" is almost always `en` (messaging). It is `vi` only as "chát" (acrid) without diacritics.
- "in" in "in ra", "máy in" (print, printer) is `vi`; "check in" is `en`.
- "no" in "ăn no" (full) is `vi`; "no comment" is `en`.
- "top" in "top 1", "hàng top" is `en`.
- "tin" in "tin nhắn", "tin tưởng" (message, trust) is `vi`.
- "cut" in "cut tóc", "bị cut" is `en`; "cút" without diacritics is `vi`.
- "so" in "so sánh" (compare) is `vi`; "so cute", "so far" is `en`.
- "the" in "the best", "the end" is `en`; "thế" without diacritics ("the thi") is `vi`.
- "that" in "that's it", "sad that" is `en`; "thật" without diacritics ("that su") is `vi`.
- "day" in "every day", "day 1" is `en`; "đây", "dạy", "dây" without diacritics are `vi`.
- "song" in "list song", "song này hay" (a piece of music) is `en`; "sông", "song song" are `vi`.
- "my" in "my life", "oh my god" is `en`; "Mỹ" (America) without diacritics is `vi`.
- "hi" is `en` as a greeting ("hi mn"); "hí hí", "hì" without diacritics are `vi`.
- "be" is `vi` as "bé" (small, child) without diacritics; `en` as the verb "be" ("to be honest"); `univ` for the ride-hailing app Be (see A.5).

If more words of this kind turn up, add them to the list and record the change in the project log.

### A.5 Named entities labelled `univ`

Brands, platforms and products: shopee, lazada, tiki, sendo, grab, gojek, be, zalo, facebook, fb, messenger, tiktok, youtube, instagram, insta, ig, google, apple, iphone, ipad, macbook, samsung, galaxy, oppo, xiaomi, redmi, vivo, realme, nokia, momo, vnpay, zalopay, viettel, vinaphone, mobifone, ghn, ghtk, uniqlo, pinterest, binance, taobao.

v0.2 added insta, ig, redmi, uniqlo, pinterest, binance, taobao. "be" coincides with "bé" without diacritics and with the English verb "be". Since v0.2, "be" is `univ` only when it clearly means the ride-hailing app; otherwise it is treated as a word of A.4.

The list is case-insensitive. Foreign names outside the list are still labelled `univ` by A.3.2, but `mixlid` will not recognise them; the LID evaluation measures this difference.

### A.6 Storage

One line per sentence in `annotation/lid_gold.jsonl` (SRS §4.4):

```json
{"id": "...", "text": "...", "tokens": [{"text": "ship", "start": 0, "end": 4, "lang": "en"}], "annotator": "A1", "note": ""}
```

Sentences for the gold set come only from train and dev, never from test (SRS FR-DATA-5).

---

## B. Sentiment labels for comments

### B.1 Three labels

| Label | Use when |
|---|---|
| `positive` | The writer is satisfied, praises, or recommends to others |
| `negative` | The writer is dissatisfied, criticises, complains, or warns others |
| `neutral` | No attitude is expressed: questions, descriptions, announcements; or praise and criticism are balanced |

### B.2 Rules

1. Label the attitude of the **writer** towards the **product, service or object being judged**, not the general mood of the sentence. "Hôm nay mệt muốn xỉu, may mà đồ ăn quán này ngon" (exhausted today, luckily the food here is good) is `positive`, because the judgement of the restaurant is praise.
2. Praise and criticism together: choose the part the writer stresses more, usually the part after "nhưng", "mà", "tuy vậy" (but, yet, however). If both weigh the same, `neutral`.
3. Irony: label the intended meaning. "Giao hàng nhanh ghê, có 2 tuần à" (wow, fast delivery, only 2 weeks) is `negative`.
4. A question without a judgement ("size M còn không shop?") is `neutral`.
5. Emoji count towards the attitude: "ok 🙂" leans `positive`, "ok 🙄" leans `negative`.
6. If unsure between two labels, choose one and comment in the `note` field. Do not leave it empty.
7. Do not use the star rating of a review, if there is one.

### B.3 Examples

These examples were written for illustration and do not come from any dataset. The last five mix in English.

| # | Comment | Label | Reason |
|---|---|---|---|
| 1 | Thầy dạy dễ hiểu, nhiệt tình | positive | clear praise |
| 2 | Phòng học nóng, máy chiếu hay hỏng | negative | complaint about facilities |
| 3 | Môn này học vào thứ mấy ạ? | neutral | question |
| 4 | Điện thoại dùng ổn, pin hơi yếu | positive | stresses "dùng ổn" (works fine); the weak battery is secondary |
| 5 | Màn hình đẹp nhưng nóng máy nhanh quá | negative | the part after "nhưng" (but) is stressed |
| 6 | Giao hàng nhanh ghê, có 2 tuần à | negative | irony |
| 7 | Máy đã nhận, chưa dùng thử | neutral | announcement only |
| 8 | Giá hợp lý, đóng gói cẩn thận, sẽ ủng hộ tiếp | positive | praise and a promise to return |
| 9 | Chất lượng tạm được so với giá | neutral | leans to neither side |
| 10 | Đừng mua, lỗi loa ngay ngày đầu | negative | warns others |
| 11 | ship nhanh, hàng ok lắm 😍 | positive | code-mixed, praise |
| 12 | deadline dí quá mà thầy còn không feedback gì | negative | code-mixed, complaint |
| 13 | camera chụp đẹp nhưng battery tụt nhanh vl | negative | code-mixed, the part after "nhưng" weighs more |
| 14 | có ai review con này chưa, đang tính mua | neutral | code-mixed, question |
| 15 | sale 50% mà quality vẫn xịn, recommend nha mn | positive | code-mixed, praise and recommendation |

### B.4 Storage

One line per comment in `annotation/sentiment_gold.jsonl`:

```json
{"id": "...", "label": "positive", "annotator": "A1", "note": ""}
```

A second annotation is done independently, without seeing the first labels or the LLM labels.

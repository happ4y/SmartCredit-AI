# SmartCredit AI

O‘zbek tilidagi, FastAPI + scikit-learn asosidagi kredit xavfini baholash web-ilovasi.

## Talablar
- Python 3.10–3.12
- Internet (Chart.js CDN kutubxonasini yuklash uchun; ilovaning ML backend qismi internet talab qilmaydi)

## O‘rnatish

### Windows
```powershell
cd smartcredit_ai
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py -m uvicorn main:app --reload
```

### macOS / Linux
```bash
cd smartcredit_ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Brauzerda `http://127.0.0.1:8000` manzilini oching.

## Ishlatish tartibi
1. **Ma’lumotlar** bo‘limida “600 ta namunaviy qator yaratish” tugmasini bosing yoki mos CSV yuklang.
2. **Ma’lumotlarni tayyorlash** bo‘limida ustunlar va bo‘sh qiymatlarni ko‘ring.
3. **Mashinali o‘qitish** bo‘limida algoritm va test ulushini tanlab, modelni o‘qiting.
4. **Baholash** bo‘limida test to‘plamidagi metrikalarni hisoblang.
5. **Bashorat** bo‘limida yangi mijoz ma’lumotlarini kiriting.
6. **Hisobot** bo‘limida natijalarni ko‘ring va CSV yuklab oling.

## CSV formati
Majburiy ustunlar:
`age, monthly_income, monthly_expenses, existing_debt, loan_amount, loan_term, credit_history, employment_years, default`

- `default=0`: mijoz kreditni qaytargan.
- `default=1`: mijoz kreditni qaytara olmagan.
- `credit_history`: `yaxshi`, `o‘rtacha` yoki `yomon`.

CSV kamida 50 qator va maqsadli ustunda ikkala sinf (0 va 1) bo‘lishi kerak.

## API hujjatlari
Server ishga tushgach `http://127.0.0.1:8000/docs` manzilida Swagger hujjatlari mavjud.

## ML va baholash haqida
- Preprocessing `Pipeline` ichida bajariladi.
- `train_test_split(..., stratify=y)` yordamida o‘quv va test qismi ajratiladi.
- Imputer, scaler va encoder faqat o‘quv qismiga `fit` qilinadi.
- Test qismi faqat modelni baholash uchun ishlatiladi.
- Random Forest, Logistic Regression va Decision Tree mavjud.
- Metrikalar test qismida hisoblanadi.
- Model `model.joblib` fayliga saqlanadi. Joriy server jarayonida model xotirada ishlatiladi.
- Bashoratlar tarixi hozircha server xotirasida saqlanadi va server qayta ishga tushganda tozalanadi.

## Muhim cheklovlar
Namunaviy dataset sun’iy va ta’limiy maqsadda yaratilgan. Bu ma’lumotlar haqiqiy bank portfeli emas. Model natijalarini real kredit ajratish qarorlarida ishlatmang. Ishlab chiqarish muhitiga chiqarishdan oldin autentifikatsiya, ruxsat nazorati, audit, ma’lumotlarni himoyalash, monitoring, model validatsiyasi va adolat/og‘ish tahlili qo‘shilishi kerak.

Feature importance umumiy model izohidir, sabab-oqibat isboti emas. Logistic Regression va Decision Tree uchun permutation importance test to‘plamida hisoblanadi.

# signate_jpx_news

6th place solution for the [Japan Exchange Group News Analysis Challenge](https://signate.jp/competitions/443) (SIGNATE, 2021).

## Overview

The task was to build a portfolio that chooses which stocks to buy each week, and how much to invest, using news plus financial and price data. This solution combines two parts:

1. **Stock selection**: Two models predict the highest price (`label_high_20`) and lowest price (`label_low_20`) over the next 20 trading days from fundamental and technical features. Each week, up to 30 stocks with the highest predictions are selected. Stocks that disclosed extraordinary losses on TDnet can be excluded (switch with `strategy_id`; the default is 5 = high-price model + extraordinary-loss exclusion).
2. **Cash ratio adjustment**: Nikkei news headlines are turned into features with BERT (`cl-tohoku/bert-base-japanese-whole-word-masking`), and an LSTM estimates weekly sentiment. Worse sentiment is treated as higher risk, so the investment amount is reduced and more cash is held.

The code follows the submission format (`ScoringService` class) of the tutorial provided by SIGNATE.

## Structure

```
src/
  predictor.py   Inference class for submission: ScoringService (get_model / predict)
  module.py      Headline sentiment generation (BERT features + LSTM)
model/
  my_model_label_high_20.pkl / my_model_label_low_20.pkl   Stock selection models
  headline_features/   LSTM weights and precomputed sentiment distribution
  transformers_pretrained/   BERT tokenizer settings
requirements.txt
```

## Usage

The pinned library versions are old, so a Python 3.7 environment is recommended.

```bash
pip install -r requirements.txt
```

The BERT model weights (about 440 MB) are not included because of their size. Run the following once from the repository root to save them under `model/`:

```bash
python -c "from transformers import BertModel; BertModel.from_pretrained('cl-tohoku/bert-base-japanese-whole-word-masking').save_pretrained('model/transformers_pretrained/cl-tohoku/bert-base-japanese-whole-word-masking')"
```

Prepare the competition dataset (distributed by SIGNATE; not included here because redistribution is not allowed) and run the following from the `src` directory:

```python
from predictor import ScoringService

inputs = {
    "stock_list": "path/to/stock_list.csv.gz",
    "stock_price": "path/to/stock_price.csv.gz",
    "stock_fin": "path/to/stock_fin.csv.gz",
    "stock_fin_price": "path/to/stock_fin_price.csv.gz",
    "tdnet": "path/to/tdnet.csv.gz",
    "purchase_date": "path/to/purchase_date.csv",
    "nikkei_article": "path/to/nikkei_article.csv.gz",
}

ScoringService.get_model("../model")
print(ScoringService.predict(inputs))  # CSV string with date, Local Code, budget
```

## Notes

- The code targets the data and rules of the competition period (2021) and may not work as-is with current data.
- The tokenizer files in `model/transformers_pretrained/` come from [cl-tohoku/bert-japanese](https://github.com/cl-tohoku/bert-japanese) by Tohoku University.

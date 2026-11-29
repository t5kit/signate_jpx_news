# signate_jpx_news

[日本取引所グループ ニュース分析チャレンジ](https://signate.jp/competitions/443)（SIGNATE, 2021）の 6 位解法です。

Japan Exchange Group News Analysis Challenge (SIGNATE, 2021) — 6th place solution.

## 概要

コンペの課題は、ニュースと財務・株価データを使って毎週の購入銘柄と投資額を決めるポートフォリオの作成です。この解法は次の 2 つを組み合わせています。

1. **銘柄選択**：財務・テクニカル指標から 20 営業日先の最高値（`label_high_20`）と最安値（`label_low_20`）を予測する 2 つのモデルを使い、予測値の大きい銘柄を週ごとに最大 30 銘柄選びます。TDnet の開示から特別損失が出た銘柄は除外できます（`strategy_id` で切り替え。既定は 5 = 最高値モデル＋特別損失除外）。
2. **現金比率の調整**：日経ニュースの見出しを BERT（`cl-tohoku/bert-base-japanese-whole-word-masking`）で特徴量にし、LSTM で週次のセンチメントを推定します。センチメントが悪いほどリスクが高いとみなし、投資額を減らして現金を多く持ちます。

コードは SIGNATE が配布したチュートリアルの提出形式（`ScoringService` クラス）に沿っています。

## 構成

```
src/
  predictor.py   提出用の推論クラス ScoringService（get_model / predict）
  module.py      ニュース見出しのセンチメント生成（BERT 特徴量 + LSTM）
model/
  my_model_label_high_20.pkl / my_model_label_low_20.pkl   銘柄選択モデル
  headline_features/   LSTM の重みと事前計算したセンチメント分布
  transformers_pretrained/   BERT のトークナイザー設定
requirements.txt
```

## 動かし方

依存ライブラリのバージョンが古いため、Python 3.7 の環境を推奨します。

```bash
pip install -r requirements.txt
```

BERT 本体の重み（約 440MB）はサイズの都合で同梱していません。最初に一度だけ、リポジトリのルートで次を実行して `model/` 以下に保存してください。

```bash
python -c "from transformers import BertModel; BertModel.from_pretrained('cl-tohoku/bert-base-japanese-whole-word-masking').save_pretrained('model/transformers_pretrained/cl-tohoku/bert-base-japanese-whole-word-masking')"
```

コンペのデータセット（SIGNATE から配布。再配布不可のため本リポジトリには含みません）を用意し、`src` ディレクトリで次のように実行します。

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
print(ScoringService.predict(inputs))  # date, Local Code, budget の CSV 文字列
```

## 注意

- コンペ期間中（2021 年）のデータ・仕様に合わせたコードです。現在のデータでそのまま使えるとは限りません。
- `model/transformers_pretrained/` のトークナイザーファイルは東北大学の [cl-tohoku/bert-japanese](https://github.com/cl-tohoku/bert-japanese) によるものです。

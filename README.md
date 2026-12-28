# 中古マンション価格診断

東京23区で中古マンションを探す人向け、取引価格の参考値を推定する学習用Webアプリ。

## 公開アプリ

https://tokyo-condo-price-check.streamlit.app/

## 使用方法

1. 国土交通省の不動産情報ライブラリのCSVが入った `Tokyo_20213_20262.zip` を、このフォルダ直下に置く。
2. `pip install -r requirements.txt`
3. `python train.py` で学習・評価し、model.joblib を保存。
4. `streamlit run app.py` で起動。

Streamlit Community Cloudでは、GitHubのリポジトリを指定し、メインファイルを app.py にする。
model.joblib がない場合もZIPがあれば初回起動時に学習する。

## モデル

- 目的変数：取引価格（万円）
- 説明変数：所在地の区、専有面積、築年数、駅徒歩分数
- 前処理：欠損除外、数値変換、区のOne-Hotエンコーディング
- モデル：scikit-learnのRandomForestRegressor
- 評価：直近約20%の四半期を評価用として分離し、MAEとR²を確認
- 評価後に全データで再学習する

取引価格は過去の実績であり、最新の売出価格や将来価格を保証しない。
同じ区内でも駅や物件状態で価格が異なる。

## データと評価結果

- 期間：2021年第3四半期〜2026年第2四半期
- 元データ：東京都の中古マンション等 189,414件（不動産取引価格情報81,986件、成約価格情報107,428件）。重複を避けるため不動産取引価格情報のみ使用。
- 前処理後の有効データ：69,017件
- 時系列テスト：11,560件
- MAE：1,618万円
- R²：0.727
- 2026年12月28日にStreamlit公開環境で学習と推論の動作を確認した。

## 出典

[国土交通省「不動産情報ライブラリ」](https://www.reinfolib.mlit.go.jp/)
不動産取引価格情報を加工して作成。
利用規約：https://www.reinfolib.mlit.go.jp/help/termsOfUse/

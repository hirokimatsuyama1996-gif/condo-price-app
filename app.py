"""Streamlitで、物件条件から中古マンション参考価格を推定する。"""
import joblib
import pandas as pd
import streamlit as st
from train import DATA, MODEL, FEATURES, train

st.set_page_config(page_title="中古マンション価格診断", page_icon="🏠")
st.title("中古マンション価格診断")
st.write("東京23区の中古マンションの参考価格を、過去の取引データから推定します。")


@st.cache_resource(show_spinner="学習済みモデルを準備しています…")
def get_model():
    if MODEL.exists():
        return joblib.load(MODEL)
    if DATA.exists():
        return train(DATA)
    return None


try:
    result = get_model()
except (ValueError, KeyError) as error:
    st.error(f"学習データを確認してください：{error}")
    st.stop()

if result is None:
    st.warning("学習データが未登録です。リポジトリに Tokyo_20213_20262.zip を追加してください。")
    st.stop()

with st.form("property"):
    ward = st.selectbox("所在地（区）", result["wards"],
                        index=result["wards"].index("港区") if "港区" in result["wards"] else 0)
    left, right = st.columns(2)
    with left:
        area = st.number_input("専有面積（㎡）", 15.0, 200.0, 70.0, step=1.0)
        age = st.number_input("築年数", 0, 80, 15, step=1)
    with right:
        minutes = st.number_input("駅徒歩（分）", 0, 30, 7, step=1)
        asking = st.number_input("売出価格（万円・任意）", 0, 100000, 12000, step=100)
    submitted = st.form_submit_button("価格を診断する", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([[ward, area, age, minutes]], columns=FEATURES)
    estimate = float(result["model"].predict(row)[0])
    st.subheader("診断結果")
    st.metric("推定取引価格", f"{estimate:,.0f}万円")
    st.caption(f"推定坪単価：{estimate / area * 3.305785:,.0f}万円")
    if asking > 0:
        difference = (asking - estimate) / estimate * 100
        st.metric("売出価格の推定値との差", f"{asking - estimate:+,.0f}万円", f"{difference:+.1f}%", delta_color="off")
        st.caption("マイナスは推定値より安い、プラスは推定値より高いことを示します。")
    st.info("参考値です。駅・階数・眺望・管理状況・リフォーム等は考慮していません。購入判断や不動産鑑定の代わりにはなりません。")

with st.expander("モデルとデータについて"):
    st.write(f"Random Forest 回帰 / 有効データ {result['count']:,}件 / 最新データ {result['latest']}")
    st.write(f"時系列テスト：{result['test_count']:,}件、平均絶対誤差（MAE）{result['mae']:,.0f}万円、R² {result['r2']:.3f}")
    st.caption("MAEは評価期間の実際の取引価格との平均的な絶対誤差です。個別物件の誤差範囲を保証しません。")

st.divider()
st.caption("出典：[国土交通省 不動産情報ライブラリ](https://www.reinfolib.mlit.go.jp/) — 不動産取引価格情報を加工して作成。")

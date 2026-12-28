"""国土交通省CSVから中古マンション価格予測モデルを学習する。"""
from pathlib import Path
import io
import re
import unicodedata
import zipfile

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Tokyo_20213_20262.zip"
MODEL = ROOT / "model.joblib"
WARDS = "千代田区 中央区 港区 新宿区 文京区 台東区 墨田区 江東区 品川区 目黒区 大田区 世田谷区 渋谷区 中野区 杉並区 豊島区 北区 荒川区 板橋区 練馬区 足立区 葛飾区 江戸川区".split()
FEATURES = ["ward", "area", "age", "minutes"]
COLUMNS = {
    "ward": ["市区町村名", "市区町村"],
    "area": ["面積（㎡）", "面積（平方メートル）", "面積"],
    "built": ["建築年", "建築時期"],
    "minutes": ["最寄駅：距離（分）", "最寄駅：距離", "最寄り駅：距離（分）", "最寄駅距離（分）"],
    "price": ["取引価格（総額）", "取引価格", "成約価格（総額）"],
    "period": ["取引時点", "取引時期", "成約時期"],
}


def normalize(value):
    return unicodedata.normalize("NFKC", str(value)).strip()


def numeric(value):
    s = normalize(value).replace(",", "")
    # 「30分～60分」などの幅や上限表記は正確な数値ではないため除外。
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:m2|分|円)?", s):
        return None
    return float(re.search(r"[0-9]+(?:\.[0-9]+)?", s).group())


def year(value):
    s = normalize(value)
    match = re.search(r"(19\d{2}|20\d{2})", s)
    if match:
        return int(match.group())
    match = re.search(r"(昭和|平成|令和)(元|\d+)", s)
    if match:
        base = {"昭和": 1925, "平成": 1988, "令和": 2018}[match[1]]
        return base + (1 if match[2] == "元" else int(match[2]))
    return None


def quarter(value):
    s = normalize(value)
    y = year(s)
    q = re.search(r"第?([1-4])四半期|Q([1-4])", s, re.I)
    return y * 4 + int(q[1] or q[2]) - 1 if y and q else None


def read_csv(raw):
    for encoding in ("utf-8-sig", "cp932"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding, dtype=str)
        except UnicodeDecodeError:
            pass
    raise ValueError("CSVの文字コードを読み取れませんでした。")


def read_data(path=DATA):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist()
                       if name.lower().endswith(".csv") and not Path(name).name.startswith("._")]
            if not members:
                raise ValueError("ZIP内にCSVがありません。")
            return pd.concat([read_csv(archive.read(name)) for name in members], ignore_index=True)
    return read_csv(path.read_bytes())


def clean_data(raw):
    raw = raw.copy()
    raw.columns = [normalize(c) for c in raw.columns]
    for type_col in ("種類", "取引の種類", "取引種類"):
        if type_col in raw:
            # 中古マンション以外が含まれている場合は除外。
            raw = raw[raw[type_col].fillna("").str.contains("中古マンション")]
            break
    if "都道府県名" in raw:
        raw = raw[raw["都道府県名"].map(normalize) == "東京都"]
    # 同じ物件の重複した取引価格・成約価格を混ぜない。
    if "価格情報区分" in raw:
        transaction = raw["価格情報区分"].fillna("").str.contains("不動産取引価格")
        if transaction.any():
            raw = raw[transaction]
    cols = {}
    for key, aliases in COLUMNS.items():
        name = next((normalize(a) for a in aliases if normalize(a) in raw.columns), None)
        if name is None:
            raise ValueError(f"{key} の列が見つかりません。CSV列名: {', '.join(raw.columns)}")
        cols[key] = raw[name]
    df = pd.DataFrame(cols)
    df["ward"] = df["ward"].map(normalize)
    for col in ("area", "minutes", "price"):
        df[col] = df[col].map(numeric)
    df["built"] = df["built"].map(year)
    df["period"] = df["period"].map(quarter)
    df["age"] = (df["period"] // 4) - df["built"]
    df = df.dropna(subset=FEATURES + ["price", "period"])
    df = df[df["ward"].isin(WARDS) & df["area"].between(15, 200) &
            df["age"].between(0, 80) & df["minutes"].between(0, 30) &
            df["price"].between(1_000_000, 1_000_000_000)].copy()
    # 応答時の実際の価格（円）ではなく万円を目的変数にする。
    df["price"] = df["price"] / 10_000
    if len(df) < 100:
        raise ValueError("学習に必要な有効データが100件未満です。入力ファイルを確認してください。")
    return df


def make_model():
    enc = ColumnTransformer(
        [("ward", OneHotEncoder(handle_unknown="ignore"), ["ward"])],
        remainder="passthrough"
    )
    reg = RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=4,
                                random_state=42, n_jobs=2)
    return Pipeline([("preprocessing", enc), ("model", reg)])


def train(path=DATA):
    df = clean_data(read_data(path))
    periods = sorted(df["period"].unique())
    if len(periods) < 2:
        raise ValueError("評価のために2期以上の取引データが必要です。")
    # 時系列を守り、直近約20%の四半期は学習に使わず評価する。
    cut = periods[max(1, int(len(periods) * 0.8))]
    train_df = df[df["period"] < cut]
    test_df = df[df["period"] >= cut]
    model = make_model()
    model.fit(train_df[FEATURES], train_df["price"])
    pred = model.predict(test_df[FEATURES])
    mae = float(mean_absolute_error(test_df["price"], pred))
    score = float(r2_score(test_df["price"], pred))
    # 評価が終わった後、公開用モデルは最新期を含む全データで再学習。
    model.fit(df[FEATURES], df["price"])
    latest = int(df["period"].max())
    return {
        "model": model,
        "mae": mae,
        "r2": score,
        "count": len(df),
        "test_count": len(test_df),
        "wards": sorted(df["ward"].unique()),
        "latest": f"{latest // 4}年第{latest % 4 + 1}四半期",
    }


if __name__ == "__main__":
    result = train()
    joblib.dump(result, MODEL, compress=3)
    print(f"学習件数: {result['count']:,} / 評価件数: {result['test_count']:,}")
    print(f"MAE: {result['mae']:,.0f}万円 / R²: {result['r2']:.3f}")
    print(f"保存先: {MODEL}")

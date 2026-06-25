import pandas as pd

def load_and_clean(df: pd.DataFrame):
    before = len(df)

    # Hapus baris tanpa CustomerID
    df = df.dropna(subset=["CustomerID"])
    after_null = len(df)

    # Hapus Quantity & UnitPrice negatif / nol
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]
    after_neg = len(df)

    # Hitung TotalPrice
    df = df.copy()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Pastikan InvoiceDate bertipe datetime
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    stats = {
        "sebelum"         : before,
        "hapus_null"      : before - after_null,
        "hapus_negatif"   : after_null - after_neg,
        "sesudah"         : after_neg,
    }
    return df, stats

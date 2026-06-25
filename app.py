from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import os, sqlite3, pandas as pd, math

from modules.preprocessing import load_and_clean
from modules.rfm import compute_rfm
from modules.clustering import run_kmeans, elbow_scores

app = Flask(__name__)
app.secret_key = "segmentasi_v2_rahasia"
UPLOAD_FOLDER = "static/uploads"
DB_PATH = "database.db"

# ── Flask-Login ────────────────────────────────────────────────────────────
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Silakan login terlebih dahulu."
login_manager.login_message_category = "warning"

class User(UserMixin):
    def __init__(self, id, username):
        self.id = id
        self.username = username

@login_manager.user_loader
def load_user(user_id):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT id, username FROM users WHERE id=?", (user_id,)).fetchone()
    conn.close()
    return User(row[0], row[1]) if row else None

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

# ── Auth ───────────────────────────────────────────────────────────────────
@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","")
        confirm  = request.form.get("confirm","")
        if not username or not password:
            flash("Username dan password wajib diisi.", "danger"); return redirect(url_for("register"))
        if password != confirm:
            flash("Password tidak cocok.", "danger"); return redirect(url_for("register"))
        if len(password) < 6:
            flash("Password minimal 6 karakter.", "danger"); return redirect(url_for("register"))
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("INSERT INTO users (username,password) VALUES (?,?)", (username, generate_password_hash(password)))
            conn.commit(); conn.close()
            flash("Registrasi berhasil! Silakan login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username sudah digunakan.", "danger"); return redirect(url_for("register"))
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","")
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute("SELECT id,username,password FROM users WHERE username=?", (username,)).fetchone()
        conn.close()
        if row and check_password_hash(row[2], password):
            login_user(User(row[0], row[1]))
            flash(f"Selamat datang, {row[1]}!", "success")
            return redirect(url_for("dashboard"))
        flash("Username atau password salah.", "danger")
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Anda telah logout.", "info")
    return redirect(url_for("login"))

# ── Dashboard ──────────────────────────────────────────────────────────────
@app.route("/")
@login_required
def dashboard():
    conn = sqlite3.connect(DB_PATH)
    stats = {"total_transaksi":0,"total_customer":0,"total_cluster":0,"cluster_dist":[]}
    try:
        stats["total_transaksi"] = pd.read_sql("SELECT COUNT(*) as n FROM raw_data", conn).iloc[0,0]
        stats["total_customer"]  = pd.read_sql("SELECT COUNT(DISTINCT CustomerID) as n FROM raw_data", conn).iloc[0,0]
        cdf = pd.read_sql("SELECT Cluster, COUNT(*) as n FROM rfm_clustered GROUP BY Cluster", conn)
        stats["total_cluster"]  = len(cdf)
        stats["cluster_dist"]   = cdf.to_dict(orient="records")
    except: pass
    conn.close()
    return render_template("dashboard.html", stats=stats)

# ── Manajemen Data ─────────────────────────────────────────────────────────
@app.route("/data", methods=["GET","POST"])
@login_required
def data():
    conn   = sqlite3.connect(DB_PATH)
    PER_PAGE = 15
    page   = int(request.args.get("page", 1))
    search = request.args.get("search", "").strip()

    if request.method == "POST":
        action = request.form.get("action")

        # Upload CSV
        if action == "upload":
            file = request.files.get("file")
            if not file or not file.filename.endswith(".csv"):
                flash("Harap upload file CSV!", "danger")
                return redirect(url_for("data"))
            path = os.path.join(UPLOAD_FOLDER, "data.csv")
            file.save(path)
            try:
                df = pd.read_csv(path, encoding="utf-8")
            except UnicodeDecodeError:
                try:
                    df = pd.read_csv(path, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    df = pd.read_csv(path, encoding="cp1252")
            df.to_sql("raw_data", conn, if_exists="replace", index=False)
            conn.commit()
            flash(f"Berhasil import {len(df):,} baris data!", "success")
            conn.close()
            return redirect(url_for("data"))

        # Reset / hapus semua data
        if action == "reset":
            try:
                conn.execute("DROP TABLE IF EXISTS raw_data")
                conn.execute("DROP TABLE IF EXISTS clean_data")
                conn.execute("DROP TABLE IF EXISTS rfm_data")
                conn.execute("DROP TABLE IF EXISTS rfm_clustered")
                conn.commit()
                flash("Semua data berhasil dihapus.", "success")
            except Exception as e:
                flash(str(e), "danger")
            conn.close()
            return redirect(url_for("data"))

    # Ambil data dengan pagination & search
    rows=[]; columns=[]; total_rows=0; total_pages=1
    try:
        if search:
            count_q = f"SELECT COUNT(*) FROM raw_data WHERE CAST(CustomerID AS TEXT) LIKE '%{search}%' OR CAST(InvoiceNo AS TEXT) LIKE '%{search}%'"
            data_q  = f"SELECT * FROM raw_data WHERE CAST(CustomerID AS TEXT) LIKE '%{search}%' OR CAST(InvoiceNo AS TEXT) LIKE '%{search}%' LIMIT {PER_PAGE} OFFSET {(page-1)*PER_PAGE}"
        else:
            count_q = "SELECT COUNT(*) FROM raw_data"
            data_q  = f"SELECT * FROM raw_data LIMIT {PER_PAGE} OFFSET {(page-1)*PER_PAGE}"

        total_rows  = conn.execute(count_q).fetchone()[0]
        total_pages = max(1, math.ceil(total_rows / PER_PAGE))
        df_page     = pd.read_sql(data_q, conn)
        rows        = df_page.to_dict(orient="records")
        columns     = df_page.columns.tolist()
    except: pass

    conn.close()
    return render_template("data.html",
        rows=rows, columns=columns,
        page=page, total_pages=total_pages,
        total_rows=total_rows, search=search,
        per_page=PER_PAGE
    )

# ── Preprocessing ──────────────────────────────────────────────────────────
@app.route("/preprocessing")
@login_required
def preprocessing():
    conn = sqlite3.connect(DB_PATH)
    preview=[]; columns=[]; stats={}; data_kosong=False
    try:
        # Cek dulu apakah tabel raw_data ada
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='raw_data'").fetchone()
        if not tbl:
            data_kosong = True
        else:
            df_raw = pd.read_sql("SELECT * FROM raw_data", conn)
            if df_raw.empty:
                data_kosong = True
            else:
                df_clean, stats = load_and_clean(df_raw)
                df_clean.to_sql("clean_data", conn, if_exists="replace", index=False)
                conn.commit()
                preview = df_clean.head(10).to_dict(orient="records")
                columns = df_clean.columns.tolist()
    except Exception as e:
        flash(str(e), "danger")
    conn.close()
    return render_template("preprocessing.html", preview=preview, columns=columns, stats=stats, data_kosong=data_kosong)

# ── RFM ────────────────────────────────────────────────────────────────────
@app.route("/rfm")
@login_required
def rfm():
    conn = sqlite3.connect(DB_PATH)
    preview=[]; columns=[]; data_kosong=False
    try:
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='clean_data'").fetchone()
        if not tbl:
            data_kosong = True
        else:
            df_clean = pd.read_sql("SELECT * FROM clean_data", conn)
            if df_clean.empty:
                data_kosong = True
            else:
                df_rfm = compute_rfm(df_clean)
                df_rfm.to_sql("rfm_data", conn, if_exists="replace", index=False)
                conn.commit()
                preview = df_rfm.head(20).to_dict(orient="records")
                columns = df_rfm.columns.tolist()
    except Exception as e:
        flash(str(e), "danger")
    conn.close()
    return render_template("rfm.html", preview=preview, columns=columns, data_kosong=data_kosong)

# ── Clustering ─────────────────────────────────────────────────────────────
@app.route("/clustering", methods=["GET","POST"])
@login_required
def clustering():
    conn = sqlite3.connect(DB_PATH)
    k=4; elbow_data={}; data_kosong=False
    try:
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='rfm_data'").fetchone()
        if not tbl:
            data_kosong = True
        else:
            k = int(request.form.get("k", 4))
            df_rfm = pd.read_sql("SELECT * FROM rfm_data", conn)
            if df_rfm.empty:
                data_kosong = True
            else:
                inertias, silhouettes = elbow_scores(df_rfm)
                df_result = run_kmeans(df_rfm, k)
                df_result.to_sql("rfm_clustered", conn, if_exists="replace", index=False)
                conn.commit()
                elbow_data = {"k": list(range(2,11)), "inertia": inertias, "silhouette": silhouettes}
    except Exception as e:
        flash(str(e), "danger")
    conn.close()
    return render_template("clustering.html", elbow_data=elbow_data, k=k, data_kosong=data_kosong)

# ── Hasil ──────────────────────────────────────────────────────────────────
@app.route("/hasil")
@login_required
def hasil():
    conn = sqlite3.connect(DB_PATH)
    preview=[]; columns=[]; scatter=[]; data_kosong=False
    try:
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='rfm_clustered'").fetchone()
        if not tbl:
            data_kosong = True
        else:
            df = pd.read_sql("SELECT * FROM rfm_clustered", conn)
            if df.empty:
                data_kosong = True
            else:
                preview = df.head(50).to_dict(orient="records")
                columns = df.columns.tolist()
                scatter = df[["Recency","Frequency","Monetary","Cluster"]].to_dict(orient="records")
    except Exception as e:
        flash(str(e), "danger")
    conn.close()
    return render_template("hasil.html", preview=preview, columns=columns, scatter=scatter, data_kosong=data_kosong)

# ── Detail Cluster ─────────────────────────────────────────────────────────
@app.route("/detail_cluster")
@login_required
def detail_cluster():
    conn = sqlite3.connect(DB_PATH)
    clusters=[]; data_kosong=False
    try:
        tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='rfm_clustered'").fetchone()
        if not tbl:
            data_kosong = True
        else:
            df = pd.read_sql("SELECT * FROM rfm_clustered", conn)
            if df.empty:
                data_kosong = True
            else:
                profil = df.groupby("Cluster")[["Recency","Frequency","Monetary"]].mean().round(2)
                jumlah = df.groupby("Cluster").size().rename("Jumlah Customer")
                profil = profil.join(jumlah).reset_index()
                LABEL  = {0:"New Customer",1:"Loyal Customer",2:"At Risk",3:"Lost Customer"}
                profil["Label"] = profil["Cluster"].map(lambda x: LABEL.get(x, f"Cluster {x}"))
                clusters = profil.to_dict(orient="records")
    except Exception as e:
        flash(str(e), "danger")
    conn.close()
    return render_template("detail_cluster.html", clusters=clusters, data_kosong=data_kosong)

# ── Export ─────────────────────────────────────────────────────────────────
@app.route("/export")
@login_required
def export():
    return render_template("export.html")

@app.route("/export/csv")
@login_required
def export_csv():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM rfm_clustered", conn); conn.close()
    path = "static/uploads/hasil_segmentasi.csv"
    df.to_csv(path, index=False)
    return send_file(path, as_attachment=True)

@app.route("/export/excel")
@login_required
def export_excel():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM rfm_clustered", conn); conn.close()
    path = "static/uploads/hasil_segmentasi.xlsx"
    df.to_excel(path, index=False)
    return send_file(path, as_attachment=True)

if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    init_db()
    app.run(debug=True)
    
import os
from datetime import datetime, timezone
import psycopg

KB_DIR = r"C:\baidunetdiskdownload\fastAPI\data\raw\kb"
DB_URL = "postgresql://insurance:insurance123@192.168.28.134:5432/insurance_biz"

def dict_row_factory(cursor):
    def make_dict(t):
        return {cursor.description[i][0]: t[i] for i in range(len(t))}
    return make_dict

conn = psycopg.connect(DB_URL, row_factory=dict_row_factory)
cur = conn.cursor()

pdfs = sorted([f for f in os.listdir(KB_DIR) if f.endswith(".pdf")])


def get_clause_type(filename):
    name = filename.replace(".pdf", "")
    if any(w in name for w in ["责任免除", "免责说明", "免责条款", "免责"]):
        return "免责说明"
    elif "产品说明书" in name:
        return "产品说明书"
    elif "重要提示" in name:
        return "重要提示"
    elif "附加" in name:
        return "附加条款"
    else:
        return "主条款"


def get_category(filename):
    name = filename.replace(".pdf", "")
    if any(w in name for w in ["医疗", "住院", "尊享e生", "星相守", "门急诊"]):
        return "medical"
    elif any(w in name for w in ["重疾", "达尔文", "星辰守护", "医联有盟", "豁免重疾"]):
        return "critical_illness"
    elif any(w in name for w in ["寿险", "福满佳", "福有余", "增福"]):
        return "life"
    elif any(w in name for w in ["意外", "学童", "小蜜蜂"]):
        return "accident"
    return None


now = datetime.now(timezone.utc)

# Insert clauses
clause_ids = []
for pdf in pdfs:
    clause_type = get_clause_type(pdf)
    file_path = os.path.join(KB_DIR, pdf).replace("\\", "/")
    cur.execute(
        "INSERT INTO clauses (file_name, file_path, clause_type, created_at, updated_at) "
        "VALUES (%s, %s, %s, %s, %s) RETURNING id",
        (pdf, file_path, clause_type, now, now),
    )
    cid = cur.fetchone()["id"]
    clause_ids.append((cid, pdf, get_category(pdf)))
    print(f"Inserted clause id={cid}: {pdf} [{clause_type}]")

# Insert product_clauses mappings
product_categories = {
    1: "medical", 2: "medical",
    3: "critical_illness", 4: "critical_illness",
    5: "life", 6: "life",
    7: "accident", 8: "accident",
}

print()
for pid, cat in product_categories.items():
    for cid, pdf, clause_cat in clause_ids:
        if clause_cat == cat:
            cur.execute(
                "INSERT INTO product_clauses (product_id, clause_id) VALUES (%s, %s)",
                (pid, cid),
            )
    cur.execute(
        "SELECT COUNT(*) as cnt FROM product_clauses WHERE product_id = %s", (pid,)
    )
    cnt = cur.fetchone()["cnt"]
    print(f"Product {pid} ({cat}): linked {cnt} clauses")

conn.commit()
cur.execute("SELECT COUNT(*) FROM clauses")
print(f"\nTotal clauses: {cur.fetchone()['count']}")
cur.execute("SELECT COUNT(*) FROM product_clauses")
print(f"Total product_clauses: {cur.fetchone()['count']}")
conn.close()
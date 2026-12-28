import json
import re
from difflib import SequenceMatcher

from sklearn.feature_extraction.text import TfidfVectorizer

UNIT_NORM_MAP = {
    "bks": "bungkus", "bungkus": "bungkus",
    "rtg": "renteng", "renteng": "renteng",
    "btl": "botol", "botol": "botol",
    "lbr": "lembar", "lembar": "lembar",
    "kg": "kilo", "kilo": "kilo", "kilogram": "kilo",
    "pak": "pak", "pack": "pak",
    "dus": "dus", "karton": "dus",
    "ikat": "ikat", "bal": "bal", "ball": "bal",
    "slop": "slop", "pcs": "pcs", "buah": "buah", "biji": "biji",
}

WORDS_NUM = {
    "nol": 0, "satu": 1, "se": 1, "dua": 2, "tiga": 3, "empat": 4,
    "lima": 5, "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9,
    "sepuluh": 10, "sebelas": 11,
}
NUM_TOKENS = set(WORDS_NUM.keys()) | {"belas", "puluh", "ratus", "seratus"}

PROTECTED_ITN_PAIRS = [
    ("aqua enam ratus mili", "__AQUA600__", "aqua enam ratus mili"),
    ("aqua 600 mili", "__AQUA600__", "aqua enam ratus mili"),
    ("aqua 600 ml", "__AQUA600__", "aqua enam ratus mili"),
    ("aqua 600ml", "__AQUA600__", "aqua enam ratus mili"),
    ("kemasan satu kilo", "__KEMASAN1KG__", "kemasan satu kilo"),
    ("kemasan 1 kilo", "__KEMASAN1KG__", "kemasan satu kilo"),
    ("kemasan 1 kg", "__KEMASAN1KG__", "kemasan satu kilo"),
    ("kemasan 1kg", "__KEMASAN1KG__", "kemasan satu kilo"),
    ("surya dua belas", "__SURYA12__", "surya dua belas"),
    ("surya 12", "__SURYA12__", "surya dua belas"),
]

CONJ_SPLIT_RE = re.compile(
    r"\s*(?:,|\b(?:habis itu|terus|sama|dan|lalu|kemudian|ditambah|tambah|plus)\b)\s*"
)

LEADING_FILLERS = {
    "ei", "eh", "hei", "hai", "halo", "bang", "mas", "mbak", "bu", "buk", "om", "tante",
    "itu", "ini", "tolong", "catat", "catatin", "catetin", "mau", "beli", "pesan", "pesen",
    "ambil", "ambilin", "kasih", "minta", "order", "dong", "ya", "yah", "deh", "aja", "saja", "nih",
}
TRAILING_FILLERS = {
    "ya", "yah", "dong", "deh", "aja", "saja", "nih", "tuh", "kan",
    "bang", "mas", "bu", "makasih", "terima", "kasih", "terakhir", "juga", "sudah", "udah", "cukup",
}
ALL_FILLERS = LEADING_FILLERS | TRAILING_FILLERS


def normalize_unit(u: str) -> str:
    return UNIT_NORM_MAP.get(str(u).strip().lower(), str(u).strip().lower())


def parse_indo_number(tokens):
    if not tokens:
        return None
    total, current = 0, 0
    for w in tokens:
        if w == "seratus":
            total += 100
        elif w == "ratus":
            total += (current if current > 0 else 1) * 100
            current = 0
        elif w == "puluh":
            total += (current if current > 0 else 1) * 10
            current = 0
        elif w == "belas":
            total += (current if current > 0 else 1) + 10
            current = 0
        elif w in WORDS_NUM:
            current += WORDS_NUM[w]
        else:
            return None
    return total + current


def _apply_itn_protected(text: str) -> str:
    clean = str(text).strip().lower()
    if not clean:
        return ""
    clean = re.sub(
        r"\bse(bungkus|renteng|botol|lembar|kilo|kilogram|pak|pack|dus|karton|ikat|bal|slop)\b",
        r"1 \1",
        clean,
    )
    for raw_p, token_p, _ in PROTECTED_ITN_PAIRS:
        clean = re.sub(rf"\b{re.escape(raw_p)}\b", token_p, clean)
    tokens = clean.split()
    out, i = [], 0
    while i < len(tokens):
        if tokens[i] in NUM_TOKENS:
            j = i
            while j < len(tokens) and tokens[j] in NUM_TOKENS:
                j += 1
            sl = tokens[i:j]
            if sl in (["se"], ["belas"], ["puluh"], ["ratus"]):
                out.append(sl[0])
            else:
                val = parse_indo_number(sl)
                out.append(str(val) if val is not None else " ".join(sl))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def _restore_protected(text: str) -> str:
    s = text
    for _, token_p, canon in PROTECTED_ITN_PAIRS:
        if token_p in s:
            s = s.replace(token_p, canon)
    return s


def _strip_edge_fillers(tokens):
    toks = list(tokens)
    while toks and toks[0] in LEADING_FILLERS:
        toks.pop(0)
    while toks and toks[-1] in TRAILING_FILLERS:
        toks.pop()
    return toks


class SuaraKasirRAG:
    """Hybrid RAG V2 ringan (Char N-Gram TF-IDF + Lexical F1 + OOC Gate, nol PyTorch)."""

    def __init__(self, catalog_path: str):
        self.catalog = self._load_catalog(catalog_path)
        self.all_valid_units = set(UNIT_NORM_MAP.keys()) | set(UNIT_NORM_MAP.values())
        for c in self.catalog:
            self.all_valid_units.update(c["prices"].keys())

        docs = [f"{c['name'].lower()} {' '.join(c['aliases'])}" for c in self.catalog]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), norm="l2")
        self.cat_mat = self.vectorizer.fit_transform(docs)

    def _load_catalog(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw_cat = json.load(f)
        entries = raw_cat if isinstance(raw_cat, list) else raw_cat.get("products", list(raw_cat.values()))
        catalog = []
        for idx, item in enumerate(entries, 1):
            sku_id = str(item.get("sku_id") or item.get("id") or f"SKU{idx:02d}")
            name = str(item.get("catalog_name") or item.get("name") or item.get("written") or sku_id).strip()
            prices = {}
            raw_units = item.get("units") or item.get("prices") or {}
            if isinstance(raw_units, dict):
                for u, val in raw_units.items():
                    p = val.get("price", 0) if isinstance(val, dict) else val
                    prices[normalize_unit(u)] = int(p)

            aliases = {name.lower()}
            for k in ["spoken", "written", "aliases", "spoken_forms"]:
                v = item.get(k)
                if isinstance(v, list):
                    aliases.update(str(x).strip().lower() for x in v if x)
                elif isinstance(v, str) and v.strip():
                    aliases.add(v.strip().lower())

            catalog.append({
                "sku_id": sku_id,
                "name": name,
                "aliases": sorted(aliases, key=len, reverse=True),
                "prices": prices,
            })
        return catalog

    def _segment_clauses(self, text: str):
        itn_prot = _apply_itn_protected(text)
        if not itn_prot:
            return []
        raw_chunks = [c.strip() for c in CONJ_SPLIT_RE.split(itn_prot) if c.strip()]
        clauses = []
        for chunk in raw_chunks:
            toks = _strip_edge_fillers(chunk.split())
            if not toks:
                continue
            digit_pos = [i for i, t in enumerate(toks) if t.isdigit()]
            if len(digit_pos) <= 1:
                clauses.append(" ".join(toks))
                continue
            if digit_pos[0] == 0:
                cur = []
                for tok in toks:
                    if tok.isdigit() and cur:
                        cl = _strip_edge_fillers(cur)
                        if cl:
                            clauses.append(" ".join(cl))
                        cur = [tok]
                    else:
                        cur.append(tok)
                cl = _strip_edge_fillers(cur)
                if cl:
                    clauses.append(" ".join(cl))
            else:
                cur, i = [], 0
                while i < len(toks):
                    cur.append(toks[i])
                    if toks[i].isdigit():
                        if i + 1 < len(toks) and toks[i + 1] in self.all_valid_units:
                            i += 1
                            cur.append(toks[i])
                        cl = _strip_edge_fillers(cur)
                        if cl:
                            clauses.append(" ".join(cl))
                        cur = []
                    i += 1
                cl = _strip_edge_fillers(cur)
                if cl:
                    clauses.append(" ".join(cl))
        return clauses

    def _extract_qty_unit_brand(self, pcl: str):
        toks = _strip_edge_fillers(pcl.split())
        qty, qty_idx = 1, None
        for idx, tok in enumerate(toks):
            if tok.isdigit():
                qty, qty_idx = int(tok), idx
                break

        unit, unit_idx = "", None
        if qty_idx is not None:
            if qty_idx + 1 < len(toks) and toks[qty_idx + 1] in self.all_valid_units:
                unit, unit_idx = normalize_unit(toks[qty_idx + 1]), qty_idx + 1
            elif qty_idx - 1 >= 0 and toks[qty_idx - 1] in self.all_valid_units:
                unit, unit_idx = normalize_unit(toks[qty_idx - 1]), qty_idx - 1
        if not unit:
            for idx, tok in enumerate(toks):
                if tok in self.all_valid_units:
                    unit, unit_idx = normalize_unit(tok), idx
                    break

        brand_toks = [
            tok for idx, tok in enumerate(toks)
            if idx != qty_idx and idx != unit_idx and tok not in ALL_FILLERS
        ]
        brand_q = _restore_protected(" ".join(brand_toks)).strip()
        return qty, unit, brand_q

    def _infer_unit(self, brand_q: str, cat: dict) -> str:
        valid_u = list(cat["prices"].keys())
        if not valid_u:
            return ""
        if len(valid_u) == 1:
            return valid_u[0]
        al_toks = set()
        for al in cat["aliases"]:
            al_toks.update(re.findall(r"[a-z0-9]+", al))
        leftover = [w for w in re.findall(r"[a-z0-9]+", brand_q.lower()) if w not in al_toks]
        cands = leftover + ([" ".join(leftover)] if len(leftover) > 1 else [])
        best_u, best_sim = valid_u[0], 0.0
        for cand in cands:
            for u in valid_u:
                r = SequenceMatcher(None, cand.replace(" ", ""), u).ratio()
                if r > best_sim:
                    best_sim, best_u = r, u
        return best_u

    def extract_order(
        self,
        transcript: str,
        score_thresh: float = 0.70,
        lex_thresh: float = 0.40,
        char_thresh: float = 0.68,
    ):
        """Ekstrak pesanan menjadi item valid (masuk struk) & item luar katalog (ditolak)."""
        clauses = self._segment_clauses(transcript)
        items = []
        unknown_items = []
        total = 0

        for pcl in clauses:
            qty, unit, brand_q = self._extract_qty_unit_brand(pcl)
            q_clean = re.sub(r"\s+", " ", brand_q.lower()).strip()

            meaningful_toks = [w for w in re.findall(r"[a-z0-9]+", q_clean) if w not in ALL_FILLERS]
            if not meaningful_toks or qty <= 0:
                continue

            q_vec = self.vectorizer.transform([q_clean])
            sim = (q_vec @ self.cat_mat.T).toarray()[0]
            q_toks = set(meaningful_toks)

            best_idx, best_sc = 0, -1e9
            best_lex_win, best_char_win, best_sim_win = 0.0, 0.0, 0.0

            for idx, cat in enumerate(self.catalog):
                best_lex, best_char = 0.0, 0.0
                for al in cat["aliases"]:
                    al_toks = set(re.findall(r"[a-z0-9]+", al))
                    char_r = SequenceMatcher(None, q_clean, al).ratio()
                    best_char = max(best_char, char_r)

                    if al_toks and q_toks:
                        inter = len(q_toks & al_toks)
                        if inter > 0:
                            p = inter / len(q_toks)
                            r = inter / len(al_toks)
                            f1 = 2 * p * r / (p + r)
                            best_lex = max(best_lex, f1 + (0.35 if al in q_clean else 0.0))
                        elif char_r >= 0.65:
                            best_lex = max(best_lex, char_r * 0.6)

                u_bonus = 0.15 if (unit and unit in cat["prices"]) else 0.0
                vec_sc = float(sim[idx])
                sc = vec_sc + best_lex * 1.4 + u_bonus

                if sc > best_sc:
                    best_sc = sc
                    best_idx = idx
                    best_lex_win = best_lex
                    best_char_win = best_char
                    best_sim_win = vec_sc

            cat = self.catalog[best_idx]

            is_valid = (
                best_sc >= score_thresh
                and (best_lex_win >= lex_thresh or best_char_win >= char_thresh)
            )

            if not is_valid:
                unknown_items.append({
                    "spoken_item": brand_q,
                    "qty": qty,
                    "unit": unit or "-",
                    "closest_sku": cat["name"],
                    "score": round(best_sc, 2),
                    "vec": round(best_sim_win, 2),
                    "char": round(best_char_win, 2),
                })
                continue

            if not unit or unit not in cat["prices"]:
                unit = self._infer_unit(brand_q, cat)

            price = cat["prices"].get(unit, 0)
            subtotal = qty * price
            items.append({
                "sku_id": cat["sku_id"],
                "Produk": cat["name"],
                "Satuan": unit,
                "Jumlah": qty,
                "Harga Satuan": price,
                "Subtotal": subtotal,
            })
            total += subtotal

        return {
            "items": items,
            "total": total,
            "unknown_items": unknown_items,
        }

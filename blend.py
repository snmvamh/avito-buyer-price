# Собираем предсказания моделей, подбираем пороги NONE по вертикалям на val, пишем answer.csv
import argparse
import csv
import pickle

import numpy as np
import pandas as pd

from qa import build_context, load

MISSING = -30.0
MAX_CHARS = 60


def merge(preds):
    """Усредняем logp по символам между моделями."""
    out = []
    for docs in zip(*preds):
        st, en = {}, {}
        for d in docs:
            for k in d['start']:
                st[k] = 0.0
            for k in d['end']:
                en[k] = 0.0
        for d in docs:
            for k in st:
                st[k] += d['start'].get(k, MISSING) / len(docs)
            for k in en:
                en[k] += d['end'].get(k, MISSING) / len(docs)
        out.append(dict(start=st, end=en, null=float(np.mean([d['null'] for d in docs]))))
    return out


def clean(s):
    # в разметке цена начинается с буквы/цифры и не кончается на запятую, скобку, вопрос и т.п.
    s = s.strip()
    while s and not s[0].isalnum():
        s = s[1:].lstrip()
    while s and not (s[-1].isalnum() or s[-1] in '₽.$€'):
        s = s[:-1].rstrip()
    return s


def decode(payload, d):
    ctx, spans = build_context(payload)
    ends = sorted(d['end'].items())
    best, best_txt = -1e9, 'NONE'
    for s, ls in d['start'].items():
        lim = next(((a, b) for a, b in spans if a <= s < b), None)
        if lim is None:
            continue
        for e, le in ends:
            if e <= s:
                continue
            if e > lim[1] or e - s > MAX_CHARS:
                break
            if ls + le > best:
                txt = clean(ctx[s:e])
                if txt:
                    best, best_txt = ls + le, txt
    return best_txt, best - d['null']


def f1_parts(gold, pred):
    p = sum(x != 'NONE' for x in pred)
    t = sum(x != 'NONE' for x in gold)
    c = sum(g == x and g != 'NONE' for g, x in zip(gold, pred))
    return 2 * c / (p + t) if p + t else 1.0


def score(df, pred):
    res = {}
    for v, g in df.assign(pred=pred).groupby('vertical'):
        res[v] = f1_parts(g.target.tolist(), g.pred.tolist())
    return np.mean(list(res.values())), res


def apply_thr(df, txt, margin, thr):
    return [t if m > thr[v] else 'NONE' for t, m, v in zip(txt, margin, df.vertical)]


def fit_thr(df, txt, margin):
    thr = {}
    grid = np.arange(-8, 8.01, 0.25)
    for v in df.vertical.unique():
        idx = np.where(df.vertical == v)[0]
        gold = df.target.values[idx]
        best = None
        for th in grid:
            pr = [txt[i] if margin[i] > th else 'NONE' for i in idx]
            f = f1_parts(gold, pr)
            if best is None or f > best[0] + 1e-9:
                best = (f, th)
        thr[v] = best[1]
    return thr


def run(names, verbose=True):
    va = load('val.csv')
    te = load('test.csv')
    packs = []
    for n in names:
        with open(f'preds/{n}.pkl', 'rb') as f:
            packs.append(pickle.load(f))
    out = {}
    for split, df in [('val', va), ('test', te)]:
        for p in packs:
            assert p[split]['chat_id'] == df.chat_id.tolist()
        docs = merge([p[split]['chars'] for p in packs])
        dec = [decode(pl, d) for pl, d in zip(df.payload, docs)]
        out[split] = ([x[0] for x in dec], np.array([x[1] for x in dec]))
    txt, margin = out['val']
    thr = fit_thr(va, txt, margin)
    s, per = score(va, apply_thr(va, txt, margin, thr))
    s0, per0 = score(va, apply_thr(va, txt, margin, {v: 0.0 for v in thr}))
    if verbose:
        print(names)
        print(f'  thr=0: {s0:.4f}', {k: round(v, 4) for k, v in per0.items()})
        print(f'  tuned: {s:.4f}', {k: round(v, 4) for k, v in per.items()}, thr)
    return va, te, out, thr


def write_answer(te, txt, margin, thr, path):
    pred = apply_thr(te, txt, margin, thr)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(['chat_id', 'target_price'])
        for cid, p in zip(te.chat_id, pred):
            w.writerow([cid, p])
    check(te, path)


def check(te, path):
    with open(path, encoding='utf-8') as f:
        head = f.readline().strip()
    a = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert head == 'chat_id,target_price', head
    assert len(a) == len(te) == a.chat_id.nunique()
    assert set(a.chat_id) == set(te.chat_id)
    assert (a.chat_id.values == te.chat_id.values).all()
    assert (a.target_price != '').all()
    print(f'{path}: ok, {len(a)} строк, с ценой {(a.target_price != "NONE").sum()}')
    print(a.assign(v=te.vertical).groupby('v').target_price.apply(lambda s: (s != 'NONE').mean()).round(3).to_dict())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--out', default='')
    ap.add_argument('--tuned', action='store_true')  # по умолчанию порог 0: подбор на val почти ничего не дает и переобучается
    args = ap.parse_args()
    va, te, out, thr = run(args.names)
    if not args.tuned:
        thr = {v: 0.0 for v in thr}
    if args.out:
        write_answer(te, *out['test'], thr, args.out)

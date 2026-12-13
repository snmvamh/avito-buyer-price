# Извлечение цены покупателя как QA: ищем начало и конец ответа в репликах покупателя,
# CLS-токен означает "цены нет".
import argparse
import json
import os
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

# папка с train.csv, val.csv, test.csv; можно переопределить через DATA_DIR
DATA = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
VERT_RU = {'Goods': 'товары', 'Transport': 'транспорт', 'Realty': 'недвижимость', 'Services': 'услуги'}


def load(name):
    return pd.read_csv(os.path.join(DATA, name), dtype=str, keep_default_na=False)


def build_context(payload):
    """Склеиваем диалог в одну строку, запоминаем где лежат реплики покупателя."""
    parts, spans, pos = [], [], 0
    for m in json.loads(payload):
        head = 'продавец: ' if m['side'] else 'покупатель: '
        text = m['text']
        if not m['side']:
            spans.append((pos + len(head), pos + len(head) + len(text)))
        line = head + text + '\n'
        parts.append(line)
        pos += len(line)
    return ''.join(parts), spans


def find_answers(ctx, spans, target):
    if target in ('', 'NONE'):
        return []
    res = []
    for a, b in spans:
        i = ctx.find(target, a, b)
        while i != -1 and i + len(target) <= b:
            res.append((i, i + len(target)))
            i = ctx.find(target, i + 1, b)
    return res


def encode(df, tok, max_len, stride):
    rows = []
    for k, r in enumerate(df.itertuples()):
        ctx, spans = build_context(r.payload)
        answers = find_answers(ctx, spans, getattr(r, 'target', 'NONE'))
        enc = tok(VERT_RU[r.vertical], ctx, truncation='only_second', max_length=max_len, stride=stride,
                  return_overflowing_tokens=True, return_offsets_mapping=True)
        for w in range(len(enc['input_ids'])):
            ids = enc['input_ids'][w]
            seq = enc.sequence_ids(w)
            offs = enc['offset_mapping'][w]
            allowed = np.zeros(len(ids), dtype=bool)
            allowed[0] = True
            starts = np.zeros(len(ids), dtype=np.float32)
            ends = np.zeros(len(ids), dtype=np.float32)
            for j, (s, e) in enumerate(offs):
                if seq[j] != 1 or e <= s:
                    continue
                if any(a <= s and e <= b for a, b in spans):
                    allowed[j] = True
                for a, b in answers:
                    if s <= a < e:
                        starts[j] = 1
                    if s < b <= e:
                        ends[j] = 1
            # если ответ в окно не попал целиком, учим "нет ответа"
            if starts.sum() == 0 or ends.sum() == 0:
                starts[:] = 0
                ends[:] = 0
                starts[0] = ends[0] = 1
            rows.append(dict(doc=k, ids=ids, allowed=allowed, starts=starts, ends=ends,
                             offs=[(s, e) if seq[j] == 1 else (-1, -1) for j, (s, e) in enumerate(offs)]))
    return rows


def make_chunks(rows, bs, max_tokens):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['ids']))
    chunks, cur = [], []
    for i in order:
        L = (len(rows[i]['ids']) + 63) // 64 * 64
        if cur and (len(cur) + 1 > bs or (len(cur) + 1) * L > max_tokens):
            chunks.append(cur)
            cur = []
        cur.append(i)
    chunks.append(cur)
    return chunks


def batches(rows, bs, shuffle, pad_id, max_tokens=4096):
    chunks = make_chunks(rows, bs, max_tokens)
    if shuffle:
        random.shuffle(chunks)
    for ch in chunks:
        L = max(len(rows[i]['ids']) for i in ch)
        L = (L + 63) // 64 * 64  # меньше разных форм тензоров, MPS так легче
        ids = np.full((len(ch), L), pad_id)
        att = np.zeros((len(ch), L), dtype=np.int64)
        allowed = np.zeros((len(ch), L), dtype=bool)
        st = np.zeros((len(ch), L), dtype=np.float32)
        en = np.zeros((len(ch), L), dtype=np.float32)
        for b, i in enumerate(ch):
            r = rows[i]
            n = len(r['ids'])
            ids[b, :n] = r['ids']
            att[b, :n] = 1
            allowed[b, :n] = r['allowed']
            st[b, :n] = r['starts']
            en[b, :n] = r['ends']
        yield ch, [torch.tensor(x) for x in (ids, att, allowed, st, en)]


def span_loss(logits, allowed, target):
    logits = logits.masked_fill(~allowed, -1e4)
    pos = logits.masked_fill(target == 0, -1e4)
    return (torch.logsumexp(logits, -1) - torch.logsumexp(pos, -1)).mean()


@torch.no_grad()
def predict(model, rows, bs, pad_id, device, max_tokens):
    model.eval()
    out = [None] * len(rows)
    for ch, (ids, att, allowed, _, _) in batches(rows, bs, False, pad_id, max_tokens):
        o = model(input_ids=ids.to(device), attention_mask=att.to(device))
        if device == 'mps':
            torch.mps.empty_cache()
        allowed = allowed.to(device)
        ls = torch.log_softmax(o.start_logits.float().masked_fill(~allowed, -1e4), -1).cpu().numpy()
        le = torch.log_softmax(o.end_logits.float().masked_fill(~allowed, -1e4), -1).cpu().numpy()
        for b, i in enumerate(ch):
            n = len(rows[i]['ids'])
            out[i] = (ls[b, :n], le[b, :n])
    return out


def to_chars(rows, logp, n_docs):
    """Переводим логиты токенов в оценки по символам: {позиция начала: logp}, {позиция конца: logp}, null."""
    res = [dict(start={}, end={}, null=0.0, nwin=0) for _ in range(n_docs)]
    for r, (ls, le) in zip(rows, logp):
        d = res[r['doc']]
        null = float(ls[0] + le[0])
        d['null'] = null if d['nwin'] == 0 else min(d['null'], null)
        d['nwin'] += 1
        for j, (s, e) in enumerate(r['offs']):
            if s < 0 or not r['allowed'][j]:
                continue
            d['start'][s] = max(d['start'].get(s, -1e9), float(ls[j]))
            d['end'][e] = max(d['end'].get(e, -1e9), float(le[j]))
    for d in res:
        d.pop('nwin')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='ai-forever/ruRoberta-large')
    ap.add_argument('--name', required=True)
    ap.add_argument('--train', default='train')  # train или train+val
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--lr', type=float, default=1.5e-5)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--max_tokens', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    pad_id = tok.pad_token_id

    tr = load('train.csv')
    va = load('val.csv')
    te = load('test.csv')
    if args.train == 'train+val':
        tr = pd.concat([tr, va], ignore_index=True)
    if args.limit:
        tr = tr.sample(args.limit, random_state=0)

    t0 = time.time()
    tr_rows = encode(tr, tok, args.max_len, 128)
    va_rows = encode(va, tok, args.max_len, 128)
    te_rows = encode(te, tok, args.max_len, 128)
    print(f'encoded: {len(tr_rows)} train windows, {time.time() - t0:.0f}s', flush=True)

    steps_per_epoch = len(make_chunks(tr_rows, args.bs, args.max_tokens))
    total = int(steps_per_epoch * args.epochs)
    no_decay = ['bias', 'LayerNorm.weight', 'layer_norm.weight']
    groups = [
        {'params': [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], 'weight_decay': 0.01},
        {'params': [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], 'weight_decay': 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    step = 0
    done = False
    while not done:
        model.train()
        run = 0.0
        for k, (_, (ids, att, allowed, st, en)) in enumerate(batches(tr_rows, args.bs, True, pad_id, args.max_tokens)):
            ids, att, allowed, st, en = [x.to(device) for x in (ids, att, allowed, st, en)]
            o = model(input_ids=ids, attention_mask=att)
            loss = (span_loss(o.start_logits, allowed, st) + span_loss(o.end_logits, allowed, en)) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
            step += 1
            if step % 50 == 0 and device == 'mps':
                torch.mps.empty_cache()
            if step % 100 == 0:
                print(f'step {step}/{total} loss {run:.4f} {time.time() - t0:.0f}s', flush=True)
            if step >= total:
                done = True
                break

    os.makedirs('preds', exist_ok=True)
    res = {}
    for split, df, rows in [('val', va, va_rows), ('test', te, te_rows)]:
        logp = predict(model, rows, 32, pad_id, device, 2 * args.max_tokens)
        res[split] = dict(chat_id=df.chat_id.tolist(), chars=to_chars(rows, logp, len(df)))
    with open(f'preds/{args.name}.pkl', 'wb') as f:
        pickle.dump(res, f)
    print('done', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()

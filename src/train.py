# trains the model, keeps the best checkpoint on validation safe IoU, then scores it once on the test set
# run from the repo folder:  python -m src.train --epochs 25
import argparse
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader

from src.data import IGN, seed_everything, load_dataset, split_ids, DroneData
from src.model import build_model, count_params


def evaluate(model, dl, device):
    # pixel accuracy, safe IoU, hazard IoU and mean IoU (ignored pixels skipped)
    model.eval()
    tp, fp, fn = np.zeros(2), np.zeros(2), np.zeros(2)
    correct = total = 0
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).argmax(1).cpu()
            keep = y != IGN
            p, t = pred[keep], y[keep]
            correct += (p == t).sum().item(); total += keep.sum().item()
            for c in (0, 1):
                tp[c] += ((p == c) & (t == c)).sum().item()
                fp[c] += ((p == c) & (t != c)).sum().item()
                fn[c] += ((p != c) & (t == c)).sum().item()
    iou = tp / np.maximum(tp + fp + fn, 1)
    return dict(acc=correct / max(total, 1), iou_safe=iou[1], iou_hazard=iou[0], miou=iou.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--data', default=None, help='dataset folder, downloads from kaggle if not given')
    ap.add_argument('--out', default='best_model.pt')
    args = ap.parse_args()

    seed_everything()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('using', device)

    pairs = load_dataset(args.data)
    train_ids, val_ids, test_ids = split_ids(len(pairs))
    print(len(train_ids), 'train /', len(val_ids), 'val /', len(test_ids), 'test')

    train_dl = DataLoader(DroneData(pairs, train_ids, train=True), batch_size=args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(DroneData(pairs, val_ids), batch_size=args.batch)
    test_dl = DataLoader(DroneData(pairs, test_ids), batch_size=args.batch)

    model = build_model(device)
    print(f'{count_params(model)/1e6:.1f}M parameters')

    loss_fn = nn.CrossEntropyLoss(ignore_index=IGN)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)  # slowly lowers the lr

    best = -1
    for ep in range(1, args.epochs + 1):
        model.train(); run = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            run += loss.item() * len(x)
        sched.step()
        m = evaluate(model, val_dl, device)
        if m['iou_safe'] > best:
            best = m['iou_safe']; torch.save(model.state_dict(), args.out)
        print(f"epoch {ep:2d} | loss {run/len(train_dl.dataset):.3f} | val acc {m['acc']:.3f} | val safe IoU {m['iou_safe']:.3f}")

    # final score on images the model has never seen
    model.load_state_dict(torch.load(args.out, map_location=device))
    res = evaluate(model, test_dl, device)
    print(f"TEST  pixel accuracy {res['acc']:.1%}")
    print(f"TEST  safe IoU       {res['iou_safe']:.3f}")
    print(f"TEST  hazard IoU     {res['iou_hazard']:.3f}")
    print(f"TEST  mean IoU       {res['miou']:.3f}")


if __name__ == '__main__':
    main()

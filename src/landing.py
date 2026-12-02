# picks a landing spot: the safe pixel farthest from any hazard (center of the biggest clear circle)
# run from the repo folder after training:  python -m src.landing
import argparse
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from scipy import ndimage

from src.data import IGN, seed_everything, load_dataset, split_ids, to_tensor
from src.model import build_model


def landing_spot(safe_mask):
    padded = np.pad(safe_mask, 1, constant_values=0)  # outside the photo = unknown, so treat it as unsafe
    dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]  # distance to nearest hazard or photo edge
    if dist.max() == 0:
        return None, 0  # nowhere safe, don't land
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    return (int(x), int(y)), float(dist.max())


def predict(model, img, device):
    with torch.no_grad():
        return model(to_tensor(img)[None].to(device)).argmax(1)[0].cpu().numpy()


def colorize(m):
    out = np.zeros((*m.shape, 3), np.uint8)
    out[m == 1] = (60, 200, 90)    # safe
    out[m == 0] = (220, 60, 60)    # hazard
    out[m == IGN] = (40, 40, 40)   # ignored
    return out


def overlay(img, pred):
    tint = img.copy()
    tint[pred == 1] = (0.6 * img[pred == 1] + 0.4 * np.array([60, 200, 90])).astype(np.uint8)
    tint[pred == 0] = (0.6 * img[pred == 0] + 0.4 * np.array([220, 60, 60])).astype(np.uint8)
    return tint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='best_model.pt')
    ap.add_argument('--data', default=None)
    ap.add_argument('--n', type=int, default=4, help='how many test photos to show')
    ap.add_argument('--out', default='results.png')
    args = ap.parse_args()

    seed_everything()  # same seed = same test split as training
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pairs = load_dataset(args.data)
    _, _, test_ids = split_ids(len(pairs))

    model = build_model(device, pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    show = test_ids[:args.n]
    fig, ax = plt.subplots(len(show), 3, figsize=(15, 3.6 * len(show)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(show):
        img, gt = pairs[i]
        pred = predict(model, img, device)
        spot, rad = landing_spot(pred == 1)
        vis = overlay(img, pred)
        if spot:
            cv2.circle(vis, spot, int(rad), (255, 255, 255), 3)
            cv2.drawMarker(vis, spot, (255, 255, 255), cv2.MARKER_CROSS, 25, 3)
        ax[r, 0].imshow(img); ax[r, 0].set_title('test photo')
        ax[r, 1].imshow(colorize(gt)); ax[r, 1].set_title('true labels')
        ax[r, 2].imshow(vis); ax[r, 2].set_title(f'prediction + landing spot (clear radius {rad:.0f}px)')
        for a in ax[r]: a.axis('off')
    plt.tight_layout(); plt.savefig(args.out, dpi=110, bbox_inches='tight')
    print('saved', args.out)


if __name__ == '__main__':
    main()

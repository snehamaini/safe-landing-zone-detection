# u-net with a resnet34 encoder pretrained on imagenet (transfer learning, since 400 images is small)
import segmentation_models_pytorch as smp


def build_model(device='cpu', pretrained=True):
    model = smp.Unet('resnet34', encoder_weights='imagenet' if pretrained else None, classes=2)
    return model.to(device)


def count_params(model):
    return sum(p.numel() for p in model.parameters())

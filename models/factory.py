from models.backbones.rbnet import RBNet
from models.hybrid.rbnet_cbam import RBNetCBAM
from models.hybrid.rbnet_cbam_hybrid import RBNetCBAMHybrid


def get_model(model_name, num_classes):
    model_name = model_name.lower()

    if model_name == "rbnet":
        return RBNet(num_classes=num_classes)

    elif model_name == "rbnet_cbam":
        return RBNetCBAM(num_classes=num_classes)

    elif model_name == "rbnet_cbam_hybrid":
        return RBNetCBAMHybrid(num_classes=num_classes)

    else:
        raise ValueError(f"❌ Unknown model: {model_name}")

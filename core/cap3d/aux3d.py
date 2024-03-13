import argparse
import os
import errno
from PIL import Image
import torch
from torchvision import transforms
from deps.zoedepth.utils.misc import colorize
import math


def mkdir(path: str):
    try:
        os.makedirs(path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise ValueError("Invalid output path!")


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "y", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "n", "false", "f", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError(
            "Boolean value expected!: yes, y, true, t, 1 OR no, n, false, f, 0"
        )


def load_img_to_tensor(img_path, device):
    img_PIL = Image.open(img_path).convert("RGB")
    return transforms.ToTensor()(img_PIL).to(device)


# Since we store seperately the pixel depth values (in a .pt file) and do not rely on the produced depth image for reading the values, we let the visualizer
# dynamically chose the min and max normalization values to produce esthetically better images. It uses percentiles and not simply tensor.min() and .max().
# See the zoedepth.utils.misc.colorize() function.
def save_depth_to_img(depth_tensor, img_path):
    colored = colorize(depth_tensor, cmap="magma_r")
    Image.fromarray(colored).save(img_path)


def show_tensor_as_img_blocking(img_tensor):
    img_PIL = Image.fromarray(
        (img_tensor * 255).to(torch.uint8).permute(1, 2, 0).detach().cpu().numpy()
    ).show()


def resize_long_edge_size(img_PIL, size):
    width, height = img_PIL.size
    out_img = img_PIL
    if width == height:
        out_img = img_PIL.resize((size, size), resample=Image.LANCZOS)
    elif height > width:
        ratio = float(width) / float(height)
        newwidth = ratio * size
        out_img = img_PIL.resize(
            (int(math.floor(newwidth)), size), resample=Image.LANCZOS
        )
    elif width > height:
        ratio = float(height) / float(width)
        newheight = ratio * size
        out_img = img_PIL.resize(
            (size, int(math.floor(newheight))), resample=Image.LANCZOS
        )
    return out_img

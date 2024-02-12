import argparse
import os
import errno
from PIL import Image
from torchvision import transforms
from zoedepth.utils.misc import colorize

def mkdir(path : str):
    try:
        os.makedirs(path)
    except OSError as e:
        if e.errno != errno.EEXIST: raise ValueError("Invalid output path!")

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes','y','true','t','1'):
        return True
    elif v.lower() in ('no','n','false','f','0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected!: yes, y, true, t, 1 OR no, n, false, f, 0')
    
def load_img_to_tensor(img_path, device):
    img_PIL = Image.open(img_path).convert("RGB")
    return transforms.ToTensor()(img_PIL).to(device)

def save_depth_to_img(depth_tensor, img_path):
    colored = colorize(depth_tensor, cmap='magma_r')
    Image.fromarray(colored).save(img_path)
    
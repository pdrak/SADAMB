# Needs specific version of timm: "pip install timm==0.6.7".

import vit3D_aux as aux
import os
from configargparse import ArgumentParser
from glob import glob
from tqdm import tqdm
import torch
from pathlib import Path

if __name__ == "__main__":  
    parser = ArgumentParser()
    parser.add_argument("--config", is_config_file=True,
                        help="Config file.")
    parser.add_argument("--images_glob", required=True,
                        help="Glob of the rgb images.")
    parser.add_argument("--depth_folder", required=True,
                        help="For each rgb image it searches for its respective depth tensor (<name>_d.pt). If it can not find one, it creates it and saves it in the folder.")
    parser.add_argument("--depth_planes", required=True, type=int,
                        help="The number of depth planes to seperate the pixels in.")
    parser.add_argument("--equally_populated_depth_planes", default=True, type=aux.str2bool,
                        help="By default, the algorithm adjusts the depth-range of each depth plane to populate them all evenly. If set to False, all depth planes will have equal depth-range but different number of active/non-black pixels.")
    parser.add_argument("--dense_depth_planes", default=False, type=aux.str2bool,
                        help="If enabled, pixels will be visible at all depth planes, just with varying focus.")
    parser.add_argument("--out_folder", required=True,
                        help="Where to save the mosaics.")
    parser.add_argument("--torch_device", default='cuda:0' if torch.cuda.is_available() else 'cpu',
                        help="By default, it will try to utilize gpu:0 or fallback to cpu if no cuda-enabled gpu is available.")
    args = parser.parse_args()
    aux.mkdir(args.out_folder)
    
    zoe = torch.hub.load("isl-org/ZoeDepth", "ZoeD_N", pretrained=True).to(args.torch_device)
    
    img_paths = glob(args.images_glob)
    for i in tqdm(img_paths):
        img_tensor = aux.load_img_to_tensor(i, args.torch_device)
        depth_path = os.path.join(args.depth_folder, Path(i).stem + '_d.pt')
        
        if not os.path.exists(depth_path):
            depth_tensor = zoe.infer(img_tensor.unsqueeze(0)).squeeze(0)
            torch.save(depth_tensor, depth_path)
            aux.save_depth_to_img(depth_tensor, os.path.join(args.depth_folder, Path(i).stem + '_d.png'))
        
        depth_tensor = torch.load(depth_path)
        
    
    pass
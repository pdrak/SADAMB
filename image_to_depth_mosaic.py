# Needs specific version of timm: "pip install timm==0.6.7".

import vit3D_aux as aux
import os
from configargparse import ArgumentParser
from glob import glob
from tqdm import tqdm
import torch
from torchvision import transforms
from pathlib import Path
from PIL import Image
from time import time
from datetime import timedelta
import math

if __name__ == "__main__":  
    parser = ArgumentParser()
    parser.add_argument("--config", is_config_file=True,
                        help="Config file.")
    parser.add_argument("--images_glob", required=True,
                        help="Glob of the rgb images.")
    parser.add_argument("--depth_folder", required=True,
                        help="For each rgb image it searches for its respective depth tensor (<name>_d.pt). If it can not find one, it creates it and saves it in the folder.")
    parser.add_argument("--zoedepth_version", default="ZoeD_NK",
                        help="Which pre-trained version of zoedepth to use: ZoeD_N = better for indoors, ZoeD_K = better for outdoors, ZoeD_NK = better for mixed scenes.")
    parser.add_argument("--depth_planes", required=True, type=int,
                        help="The number of depth planes to seperate the pixels in.")
    parser.add_argument("--equally_populated_depth_planes", default=True, type=aux.str2bool,
                        help="By default, the algorithm adjusts the depth-range of each depth plane to populate them all evenly. \
                            If set to False, all depth planes will have equal depth-range but different number of active/non-black pixels.")
    parser.add_argument("--dense_mosaics", default=False, type=aux.str2bool,
                        help="If enabled, pixels will be visible at all depth planes, just with varying focus.")
    parser.add_argument("--out_folder", required=True,
                        help="Where to save the mosaics.")
    parser.add_argument("--mosaic_height", type=int,
                        help="The default mosaic dimensions are: width = input image width, height = depth_planes X input image height. \
                            Setting a specific mosaic height will resize the output, respecting the tiles' aspect ratio. \
                            It must be >= depth_planes X 32 so that each image tile has at least one exclusive ViT token.")
    parser.add_argument("--torch_device", default='cuda:0' if torch.cuda.is_available() else 'cpu',
                        help="By default, it will try to utilize gpu:0 or fallback to cpu if no cuda-enabled gpu is available.")
    args = parser.parse_args()
    assert args.depth_planes>0
    if args.mosaic_height:
        assert args.mosaic_height>=args.depth_planes*32
    aux.mkdir(args.out_folder)
    aux.mkdir(args.depth_folder)
    
    t_loadmodel=time()
    zoe = torch.hub.load("isl-org/ZoeDepth", args.zoedepth_version, pretrained=True).to(args.torch_device)
    print(str(timedelta(seconds=time()-t_loadmodel)) + ' seconds to load the model.')
    
    img_paths = glob(args.images_glob)
    for i in tqdm(img_paths):
        img_tensor = aux.load_img_to_tensor(i, args.torch_device)
        depth_path = os.path.join(args.depth_folder, Path(i).stem + '_d.pt')
        
        if not os.path.exists(depth_path):
            depth_tensor = zoe.infer(img_tensor.unsqueeze(0)).squeeze(0)
            torch.save(depth_tensor, depth_path)
            
        depth_tensor = torch.load(depth_path).to(args.torch_device)
        assert img_tensor[0].size()==depth_tensor[0].size()
        assert (depth_tensor[0]<0).sum()==0 # Assume depth is always positive.
        aux.save_depth_to_img(depth_tensor, os.path.join(args.depth_folder, Path(i).stem + '_d.png'))
        aux.mkdir(os.path.join(args.out_folder, Path(i).stem + '_tiles'))
        
        if args.dense_mosaics:
            blurred_planes = [None]*args.depth_planes
            blurred_planes[0] = img_tensor
            for j in range(1,args.depth_planes): # Begins from 1 because we want it to represent "how many planes away from optimal focus the pixel is?" [1,depth_planes-1].
                sigma = 2 * j / 3
                kernel = 2 * math.ceil(3*sigma) + 1
                gaussian_blur_T = transforms.GaussianBlur(kernel, sigma)
                blurred_planes[j] = gaussian_blur_T(img_tensor)
                #aux.show_tensor_as_img_blocking(blurred_planes[j])
            blurred_planes = torch.stack(blurred_planes)
            m1 = torch.tile(torch.arange(0,img_tensor.size()[1]),(img_tensor.size()[2],1)).to(args.torch_device).T
            m2 = torch.tile(torch.arange(0,img_tensor.size()[2]),(img_tensor.size()[1],1)).to(args.torch_device)
        
        depth_planes = [None]*args.depth_planes
        pixel_depth_plane_idx = torch.empty(img_tensor[0].size(), dtype=torch.int, device=args.torch_device) # For each img pixel, store the depth plane index it belongs to.
        black_tensor = torch.zeros_like(img_tensor)
        for j in range(args.depth_planes):
            plane_lower = depth_tensor[0].quantile(j/args.depth_planes) if args.equally_populated_depth_planes \
                else j*((depth_tensor[0].max()-depth_tensor[0].min())/args.depth_planes)+depth_tensor[0].min()
            plane_higher = depth_tensor[0].quantile((j+1)/args.depth_planes) if args.equally_populated_depth_planes \
                else (j+1)*((depth_tensor[0].max()-depth_tensor[0].min())/args.depth_planes)+depth_tensor[0].min()
            
            if args.dense_mosaics:
                pixel_depth_plane_idx = torch.where(torch.logical_and(depth_tensor[0]>=plane_lower, depth_tensor[0]<=plane_higher),
                    j, pixel_depth_plane_idx)
            else:
                depth_planes[j] = torch.where(torch.logical_and(depth_tensor[0]>=plane_lower, depth_tensor[0]<=plane_higher),
                    img_tensor, black_tensor).permute(1,2,0)
            
        mosaic = Image.new('RGB', (img_tensor.size()[2], args.depth_planes * img_tensor.size()[1]))
        for j in range(args.depth_planes):
            if args.dense_mosaics:
                depth_planes[j] = blurred_planes[torch.abs(j-pixel_depth_plane_idx), :, m1, m2]
            
            img_tile = Image.fromarray((depth_planes[j]*255).to(torch.uint8).detach().cpu().numpy())
            img_tile.save(os.path.join(args.out_folder, Path(i).stem + '_tiles', str(j) + '.png'))
            mosaic.paste(img_tile, (0, j * img_tensor.size()[1]))
        
        if args.mosaic_height:
            ar = img_tensor.size()[2] / (args.depth_planes * img_tensor.size()[1])
            mosaic = mosaic.resize((int(ar * args.mosaic_height), int(args.mosaic_height)))
            
        mosaic.save(os.path.join(args.out_folder, Path(i).stem + '_mosaic.png'))
        pass
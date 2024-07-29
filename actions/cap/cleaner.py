import os
from glob import glob
from typing import List
from tqdm import tqdm

def action_dataset_cleanup(
    caps_glob: str,
    target_cleanup_folder: str,
    target_tags: List[str],
    caps_tag: str = "_caps.txt",
    validate: bool = True
):
    caps_filenames = list(map(lambda x: os.path.basename(x), glob(caps_glob)))
    keys = set(map(lambda x: x.replace(caps_tag,""),caps_filenames))

    count = 0
    target_files = sorted(glob("*",root_dir=target_cleanup_folder))
    for target_fn in tqdm(target_files):
        key = os.path.basename(target_fn)
        remove=False
        for tag in target_tags:
            if tag in key:
                remove = True
                break
        if remove:    
            for tag in target_tags:
                key = key.replace(tag,"")
            if not key in keys:
                if validate:
                    print(os.path.join(target_cleanup_folder, target_fn))
                else:
                    os.remove(os.path.join(target_cleanup_folder, target_fn))
                count += 1

    print(f"Number of files to remove/removed: {count}")
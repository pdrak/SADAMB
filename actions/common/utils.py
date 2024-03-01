import os


def check_outputpath(out_filepath: str):
    if os.path.exists(out_filepath):
        raise Exception(
            f"The output file {out_filepath} already exists. Rename/move/delete the file to continue. Aborting."
        )


def first(iterable):
    return next(iter(iterable))

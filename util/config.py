import argparse
import os.path



def get_cfg():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--file_directory", type=str, default="C:/Users/User/Downloads/N_T", help="file directory")
    parser.add_argument("--file_name", type=str, default="T7e.ins2D", help="load the data")
    parser.add_argument("--save_directory", type=str, default="C:/Users/User/Downloads/N_T/result", help="save directory")
    return parser.parse_args()
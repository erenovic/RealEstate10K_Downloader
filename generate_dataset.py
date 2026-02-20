import os
import sys
import glob
import subprocess
import datetime

from skimage import io
from PIL import Image as _PIL_Image
import numpy as _np

from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import yt_dlp
from tqdm import tqdm
from time import sleep

N_DOWNLOAD_WORKERS = 4  # parallel video downloads (keep low to avoid rate-limiting)
N_CPUS = 32


def _parse_txt(txt_file):
    dir_name = txt_file.split('/')[-1]
    seq_name = dir_name.split('.')[0]
    with open(txt_file, "r") as f:
        lines = f.readlines()
    youtube_url = lines[0].strip()
    list_timestamps = [int(line.split(' ')[0]) for line in lines[1:] if line.strip()]
    return youtube_url, seq_name, list_timestamps


def imresize(arr, size, interp='bilinear'):
    pil_img = _PIL_Image.fromarray(arr)
    return _np.array(pil_img.resize((size[1], size[0]), _PIL_Image.Resampling.BILINEAR))


class Data:
    def __init__(self, url, seqname, list_timestamps):
        self.url = url
        self.list_seqnames = []
        self.list_list_timestamps = []

        self.list_seqnames.append(seqname)
        self.list_list_timestamps.append(list_timestamps)

    def add(self, seqname, list_timestamps):
        self.list_seqnames.append(seqname)
        self.list_list_timestamps.append(list_timestamps)

    def __len__(self):
        return len(self.list_seqnames)


def process(data, seq_id, videoname, output_root):
    seqname = data.list_seqnames[seq_id]
    if os.path.exists(output_root + seqname):
        print("[INFO] Skipping already downloaded sequence: {}".format(seqname))
        return False
    os.makedirs(output_root + seqname)

    list_str_timestamps = []
    for timestamp in data.list_list_timestamps[seq_id]:
        timestamp = int(timestamp/1000) 
        str_hour = str(int(timestamp/3600000)).zfill(2)
        str_min = str(int(int(timestamp%3600000)/60000)).zfill(2)
        str_sec = str(int(int(int(timestamp%3600000)%60000)/1000)).zfill(2)
        str_mill = str(int(int(int(timestamp%3600000)%60000)%1000)).zfill(3)
        _str_timestamp = str_hour+":"+str_min+":"+str_sec+"."+str_mill
        list_str_timestamps.append(_str_timestamp)

    # extract frames from a video
    for idx, str_timestamp in enumerate(list_str_timestamps):
        command = (
            'ffmpeg -loglevel quiet -ss ' + str_timestamp + ' -i '+ videoname +
            ' -vframes 1 -f image2 ' + output_root+seqname + '/' + 
            str(data.list_list_timestamps[seq_id][idx]) + '.png'
        )
        # print("current command is {}".format(command))
        os.system(command)

    png_list = glob.glob(output_root+"/"+seqname+"/*.png")

    for pngname in png_list:
        image = io.imread(pngname)
        if int(image.shape[1]/2) < 500:
            break
        image = imresize(image, (int(image.shape[0]/2), int(image.shape[1]/2)), interp='bilinear')
        io.imsave(pngname, image)
        
        # In my case, the same issue happened.
        # https://github.com/skvark/opencv-python/issues/69
        # img = cv2.imread(pngname, 1)
        # if int(img.shape[1]/2) < 500:
        #     break
        # img = cv2.resize(img, (int(img.shape[1]/2), int(img.shape[0]/2)))
        # cv2.imwrite(pngname, img)

    return False

def wrap_process(list_args):
    return process(*list_args)

class DataDownloader:
    def __init__ (self, dataroot, mode='test'):
        print("[INFO] Loading data list ... ",end='')
        self.dataroot = dataroot
        self.list_seqnames = sorted(glob.glob(dataroot + '/*.txt'))
        self.dataset_root = './data/RealEstate10K/dataset/'
        self.output_root = self.dataset_root + mode + '/'
        self.mode =  mode

        if not os.path.exists(self.output_root):
            os.makedirs(self.output_root)

        self.completed_path = self.output_root + f'{mode}_completed.txt'
        if os.path.exists(self.completed_path):
            with open(self.completed_path, 'r') as f:
                self.completed_seqs = set(line.strip() for line in f if line.strip())
            print("[INFO] Loaded {} already completed sequences".format(len(self.completed_seqs)))
        else:
            self.completed_seqs = set()

        self.list_data = []
        with ThreadPoolExecutor(max_workers=N_CPUS) as executor:
            results = list(tqdm(
                executor.map(_parse_txt, self.list_seqnames),
                total=len(self.list_seqnames), desc="Loading"
            ))

        # aggregate by URL (sequential, fast)
        url_to_idx = {}
        for youtube_url, seq_name, list_timestamps in results:
            if youtube_url in url_to_idx:
                self.list_data[url_to_idx[youtube_url]].add(seq_name, list_timestamps)
            else:
                url_to_idx[youtube_url] = len(self.list_data)
                self.list_data.append(Data(youtube_url, seq_name, list_timestamps))

        print(" Done! ")
        print("[INFO] {} movies are used in {} mode".format(len(self.list_data), self.mode))


    def _download_and_process(self, data, worker_id, mode, log_lock):
        # skip only sequences already marked complete in the index
        pending_seq_ids = [
            i for i, s in enumerate(data.list_seqnames)
            if s not in self.completed_seqs
        ]
        if not pending_seq_ids:
            return "skipped"

        videoname = './current_{}_worker{}.mp4'.format(mode, worker_id)
        ydl_opts = {
            'outtmpl': videoname,
            'format': 'bestvideo[ext=mp4]/best[ext=mp4]/best',
            'quiet': True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([data.url])
        except Exception as e:
            with log_lock:
                with open('failed_videos_{}.txt'.format(mode), 'a') as f:
                    for seq_id in pending_seq_ids:
                        f.write(data.list_seqnames[seq_id] + '\n')
            return "failed: {}".format(e)

        sleep(1)

        inner_workers = max(1, N_CPUS // N_DOWNLOAD_WORKERS)
        if len(pending_seq_ids) == 1:
            process(data, pending_seq_ids[0], videoname, self.output_root)
        else:
            with Pool(processes=inner_workers) as pool:
                pool.map(wrap_process, [(data, seq_id, videoname, self.output_root) for seq_id in pending_seq_ids])

        os.remove(videoname)

        # mark all pending sequences as completed in the index
        with log_lock:
            with open(self.completed_path, 'a') as f:
                for seq_id in pending_seq_ids:
                    f.write(data.list_seqnames[seq_id] + '\n')
            self.completed_seqs.update(data.list_seqnames[i] for i in pending_seq_ids)

        return "done"

    def Run(self, mode):
        print("[INFO] Start downloading {} movies".format(len(self.list_data)))
        log_lock = threading.Lock()

        with ThreadPoolExecutor(max_workers=N_DOWNLOAD_WORKERS) as executor:
            futures = {
                executor.submit(self._download_and_process, data, i % N_DOWNLOAD_WORKERS, mode, log_lock): data.url
                for i, data in enumerate(self.list_data)
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
                url = futures[future]
                result = future.result()
                if result == "skipped":
                    tqdm.write("[INFO] Skipped: {}".format(url))
                elif result.startswith("failed"):
                    tqdm.write("[WARNING] Failed: {} ({})".format(url, result))
                else:
                    tqdm.write("[INFO] Done: {}".format(url))

        return True

    def Show(self):
        print("########################################")
        global_count = 0
        for data in tqdm(self.list_data, desc="Sequences"):
            print(" URL : {}".format(data.url))
            for idx in range(len(data)):
                print(" SEQ_{} : {}".format(idx, data.list_seqnames[idx]))
                print(" LEN_{} : {}".format(idx, len(data.list_list_timestamps[idx])))
                global_count = global_count + 1
            print("----------------------------------------")

        print("TOTAL : {} sequnces".format(global_count))

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("usage: this.py [test or train]")
        quit()

    if sys.argv[1] == "test":
        mode = "test"
    elif sys.argv[1] == "train":
        mode = "train"
    else:
        print("invalid mode")
        quit()

    dataroot = "./data/RealEstate10K/" + mode
    downloader = DataDownloader(dataroot, mode)

    downloader.Show()
    isOK = downloader.Run(mode)

    if isOK:
        print("Done!")
    else:
        print("Failed")



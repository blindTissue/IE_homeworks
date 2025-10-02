import string
import torch
import librosa
import os
import pandas as pd
import numpy as np
from scipy.signal import max_len_seq
from torch.utils.data import Dataset

# currently doing the quantized version first.
# added dataset type parameter.
# if train or dev, does 80 20 split.
class AsrDataset(Dataset):
    def __init__(self, scr_file, feature_type='quantized', feature_file=None,
                 feature_label_file=None, dataset_type='all',
                 wav_scp=None, wav_dir=None):
        """
        :param scr_file: clsp.trnscr
        :param feature_type: "quantized" or "mfcc"
        :param feature_file: clsp.trainlbls or clsp.devlbls
        :param feature_label_file: clsp.lblnames
        :param wav_scp: clsp.trnwav or clsp.devwav
        :param wav_dir: wavforms/
        """
        assert feature_type in ['quantized', 'mfcc']
        assert os.path.exists(scr_file), f"Script file {scr_file} not found"

        self.blank = "<blank>"
        self.silence = "<sil>"
        self.feature_type = feature_type
        self.feature_file = feature_file
        self.feature_label_file = feature_label_file
        self.wav_scp = wav_scp
        self.wav_dir = wav_dir

        # Load script file (word spellings)
        self.output = []
        with open(scr_file, 'r') as f:
            next(f)  # Skip header
            for line in f:
                word = line.strip()

                word = [l for l in word]
                word.insert(0, self.silence)
                word.append(self.silence)
                self.output.append(word)

        input_labelnames = []
        with open(feature_label_file, 'r') as f:
            next(f)
            for line in f:
                line = line.strip()
                input_labelnames.append(line)

        # now load the input files
        input_labels = []
        with open(feature_file, 'r') as f:
            next(f)
            for line in f:
                line = line.strip()
                word_label = line.split()
                word_label = [input_labelnames.index(lbl) for lbl in word_label]
                word_label = torch.tensor(word_label)
                input_labels.append(word_label)
        #print(input_labels)
        assert(len(input_labels) == len(self.output))

        self.script = list(zip(input_labels, self.output))

        if dataset_type == 'train':
            self.script = self.script[:int(0.8*len(self.script))]
        elif dataset_type == 'dev':
            self.script = self.script[int(0.8*len(self.script)):]

    def __len__(self):
        return len(self.script)

    def __getitem__(self, idx):
        return self.script[idx]





    # This function is provided
    def compute_mfcc(self, wav_scp, wav_dir):
        """
        Compute MFCC acoustic features (dim=40) for each wav file.
        :param wav_scp:
        :param wav_dir:
        :return: features: List[np.ndarray, ...]
        """
        features = []
        with open(wav_scp, 'r') as f:
            for wavfile in f:
                wavfile = wavfile.strip()
                if wavfile == 'jhucsp.trnwav':  # skip header
                    continue
                wav, sr = librosa.load(os.path.join(wav_dir, wavfile), sr=None)
                feats = librosa.feature.mfcc(y=wav, sr=16e3, n_mfcc=40, hop_length=160, win_length=400).transpose()
                features.append(feats)
        return features

if __name__ == "__main__":
    AsrDataset("../data/clsp.trnscr", feature_type="quantized", feature_file="../data/clsp.trnlbls", feature_label_file="../data/clsp.lblnames")

